"""Native CUDA ABI, lazy build and one-time weight conversion."""
import ctypes as ct
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import torch

from ..fused_inference import _Projection, _START, _BODY, _END
from ..fused_radial import build_radial
from ..fused_linear import _pack
from ..inference import _make_inference_variant
from ..layer.activate import TensorSilu
from ..layer.embedding import AtomicEmbedding
from ..layer.readout import ReadoutLayer, ReadoutMLP
from ..model.ground_energy import GroundEnergy

P, I, F = ct.c_void_p, ct.c_int, ct.c_float


class Linear(ct.Structure):
    _fields_ = [("k", I), ("n", I)] + [(k, P) for k in ("w", "bias", "hi", "lo", "inverse")]


class Pair(ct.Structure):
    _fields_ = [("forward", Linear), ("reverse", Linear)]


class Radial(ct.Structure):
    _fields_ = [("table", P), ("origin", I), ("scale", I), ("power", I),
                ("cutoff", F), ("start", F)]


class Layer(ct.Structure):
    _fields_ = [("radial", Radial), ("channel", Pair*3), ("projection", Pair*3),
                ("gate_weight", P*3), ("gate_bias", P*3)]


class Potential(ct.Structure):
    _fields_ = [("width", I), ("count", I), ("elements", I), ("mean", F),
                ("stddev", F), ("embedding", P), ("ground", P),
                ("layers", ct.POINTER(Layer)), ("readout", Pair), ("last", P), ("bias", F)]


class Frame(ct.Structure):
    _fields_ = [(name, P) for name in ("species", "src", "dst", "positions", "offsets",
                                       "scaling", "volume", "energy", "forces", "virial", "stress")]


class Geometry64(ct.Structure):
    _fields_ = [("positions", P), ("offsets", P)]


@lru_cache(None)
def library(arch):
    """Build only the selected SM. The shared object contains no model data."""
    prebuilt = os.environ.get("HOTPP_NATIVE_LIBRARY")
    if prebuilt:
        if not Path(prebuilt).is_absolute():
            raise ValueError("HOTPP_NATIVE_LIBRARY must be an absolute path")
        return bind(Path(prebuilt).resolve(strict=True))
    root = Path(__file__).resolve().parent
    nvcc = shutil.which("nvcc") or str(Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "bin/nvcc")
    if not Path(nvcc).is_file():
        raise RuntimeError("native_cuda requires a CUDA toolkit with nvcc on PATH or in CUDA_HOME")
    files = [root / f for f in ("engine.cu", "messages.cu", "linear.cu", "engine.h", "abi.h",
                                "exact_radial.cuh", "packed_linear.cuh",
                                "dense_backward.cuh", "dense_forward.cuh",
                                "grouped_backward.cuh", "grouped_forward.cuh",
                                "projection.cuh", "endpoints.cuh", "channels64.cuh",
                                "endpoints32.cuh", "moment_channels.cuh", "start_channels.cuh",
                                "body32_forward.cuh",
                                "body32_tensor.cuh", "body64_tensor.cuh", "body32_backward.cuh")]
    args = [nvcc, "-O3", "-std=c++17", f"-arch=sm_{arch}", "-Xcompiler=-fPIC",
            "--shared", *(str(p) for p in files[:3]), "-lcublas"]
    digest = hashlib.sha256(subprocess.check_output([nvcc, "--version"]))
    digest.update(repr(args).encode())
    for file in files:
        digest.update(file.read_bytes())
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home()/".cache")) / "hotpp/native_cuda"
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / (digest.hexdigest() + ".so")
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            out = Path(tmp)/"engine.so"
            subprocess.run([*args, "-o", str(out)], check=True)
            out.replace(path)
    return bind(path)


def bind(path):
    lib = ct.CDLL(str(path))
    if lib.hotpp_abi_version() != 1:
        raise RuntimeError("Incompatible HotPP native library ABI")
    lib.hotpp_prepare.argtypes = [ct.POINTER(Potential), ct.POINTER(Frame), I, I, P,
                                 ct.POINTER(P), ct.POINTER(ct.c_size_t)]
    lib.hotpp_replay.argtypes = [P, P]
    if hasattr(lib, "hotpp_prepare_exact"):
        lib.hotpp_prepare_exact.argtypes = [*lib.hotpp_prepare.argtypes, P]
        lib.hotpp_prepare_exact.restype = ct.c_char_p
    if hasattr(lib, "hotpp_prepare_float4"):
        lib.hotpp_accepts_float4.argtypes = [ct.POINTER(Potential)]
        lib.hotpp_accepts_float4.restype = I
        lib.hotpp_prepare_float4.argtypes = lib.hotpp_prepare.argtypes
        lib.hotpp_prepare_float4.restype = ct.c_char_p
    if hasattr(lib, "hotpp_prepare_sized"):
        lib.hotpp_prepare_sized.argtypes = [*lib.hotpp_prepare.argtypes, Geometry64, I, P,
                                             ct.c_size_t, ct.POINTER(ct.c_size_t), ct.POINTER(I)]
        lib.hotpp_prepare_sized.restype = ct.c_char_p
        if hasattr(lib, "hotpp_prepare_sized_tc"):
            lib.hotpp_prepare_sized_tc.argtypes = lib.hotpp_prepare_sized.argtypes
            lib.hotpp_prepare_sized_tc.restype = ct.c_char_p
    if hasattr(lib, "hotpp_prepare_geometry64"):
        lib.hotpp_prepare_geometry64.argtypes = [*lib.hotpp_prepare.argtypes, Geometry64, I, P]
        lib.hotpp_prepare_geometry64.restype = ct.c_char_p
    lib.hotpp_executable.argtypes = [P]
    lib.hotpp_executable.restype = P
    lib.hotpp_prepare.restype = lib.hotpp_replay.restype = ct.c_char_p
    lib.hotpp_destroy.argtypes = [P]
    lib.hotpp_destroy.restype = None
    return lib


class Weights(torch.nn.Module):
    """Retain only the frozen GPU data referenced by the native graph."""
    @torch.no_grad()
    def __init__(self, model, compensated, radial_table="inline"):
        super().__init__()
        self.storage = []
        self.vector_tables = False
        self.compensated = compensated
        self.packed = 0
        # Match the FP32 deployment copy, including floating metadata buffers
        # saved as doubles by some training pipelines. The original stays intact.
        frozen = _make_inference_variant(model).to(device=next(model.parameters()).device,
                                                    dtype=torch.float32)
        modules = frozen.models if hasattr(frozen, "models") else {"main": frozen}
        main = modules["main"]
        if (getattr(main, "lr_model", None) is not None or
                type(main.embedding_layer) is not AtomicEmbedding or
                type(main.readout_layer) is not ReadoutLayer or
                main.target_way.get("site_energy") != 0):
            raise ValueError("native_cuda needs a short-range scalar-energy MiaoNet with AtomicEmbedding")
        head = main.readout_layer.layer_dict["site_energy"]
        if type(head) is not ReadoutMLP or type(head.activate_fn) is not TensorSilu:
            raise ValueError("native_cuda needs a scalar SiLU MLP readout")
        emb = main.embedding_layer.z_weights.weight
        nz, c = emb.shape
        if c not in (16, 32, 64, 128) or nz < 1:
            raise ValueError("Expected embedding width 16, 32, 64 or 128")
        elements = main.embedding_layer.elements
        idx = torch.as_tensor(elements, device=emb.device, dtype=torch.long)
        embedding = torch.full_like(emb, torch.nan)
        embedding[idx] = emb[idx]
        ground = emb.new_zeros(nz)
        for name, component in modules.items():
            if name == "main":
                continue
            if type(component) is not GroundEnergy:
                raise ValueError("Only GroundEnergy can accompany the native short-range model")
            ground[idx] += component.calculate({"atomic_number": idx})["site_energy"]
        depth = len(main.en_equivalent_blocks)
        if depth < 2:
            raise ValueError("Expected at least two message layers")
        self.layers = (Layer*depth)()
        self.exact = None
        if radial_table is False:
            from .exact_radial import ExactRadial, exact_layer
            self.exact = (ExactRadial*depth)()
        elif radial_table != "inline":
            raise ValueError("native_cuda expects radial_table=False or 'inline'")
        for l, block in enumerate(main.en_equivalent_blocks):
            node = block.node_block
            conv = node.graph_conv
            expected = _START if l == 0 else _END if l+1 == depth else _BODY
            if (tuple(conv.tensor_product.combinations) != expected or
                    len(conv.U.linear_list) != (1 if l==0 else 3) or
                    len(node.non_linear.activate_list) != (1 if l+1==depth else 3) or
                    not all(type(a) is TensorSilu for a in node.non_linear.activate_list)):
                raise ValueError(f"Unsupported native tensor paths or activation in block {l}")
            layer = self.layers[l]
            if self.exact is not None:
                desc, cutoff, power, start = exact_layer(node, c, self.keep)
                self.exact[l] = desc
                layer.radial = Radial(None, 0, 0, power, cutoff, start)
            else:
                radial = build_radial(node)
                if radial.table.shape[2:] != (3,c):
                    raise ValueError("Native radial width must match the embedding width")
                layer.radial = Radial(self.keep(radial.table), radial.table.shape[0]-1,
                                      radial.scale, radial.power, radial.cutoff, radial.start)
            for q, module in enumerate(conv.U.linear_list):
                layer.channel[q] = self.pair(module, c, c)
            for q, act in enumerate(node.non_linear.activate_list):
                paths = sum(item[-1] == q for item in expected)
                layer.projection[q] = self.pair(_Projection(node, q), c*paths, c)
                if q:
                    layer.gate_weight[q] = self.keep(act.weights, (c,))
                    layer.gate_bias[q] = self.keep(act.bias, (c,))
        last = head.layer2.linear
        self.potential = Potential(
            c, depth, nz, float(main.mean), float(main.std), self.keep(embedding),
            self.keep(ground, (nz,)), self.layers, self.pair(head.layer1.linear, c, c, False),
            self.keep(last.weight, (1,c)), float(last.bias.item()) if last.bias is not None else 0.)

    @torch.no_grad()
    def prepare_layout(self, lib):
        """Pack once before any plans borrow these addresses."""
        if (self.vector_tables or self.exact is not None or
                not hasattr(lib, "hotpp_prepare_float4") or
                not lib.hotpp_accepts_float4(ct.byref(self.potential))):
            return
        slots = {t.data_ptr(): i for i, t in enumerate(self.storage)}
        for layer in self.layers:
            index = slots[layer.radial.table]
            packed = self.storage[index].permute(0, 2, 3, 1).contiguous()
            setattr(self, "packed_" + str(index), packed)
            self.storage[index] = packed
            layer.radial.table = packed.data_ptr()
        self.vector_tables = True

    def keep(self, t, shape=None):
        if shape is not None and t.shape != shape:
            raise ValueError(f"Expected shape {shape}, got {tuple(t.shape)}")
        item = t.detach().contiguous()
        self.register_buffer("packed_" + str(len(self.storage)), item)
        self.storage.append(item)
        return item.data_ptr()

    def pair(self, layer, k, n, allow=True):
        w = layer.weight.detach().contiguous()
        b = self.keep(layer.bias, (n,)) if layer.bias is not None else None
        matrices = (w, w.t().contiguous())
        result = Pair(Linear(k, n, self.keep(w, (n,k)), b), Linear(n, k, self.keep(matrices[1]), None))
        if not (allow and self.compensated and k in (64,128,192,256) and n in (64,128,192,256)):
            return result
        # Check both directions before enabling either packed matrix.
        packs = []
        for matrix in matrices:
            if not torch.all((matrix == 0) | ((matrix.abs() >= 2.**-64) & (matrix.abs() <= 2.**64))):
                return result
            hi, lo, inv = _pack(matrix)
            approx = (hi.float() + lo.float()/1024.) * inv[:,None]
            if not torch.all((approx - matrix).abs() <= 2.e-6 * matrix.abs()):
                return result
            packs.append((hi,lo,inv))
        for linear, packed in zip((result.forward, result.reverse), packs):
            linear.hi, linear.lo, linear.inverse = map(self.keep, packed)
        self.packed += 1
        return result
