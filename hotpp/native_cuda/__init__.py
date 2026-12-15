"""Standalone CUDA graph for frozen short-range rank-2 MiaoNet potentials."""
import ctypes as ct
import copy
import math
import weakref

import torch

from ._binding import Frame, Geometry64, P, Weights, library


def _check(error):
    if error:
        raise RuntimeError(error.decode())


def _release(lib, instance, device):
    with torch.cuda.device(device):
        lib.hotpp_destroy(instance)


class NativeInference:
    """Single-frame CUDA E/F/virial/stress evaluator, with no autograd on replay.

    Build once per frozen model. Supply current coordinates and a full directed
    edge list with Cartesian periodic offsets every step. Outputs are borrowed
    until the next call. Use one instance per concurrent CUDA stream.

    On SM80+ the compensated option permits three-product Tensor Core
    projections with FP32 accumulation in eligible inline-table plans.
    """
    backend = "native_cuda"

    def __init__(self, model, *, properties=("energy","forces"), capacity_factor=1.05,
                 capacity_multiple=256, compensated=False, radial_table="inline",
                 workspace_limit_bytes=None):
        self.properties = tuple(properties)
        if not self.properties or set(self.properties) - {"energy","forces","virial","stress"}:
            raise ValueError("Expected energy, forces, virial or stress")
        if not (math.isfinite(capacity_factor) and capacity_factor >= 1
                and isinstance(capacity_multiple, int) and capacity_multiple > 0):
            raise ValueError("Invalid native capacity")
        if workspace_limit_bytes is not None and (
                type(workspace_limit_bytes) is not int or
                not 0 < workspace_limit_bytes <= ct.c_size_t(-1).value):
            raise ValueError("workspace_limit_bytes must be a positive integer or None")
        self.workspace_limit_bytes = workspace_limit_bytes
        self.capacity_factor, self.capacity_multiple = capacity_factor, capacity_multiple
        self.strain = bool({"virial","stress"}.intersection(self.properties))
        self.device = next(model.parameters()).device
        if self.device.type != "cuda" or any(
                t.device != self.device or (t.is_floating_point() and t.dtype != torch.float32)
                for t in model.parameters()):
            raise ValueError("NativeInference requires a single-device CUDA FP32 model")
        self.cutoff = float(model.cutoff)
        self.captures = 0
        self._clear_graph_state()
        with torch.cuda.device(self.device):
            major, minor = torch.cuda.get_device_capability()
            self.compensated = bool(compensated and major >= 8)
            self.radial_table = radial_table
            self._weights = Weights(model, self.compensated, radial_table)
            self._lib = library(10*major+minor)
            self._weights.prepare_layout(self._lib)
            if self._weights.exact is not None and not hasattr(self._lib, "hotpp_prepare_exact"):
                raise RuntimeError("Rebuild the native library for interpolation-free inference")
            self._stream = torch.cuda.current_stream(self.device)
            # Children only depend on the frozen weights and packed tables.
            self._weights_ready = self._stream.record_event()

    def _clear_graph_state(self):
        self.n = self.capacity = self.workspace_bytes = self._active = 0
        self.full_workspace_bytes = self.retained_layers = 0
        self.geometry_dtype = None
        self._finalizer = self._handle = None
        self._inputs = self._outputs = None

    def fresh(self):
        """Share frozen parameters only, with independent buffers and graph lifetime."""
        child = copy.copy(self)
        child._clear_graph_state()
        child.captures = 0
        child._stream = torch.cuda.current_stream(self.device)
        child._stream.wait_event(self._weights_ready)
        return child

    @property
    def inputs(self):
        return self._inputs

    @property
    def outputs(self):
        return self._outputs

    def raw_cuda_graph_exec(self):
        """Borrowed CUDA graph executable. Retain this runtime throughout use."""
        if not self._finalizer or not self._finalizer.alive:
            raise RuntimeError("Missing native CUDA graph")
        return self._lib.hotpp_executable(self._handle)

    def _prepare(self, n, edges, geometry_dtype):
        # Release the old graph before allocating its replacement. A failed
        # growth leaves no borrowed buffers or stale capacity on this runtime.
        try:
            if self._finalizer is not None:
                self._finalizer()
        finally:
            self._clear_graph_state()
        multiple = self.capacity_multiple
        cap = max(1,math.ceil(edges*self.capacity_factor/multiple))*multiple
        if cap >= (2**31-1)//3 or n*self._weights.potential.width*51 >= 2**31-1:
            raise ValueError("Native input exceeds indexing limit")

        def empty(*shape, dtype=torch.float32):
            return torch.empty(shape, dtype=dtype, device=self.device)

        raw = dict(atomic_number=empty(n,dtype=torch.long), idx_i=empty(cap,dtype=torch.long),
                   idx_j=empty(cap,dtype=torch.long), coordinate=empty(n,3,dtype=geometry_dtype),
                   offset=empty(cap,3,dtype=geometry_dtype))
        if self.strain:
            raw["scaling"] = empty(1,3,3)
        if "stress" in self.properties:
            raw["volume"] = empty(1)
        outputs = {}
        for key in self.properties:
            if key == "energy":
                out = empty(1, dtype=torch.float64)
            else:
                out = empty(n,3) if key == "forces" else empty(1,3,3)
            outputs[key+"_p"] = out
        ptrs = {k:v.data_ptr() for k,v in {**raw,**outputs}.items()}
        frame = Frame(*(ptrs.get(k) for k in ("atomic_number","idx_i","idx_j","coordinate",
                                             "offset","scaling","volume","energy_p","forces_p",
                                             "virial_p","stress_p")))
        handle, size = P(), ct.c_size_t()
        args = (ct.byref(self._weights.potential), ct.byref(frame), n, cap,
                self._stream.cuda_stream, ct.byref(handle), ct.byref(size))
        wide = Geometry64()
        full_size, kept = ct.c_size_t(), ct.c_int()
        if geometry_dtype == torch.float64:
            wide = Geometry64(ptrs["coordinate"], ptrs["offset"])
            frame.coordinate = frame.offset = None
        if hasattr(self._lib, "hotpp_prepare_sized"):
            prepare = self._lib.hotpp_prepare_sized
            if (self.compensated and self.radial_table == "inline"
                    and self._weights.potential.width in (32, 64)):
                prepare = getattr(self._lib, "hotpp_prepare_sized_tc", prepare)
            _check(prepare(
                *args, wide, self._weights.vector_tables, self._weights.exact,
                self.workspace_limit_bytes or 0, ct.byref(full_size), ct.byref(kept)))
        elif self.workspace_limit_bytes is not None:
            raise RuntimeError("Rebuild the native library for bounded workspace support")
        elif geometry_dtype == torch.float64:
            _check(self._lib.hotpp_prepare_geometry64(
                *args, wide, self._weights.vector_tables, self._weights.exact))
        elif self._weights.exact is not None:
            _check(self._lib.hotpp_prepare_exact(*args, self._weights.exact))
        elif self._weights.vector_tables:
            _check(self._lib.hotpp_prepare_float4(*args))
        else:
            _check(self._lib.hotpp_prepare(*args))
        self._finalizer = weakref.finalize(self, _release, self._lib, handle, self.device)
        self._handle = handle
        self._inputs, self._outputs = raw, outputs
        self.n, self.capacity, self._active = n, cap, cap
        self.workspace_bytes = size.value
        self.full_workspace_bytes = full_size.value or size.value
        self.retained_layers = kept.value
        self.geometry_dtype = geometry_dtype
        self.captures += 1

    @torch.no_grad()
    def __call__(self, batch):
        if torch.cuda.current_stream(self.device) != self._stream:
            raise ValueError("Use the CUDA stream on which NativeInference was prepared")
        n, e = batch["coordinate"].shape[0], batch["idx_i"].numel()
        if n < 1 or ("n_atoms" in batch and batch["n_atoms"].numel() != 1):
            raise ValueError("Expected one nonempty structure")
        shapes = {"atomic_number":(n,), "coordinate":(n,3), "idx_i":(e,),
                  "idx_j":(e,), "offset":(e,3)}
        if self.strain:
            shapes["scaling"] = (1,3,3)
        if "stress" in self.properties:
            shapes["volume"] = (1,)
        for key, shape in shapes.items():
            tensor = batch[key]
            integer = key in ("atomic_number","idx_i","idx_j")
            types = (torch.int32,torch.int64) if integer else (torch.float32,torch.float64)
            if (tensor.device != self.device or tensor.shape != shape or
                    tensor.dtype not in types or tensor.layout != torch.strided):
                raise ValueError(f"Invalid native input {key} (expected {shape} on {self.device})")
        with torch.cuda.device(self.device):
            wide = (batch["coordinate"].dtype == torch.float64 or batch["offset"].dtype == torch.float64)
            if wide and not hasattr(self._lib, "hotpp_prepare_geometry64"):
                raise RuntimeError("Rebuild the native library to preserve double-precision input geometry")
            dtype = torch.float64 if wide else torch.float32
            if self.n != n or e > self.capacity or dtype != self.geometry_dtype:
                self._prepare(n,e,dtype)
            for key, target in self._inputs.items():
                if key in ("idx_i","idx_j","offset"):
                    target = target[:e]
                target.copy_(batch[key])
            if e < self._active:
                self._inputs["idx_i"][e:self._active].fill_(torch.iinfo(torch.long).min)
            self._active = e
            _check(self._lib.hotpp_replay(self._handle,self._stream.cuda_stream))
            return dict(self._outputs)


__all__ = ["NativeInference"]
