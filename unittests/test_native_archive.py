r"""Test v1 export on CPU, with optional standalone C++ consumers.

From the checkout, in bash (replace sm_89 with the target architecture):

    export HOTPP_NATIVE_ARCHIVE_VERIFY=/tmp/hotpp_verify
    g++ -std=c++17 -O2 -I/usr/local/cuda/include -DHOTPP_OFFLINE_VERIFY_MAIN \
        hotpp/native_cuda/offline.cpp -lcrypto -o "$HOTPP_NATIVE_ARCHIVE_VERIFY"
    python -m pytest -q unittests/test_native_archive.py

    export HOTPP_NATIVE_ARCHIVE_RUNNER=/tmp/hotpp_runner
    nvcc -std=c++17 -O3 -arch=sm_89 -Ihotpp/native_cuda \
        hotpp/native_cuda/{engine.cu,messages.cu,linear.cu,offline.cpp} \
        unittests/native_archive_runner.cpp -lcublas -lcrypto -o "$HOTPP_NATIVE_ARCHIVE_RUNNER"
    HOTPP_TEST_CUDA=1 python -m pytest -q unittests/test_native_archive.py

On systems with only the OpenSSL 3 runtime use -l:libcrypto.so.3 for -lcrypto.
The compensated deployment test requires SM80 or newer.
"""
import hashlib
import io
import os
import struct
import subprocess

import pytest
import torch

from hotpp.native_cuda._binding import Weights
from hotpp.native_cuda.archive import export_model, export_weights
from unittests.test_fused_trajectory import _frames, _model, _references
from unittests.test_inference import environment


# Independent wire contract. Do not import private layout constants from the writer.
_PREFIX = struct.Struct("<8sIIQ")
_TAG = (b"MiaoNet/node_j/TensorSilu;Z;angstrom;eV;eV/angstrom;eV/angstrom^3;"
        b"norm=folded;fp32;hermite3-inline;optional=fp16x3-v1\n")
_HEADER = struct.Struct("<6I4f")
_START = _PREFIX.size + len(_TAG)
_VERIFY = os.getenv("HOTPP_NATIVE_ARCHIVE_VERIFY")
_RUNNER = os.getenv("HOTPP_NATIVE_ARCHIVE_RUNNER")


def test_vector_tables_preserve_archive(tmp_path):
    """In-memory kernel layout must never change the portable v1 format."""
    class PackedLibrary:
        hotpp_prepare_float4 = True

        @staticmethod
        def hotpp_accepts_float4(_):
            return True

    weights = Weights(_model(64), False)
    original = export_weights(weights, tmp_path / "plain.hotpp")
    weights.prepare_layout(PackedLibrary)
    weights.prepare_layout(PackedLibrary)
    assert weights.vector_tables
    assert export_weights(weights, tmp_path / "packed.hotpp") == original


@pytest.mark.parametrize("width,compensated", [(16, False), (32, True), (64, True)])
def test_native_archive_export(tmp_path, width, compensated):
    model = _model(width)
    original = {k: t.clone() for k, t in model.state_dict().items()}
    path = tmp_path / "model.hotpp"
    sha = export_model(model, path, compensated=compensated)
    data = path.read_bytes()
    assert sha == hashlib.sha256(data).hexdigest()
    assert data[-32:] == hashlib.sha256(data[:-32]).digest()
    assert _PREFIX.unpack_from(data) == (b"HOTPPN1\0", 1, 1, len(data) - _PREFIX.size - 32)
    assert data[_PREFIX.size:_START] == _TAG
    c, depth, nz, active, requested, pairs, _, _, _, cutoff = _HEADER.unpack_from(data, _START)
    assert (c, depth, nz, active, requested, cutoff) == (width, 3, 32, 2, compensated, 5.)
    # Width 32 uses on-the-fly TF32 splits and keeps ordinary archive weights.
    assert bool(pairs) == (compensated and width == 64)
    # Only real species are stored. The all-NaN rows in the in-memory sparse
    # embedding must not leak into the archive.
    offset = _START + _HEADER.size
    for z in (7, 31):
        assert struct.unpack_from("<I", data, offset)[0] == z
        offset += 8 + 4*c
    assert struct.unpack_from("<II", data, offset) == (0, 3)
    second = tmp_path / "new.hotpp"
    assert export_weights(Weights(model, compensated), second) == sha
    assert second.read_bytes() == data
    assert original.keys() == model.state_dict().keys()
    for k, t in model.state_dict().items():
        assert torch.equal(t, original[k]), k


def test_native_archive_preserves_existing_file(tmp_path):
    path = tmp_path / "existing.hotpp"
    path.write_bytes(b"original")
    with pytest.raises(FileExistsError):
        export_model(_model(16), path)
    assert path.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("case,reason", [
    ("normalization", "normalization"),
    ("unowned", "Unowned tensor"),
    ("transpose", "transpose"),
    ("compensation", "packing rule"),
    ("exact", "inline radial"),
])
def test_native_archive_rejects_invalid_weights(tmp_path, case, reason):
    packed = case == "compensation"
    weights = Weights(_model(64 if packed else 16), packed,
                      radial_table=False if case == "exact" else "inline")
    if case == "normalization":
        weights.potential.mean = float("nan")
    elif case == "unowned":
        weights.potential.last = None
    elif case == "transpose":
        pair = weights.layers[0].channel[0]
        pair.reverse.w = pair.forward.w
    elif packed:
        half = next(t for t in weights.storage if t.dtype == torch.float16)
        half.view(-1)[0] += 32
    with pytest.raises(ValueError, match=reason):
        export_weights(weights, tmp_path / "bad.hotpp")
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(not _VERIFY, reason="set HOTPP_NATIVE_ARCHIVE_VERIFY to the CPU verifier")
@pytest.mark.parametrize("width,compensated", [(16, False), (32, True), (64, True)])
def test_cpp_archive_reader(tmp_path, width, compensated):
    path = tmp_path / "model.hotpp"
    sha = export_model(_model(width), path, compensated=compensated)
    result = subprocess.run([_VERIFY, path, sha], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert f"{sha} width={width} layers=3 cutoff_A=5" in result.stdout
    assert "Z=7 31" in result.stdout
    assert ("packed_pairs=0 " not in result.stdout) == (compensated and width == 64)


@pytest.mark.skipif(not _VERIFY, reason="set HOTPP_NATIVE_ARCHIVE_VERIFY to the CPU verifier")
def test_cpp_archive_rejects_corruption(tmp_path):
    path = tmp_path / "model.hotpp"
    sha = export_model(_model(16), path)
    data = path.read_bytes()

    def reject(payload, expected, trusted=None):
        path.write_bytes(payload)
        trusted = trusted or hashlib.sha256(payload).hexdigest()
        result = subprocess.run([_VERIFY, path, trusted], capture_output=True, text=True, timeout=60)
        assert result.returncode == 1 and expected in result.stderr, (expected, result)

    # A valid embedded digest cannot establish that the file is the original.
    forged = bytearray(data[:-32])
    forged[-4] ^= 1
    reject(forged + hashlib.sha256(forged).digest(), "Trusted SHA-256", sha)
    reject(data[:16], "archive size")
    reject(data[:-1], "Archive SHA-256")
    reject(data[:_START] + b"\xff" + data[_START+1:], "Archive SHA-256")

    # Recompute both hashes so malformed but self-consistent files exercise
    # the reader's bounds, finite-value, sparse-species and path validation.
    species = _START + _HEADER.size
    row = 8 + 16*4
    for offset, replacement, error in [
            (12, 2, "engine ABI"),
            (16, 0, "payload length"),
            (_START, 17, "channel count"),
            (_START + 24, 0x7fc00000, "Nonfinite"),
            (species + row, 7, "count or flags"),
            (species + 2*row + 4, 11, "coupling count"),
            (species + 2*row + 8, 1, "archive layout")]:
        body = bytearray(data[:-32])
        struct.pack_into("<I", body, offset, replacement)
        reject(body + hashlib.sha256(body).digest(), error)


@pytest.mark.skipif(not _RUNNER or os.getenv("HOTPP_TEST_CUDA") != "1",
                    reason="set HOTPP_TEST_CUDA=1 and HOTPP_NATIVE_ARCHIVE_RUNNER")
@pytest.mark.parametrize("width,compensated", [(32, False), (32, True), (64, False), (64, True)])
@pytest.mark.parametrize("wide", [False, True])
def test_cpp_archive_replay_against_fp64(tmp_path, width, compensated, wide):
    model = _model(width)
    frames = _frames()
    n = len(frames["left"]["atomic_number"])
    capacity = max(len(frame["idx_i"]) for frame in frames.values()) + 3
    request = io.StringIO()
    print(n, capacity, len(frames), file=request)
    for frame in frames.values():
        # The ordinary FP64 oracle and the C++ reader see identical geometry.
        for key, tensor in frame.items():
            if wide and key in ("coordinate", "offset"):
                frame[key] = tensor.double() + (2**18 if key == "coordinate" else 0.)
            elif tensor.is_floating_point():
                frame[key] = tensor.float().double()
        print(len(frame["idx_i"]), frame["volume"].item(), file=request)
        for key in ("atomic_number", "coordinate", "idx_i", "idx_j", "offset", "scaling"):
            print(*frame[key].flatten().tolist(), file=request)
    refs = _references(model, frames)
    path = tmp_path / "model.hotpp"
    sha = export_model(model, path, compensated=compensated)
    command = [_RUNNER, path, sha] + (["double"] if wide else [])
    result = subprocess.run(command, input=request.getvalue(),
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert len(lines) == len(frames)
    for (name, frame), line in zip(frames.items(), lines):
        values = torch.tensor([float(token) for token in line.split()], dtype=torch.float64)
        assert values.isfinite().all(), name
        energy, forces, virial, stress = values.split([1, 3*n, 9, 9])
        volume = frame["volume"].item()
        for key, got, scale in (("energy", energy, 1/n), ("forces", forces, 1.),
                                ("virial", virial, 1/n), ("stress", stress, volume/n)):
            error = (got - refs[name][key].flatten()).abs().max().item() * scale
            assert error < (1e-4 if key == "energy" else 1e-3), (name, key, error)
        torch.testing.assert_close(stress * volume, -virial, atol=1e-6, rtol=2e-5)
        # A stale replay can still pass an absolute bound on weak random forces.
        moving = forces.reshape(n, 3)[6]
        if name == "isolated":
            assert moving.abs().max() < 1e-8
        elif name in ("left", "right", "restored", "return"):
            target = refs[name]["forces"][6]
            assert target.abs().max() > 1e-8
            assert (moving - target).abs().max() < .02 * target.abs().max()
