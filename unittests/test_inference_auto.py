"""Automatic inference selection and replay on synthetic MiaoNet weights."""
import os

import pytest
import torch

from hotpp.inference import PreparedInference
from unittests.test_fused_trajectory import _frames, _model, _references
from unittests.test_inference import environment
from unittests.test_native_cuda import _check


_GPU = pytest.mark.skipif(os.getenv("HOTPP_TEST_CUDA") != "1", reason="explicit GPU opt-in")
_PROPS = ("energy", "forces", "virial", "stress")


@pytest.fixture(autouse=True)
def _precision():
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(previous)


def _reason(reason):
    assert isinstance(reason, str) and reason.strip()


def test_auto_model_compatibility_on_cpu():
    from hotpp.native_cuda.compatibility import flash_reason

    # NativeInference can execute width 32 when explicitly selected.
    # Automatic selection has a narrower, independently tested allowlist.
    assert flash_reason(_model(64)) is None
    _reason(flash_reason(_model(32)))


@pytest.mark.parametrize("kwargs,match", [
    ({"static_input_keys": ("idx_i",)}, "edge"),
    ({"static_input_keys": ("offset",)}, "edge"),
    ({"fuse_radial": True}, "radial_table"),
])
def test_auto_keeps_flash_option_validation(kwargs, match):
    # Reject contradictory options before even looking for a CUDA device.
    with pytest.raises(ValueError, match=match):
        PreparedInference(None, backend="auto", radial_table="inline",
                          compile_model=False, **kwargs)


def _assert_route(runtime, expected):
    assert runtime.requested_backend == "auto"
    assert runtime.backend == expected
    if expected == "native_cuda":
        assert runtime.fallback_reason is None
    else:
        _reason(runtime.fallback_reason)
        assert runtime.fused_layers == (0, 1, 2)


def _device(frame, *, wide=False):
    return {k: (v if wide or not v.is_floating_point() else v.float()).cuda()
            for k, v in frame.items()}


@_GPU
def test_auto_missing_library_uses_flash(monkeypatch):
    def missing(arch):
        raise FileNotFoundError("missing shared library")

    monkeypatch.setattr("hotpp.native_cuda.library", missing)
    model = _model(64).cuda()
    runtime = PreparedInference(model, backend="auto", compile_model=False, radial_table="inline")
    _assert_route(runtime, "flash")
    assert "missing shared library" in runtime.fallback_reason
    with pytest.raises(FileNotFoundError, match="missing shared library"):
        PreparedInference(model, backend="native_cuda", radial_table="inline")


@_GPU
@pytest.mark.parametrize("table,options", [
    (False, {}),
    (True, {}),
    ("inline", {"static_input_keys": ("atomic_number",)}),
    ("inline", {"staged_inputs": True}),
    ("inline", {"compensated": True}),
])
def test_auto_keeps_explicit_flash_options(table, options):
    runtime = PreparedInference(_model(64).cuda(), backend="auto", compile_model=False,
                                radial_table=table, **options)
    _assert_route(runtime, "flash")
    assert runtime.radial_table == table
    for option, value in options.items():
        assert getattr(runtime, option) == value


@_GPU
@pytest.mark.parametrize("width,backend", [(64, "native_cuda"), (32, "flash")])
def test_auto_geometry_replay_and_reference(width, backend, monkeypatch):
    model = _model(width)
    frames = _frames()
    ref = _references(model, frames)
    model.cuda()
    options = dict(properties=_PROPS, compile_model=False, capacity_multiple=64,
                   radial_table="inline", compensated=False)
    auto = PreparedInference(model, backend="auto", **options)
    _assert_route(auto, backend)
    flash = PreparedInference(model, backend="flash", **options)

    # A previously strained frame must never be strained a second time.
    inputs = _device(frames["left"])
    for name in ("has_add_scaling", "moment2", "moments", "rij", "dij", "uij", "_fused_csr"):
        with pytest.raises(ValueError, match="fresh geometry"):
            auto({**inputs, name: inputs["coordinate"]})
    assert auto.captures == 0

    observed = {}
    for name in ("left", "shuffled", "isolated", "right", "tilted", "reordered", "return"):
        frame = frames[name]
        data = _device(frame)
        # _check copies borrowed buffers before either runtime can reuse them.
        direct = _check(flash(data), ref[name], frame)
        actual = _check(auto(data), ref[name], frame)
        _assert_route(auto, backend)
        assert auto.captures == flash.captures == 1
        assert auto.capacity == flash.capacity >= len(frame["idx_i"])
        n = len(frame["coordinate"])
        for prop, tol in (("energy", 1e-4*n), ("forces", 1e-3), ("virial", 1e-3*n),
                          ("stress", 1e-3*n/frame["volume"].item())):
            torch.testing.assert_close(actual[prop], direct[prop], atol=tol, rtol=0)
        observed[name] = actual["forces"][6]

    # Absolute tolerances alone can miss a stale neighbor list for weak forces.
    assert observed["isolated"].abs().max() < 1e-8
    for name in ("left", "right", "return"):
        target = ref[name]["forces"][6]
        assert target.abs().max() > 1e-8
        assert (observed[name] - target).abs().max() < .02 * target.abs().max()

    wide = _device(frames["left"], wide=True)
    if backend == "flash":
        with pytest.raises(ValueError, match="FP32|staged"):
            auto(wide)
        assert auto.captures == 1
        return

    _check(auto(wide), ref["left"], frames["left"])
    assert auto.native.geometry_dtype == torch.float64
    assert auto.captures == 2
    _assert_route(auto, "native_cuda")

    # Dispatch is decided at construction. An execution failure must surface
    # to the caller, without constructing a Flash graph or changing routes.
    failure = RuntimeError("synthetic native replay failure")

    def fail_replay(self, batch):
        raise failure

    with monkeypatch.context() as patch:
        patch.setattr(type(auto.native), "__call__", fail_replay)
        with pytest.raises(RuntimeError) as caught:
            auto(wide)
        assert caught.value is failure
    _assert_route(auto, "native_cuda")
    _check(auto(wide), ref["left"], frames["left"])
    assert auto.captures == 2
