"""Check the units and acceptance gates used in the public GPU timing tool."""
import os

import pytest
import torch

from tools.benchmark_native import compare, errors
from unittests.test_fused_trajectory import _model
from unittests.test_inference import batch, environment


def test_virial_and_stress_error_units():
    reference = {"energy_p": torch.zeros(1), "forces_p": torch.zeros(8, 3),
                 "virial_p": torch.zeros(1, 3, 3), "stress_p": torch.zeros(1, 3, 3)}
    output = dict(reference, virial_p=torch.full((1, 3, 3), .004),
                  stress_p=torch.full((1, 3, 3), -.004 / 32))
    report = errors(output, reference, 8, volume=32)
    for name in ("virial", "stress"):
        assert report[name]["max_abs"] == pytest.approx(.0005)
    with pytest.raises(ValueError, match="volume"):
        errors(output, reference, 8, volume=0)
    with pytest.raises(AssertionError):
        errors(dict(output, stress_p=-output["stress_p"]), reference, 8, volume=32)
    for key in ("virial_p", "stress_p"):
        with pytest.raises(RuntimeError, match="FP64 comparison"):
            errors({**output, key: output[key] * 3}, reference, 8, volume=32)


@pytest.mark.skipif(os.getenv("HOTPP_TEST_CUDA") != "1", reason="explicit GPU opt-in")
def test_benchmark_virial_and_stress(request):
    before = torch.get_float32_matmul_precision()
    request.addfinalizer(lambda: torch.set_float32_matmul_precision(before))
    report = compare(_model(64), batch(), ["flash", "native_cuda"], 2, .001, stress=True,
                     native_workspace_bytes=64 << 20)
    native = report["routes"]["native_cuda"]
    assert native["external_workspace"] == native["full_workspace_bytes"]
    assert native["retained_layers"] == 0
    assert native["external_workspace"] <= native["workspace_limit_bytes"] == 64 << 20
    assert report["properties"] == ["energy", "forces", "virial", "stress"]
    assert report["weights_unchanged"]
    for route in report["routes"].values():
        assert route["captures"] == 1 and route["median_ms"] > 0
        assert set(route["pre"]) == set(route["post"]) == set(report["properties"])
