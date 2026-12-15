"""Small energy residuals must survive grouped CDQ training."""
import torch

from hotpp.loss import Loss
from hotpp.training import TrainingRuntime
from unittests.test_long_range import batch, build, environment, fresh


def test_split_pme_preserves_fp32_site_bias_order():
    model = build("pme", ("charge", "dipole", "quadrupole")).float()
    props = ["energy"]
    data = {k: v.float() if v.is_floating_point() else v for k, v in batch().items()}
    with torch.no_grad():
        # Isolate the rounding difference between adding the bias to each
        # atomic reference and adding the total bias after the reduction.
        for p in model.models["main"].readout_layer.parameters():
            p.zero_()
        bias = model.models["main"].readout_layer.layer_dict["site_energy"].layer2.linear.bias
        bias.fill_(2.5e-5)
        model.models["ground_energy"].ground_energy.copy_(torch.tensor([0., -1024.]))
    loss = Loss({"energy": 1.})
    data["energy_t"].fill_(-2048.001)
    expected = loss.get_loss(model(fresh(data), props, True))
    target_grad = torch.autograd.grad(expected, bias)[0]
    assert target_grad.abs().max() > 0
    runtime = TrainingRuntime(model, props, loss, mode="functional", long_range=True)
    actual, _ = runtime(data)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(torch.autograd.grad(actual, bias)[0], target_grad, atol=0, rtol=0)
