"""Full Flash training against independent ordinary FP64 HotPP steps."""
import copy
import os

import pytest
import torch

from hotpp.entrypoints.train import get_model
from hotpp.loss import Loss
from hotpp.training import TrainingRuntime
from hotpp.utils import EnvPara
from unittests.test_long_range import configuration, environment
from unittests.test_training_pme_element import _batch


def _make(pme, cdq=False):
    targets = ("charge", "dipole", "quadrupole") if cdq else ("charge", "dipole")
    cfg = configuration("pme", targets) if pme else configuration()
    EnvPara.ELEMENT_MODE = "node_i" if pme else "none"
    cfg["Model"].update(nEmbedding=16, nHidden=16, nLayer=3, eleMode=EnvPara.ELEMENT_MODE)
    cfg["Model"]["RadialLayer"]["nHidden"] = [16, 16]
    model = get_model(cfg, [7, 31], .2, [-2., -3.], 1.7, 4.).float()
    if pme:
        model.models["main"].lr_model.grid_space.fill_(.7)
    return model


def test_opt_in_graph_and_device_checks():
    model = _make(False)
    loss = Loss({"energy": 1.})
    with pytest.raises(ValueError, match="mode=flash"):
        TrainingRuntime(model, ["energy"], loss, cuda_graph=True)
    with pytest.raises((ValueError, RuntimeError), match="Flash training requires"):
        TrainingRuntime(model, ["energy"], loss, mode="flash")


@pytest.mark.skipif(os.environ.get("HOTPP_TEST_CUDA") != "1", reason="opt-in CUDA training test")
@pytest.mark.parametrize("pme,graph,cdq,props", [
    (False, True, False, ["energy"]),
    (False, True, False, ["energy", "forces", "virial", "stress"]),
    (True, False, False, ["forces", "virial"]),
    (True, True, False, ["energy", "forces", "virial", "stress"]),
    (True, False, True, ["forces", "virial"]),
    (True, True, True, ["energy", "forces", "virial", "stress"]),
])
def test_flash_steps_with_updated_parameters_and_changing_neighbors(pme, graph, cdq, props):
    model = _make(pme, cdq).cuda().train()
    state_names = tuple(model.state_dict())
    loss_fn = Loss({name: 1. for name in props})
    rt = TrainingRuntime(model, props, loss_fn, mode="flash", long_range=pme, cuda_graph=graph)
    assert rt.fused_layers == (0, 1, 2)
    opt = torch.optim.SGD(model.parameters(), lr=.001)
    for step in range(4):
        b = _batch(props, step % 2)
        b["coordinate"][0, 0] += step * .013
        if step in (1, 2):
            for k in ("idx_i", "idx_j", "offset"):
                b[k] = b[k].flip(0)[step:]
        b[props[0] + "_t"].add_(.014 * step)
        b = {k: (v.float() if v.is_floating_point() else v).cuda() for k, v in b.items()}
        ref = copy.deepcopy(model).double()
        truth = {k: v.double() if v.is_floating_point() else v.clone() for k, v in b.items()}
        ref(truth, props, create_graph=True)
        expected = loss_fn.get_loss(truth)
        (expected * .37).backward()
        opt.zero_grad(set_to_none=True)
        actual, _ = rt(b)
        (actual * .37).backward()
        if cdq:
            head = model.models["main"].readout_layer.layer_dict["quadrupole"]
            assert any(p.grad is not None and p.grad.abs().max() > 0 for p in head.parameters())
        torch.testing.assert_close(actual.double(), expected, atol=3e-5, rtol=3e-5)
        for name in props:
            torch.testing.assert_close(rt.last_predictions[name+"_p"].double(), truth[name+"_p"],
                                       atol=5e-5, rtol=5e-5)
        for name, p in model.named_parameters():
            target = ref.get_parameter(name).grad
            if target is None:
                assert p.grad is None, name
            else:
                torch.testing.assert_close(p.grad.double(), target, atol=3e-5, rtol=2e-4,
                                           msg=lambda msg: f"{name} step {step}: {msg}")
        assert not b["coordinate"].requires_grad and "rij" not in b
        opt.step()
    assert tuple(model.state_dict()) == state_names
    if graph:
        assert rt.graph.replays == 3 and len(rt.graph.buckets) == 1


@pytest.mark.skipif(os.environ.get("HOTPP_TEST_CUDA") != "1", reason="opt-in CUDA training test")
@pytest.mark.parametrize("cdq", [False, True])
def test_lightning_flash_gradient_accumulation_and_checkpoint(cdq):
    from hotpp.model.model_interface import LitAtomicModule
    cfg = configuration("pme", ("charge", "dipole", "quadrupole")) if cdq else configuration()
    props = ["energy", "forces", "virial"]
    cfg["Train"].update(targetProp=props, weight=[1., 2., 2.],
                        acceleration=dict(mode="flash", longRange=cdq, cudaGraph=True))
    cfg["Train"]["Optimizer"].update(type="AdamW", implementation="fused")
    module = LitAtomicModule(_make(pme=cdq, cdq=cdq).cuda(), cfg)
    module.log = lambda *args, **kwargs: None
    opt = module.get_optimizer()
    keys = tuple(module.state_dict())
    ref = copy.deepcopy(module.model).double()
    losses = []
    for step in range(3):
        data = _batch(props, False)
        data["coordinate"][0, 0] += .02 * step
        data["energy_t"].add_(step * .1)
        batch = {k: (v.float() if v.is_floating_point() else v).cuda() for k, v in data.items()}
        loss = module.training_step(batch, step)
        if step:
            losses.append(loss)
            truth = {k: v.double() if v.is_floating_point() else v.clone() for k, v in batch.items()}
            ref(truth, props, create_graph=True)
            (module.loss_calculator.get_loss(truth) / 2).backward()
    (sum(losses) / 2).backward()
    for name, p in module.model.named_parameters():
        target = ref.get_parameter(name).grad
        if target is not None:
            torch.testing.assert_close(p.grad.double(), target, atol=3e-5, rtol=2e-4)
    opt.step()
    assert module._training_runtime.graph.replays == 2
    assert tuple(module.state_dict()) == keys
    clone = LitAtomicModule(_make(pme=cdq, cdq=cdq).cuda(), cfg)
    clone.load_state_dict(module.state_dict(), strict=True)
    clone.get_optimizer().load_state_dict(opt.state_dict())
    module.on_fit_start()
    assert not hasattr(module, "_training_runtime")
