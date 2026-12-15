import logging, time, yaml, os, shutil
import numpy as np
import torch
from torch import nn
import pytorch_lightning as pl
from pytorch_lightning.utilities import rank_zero_only
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel
from ase.data import atomic_numbers
from ..utils import setup_seed, expand_para, EnvPara
from ..model import (
    MiaoNet,
    MiaoMiaoNet,
    LitAtomicModule,
    MultiAtomicModule,
    TwoBody,
    SpinMiaoNet,
    SOCSpinMiaoNet,
    GroundEnergy,
)
from ..layer.cutoff import *
from ..layer.embedding import AtomicEmbedding
from ..layer.radial import *
from ..data import LitAtomsDataset


# 别管Warning不Warning，只要能跑不就行
import warnings

warnings.filterwarnings(action="ignore", message="Checkpoint directory")
warnings.filterwarnings(action="ignore", message="Mean of empty slice")
warnings.filterwarnings(action="ignore", message="The dirpath has changed from")
warnings.filterwarnings(
    action="ignore", message="invalid value encountered in double_scalars"
)

# torch.set_float32_matmul_precision("high")
log = logging.getLogger(__name__)

DefaultPara = {
    "workDir": os.getcwd(),
    "seed": np.random.randint(0, 100000000),
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "precision": "float",
    "strategy": "auto",
    "Data": {
        "path": os.getcwd(),
        "trainBatch": 32,
        "testBatch": 32,
        "std": "force",
        "mean": None,
        "groundEnergy": None,
        "nNeighbor": None,
        "elements": None,
        "numWorkers": 0,
        "pinMemory": False,
        "persistentWorkers": False,
        "prefetchFactor": 2,
        "batchType": "structure",
        "meta": None,
    },
    "Model": {
        "longRange": {"targetProp": [], "method": ""},
        "net": "miao",
        "shareRadialPara": False,
        "convMode": "node_j",
        "eleMode": "none",
        "updateEdge": "no_update",
        "activateFn": "silu",
        "nEmbedding": 64,
        "nLayer": 5,
        "maxRWay": 2,
        "maxMWay": 2,
        "maxOutWay": 2,
        "tensorReadout": "none",
        "maxNBody": 3,
        "nHidden": 64,
        "targetWay": {0: "site_energy"},
        "CutoffLayer": {
            "type": "poly",
            "p": 5,
        },
        "RadialLayer": {
            "type": "besselMLP",
            "nBasis": 8,
            "nHidden": [64, 64, 64],
            "activateFn": "silu",
        },
        "Repulsion": 0,
        "Spin": False,
        "SpinPairBasis": {
            "includeP0": False,
        },
        "SpinSelfHead": {
            "enable": False,
            "useNodeInfo": True,
            "nHidden": [64, 64],
            "zeroInit": True,
        },
    },
    "Train": {
        "acceleration": {"mode": "none", "compileMode": "default", "longRange": False, "cudaGraph": False},
        "maxEpoch": 10000,
        "maxStep": 1000000,
        "allowMissing": False,
        "huberDelta": -1.0,
        "targetProp": ["energy", "forces"],
        "weight": [0.1, 1.0],
        "forceScale": 0.0,
        "evalStepInterval": 50,
        "evalEpochInterval": 1,
        "logInterval": 50,
        "saveStart": 1000,
        "evalTest": True,
        "gradClip": None,
        "Optimizer": {
            "type": "Adam",
            "amsGrad": True,
            "weightDecay": 0.0,
            "learningRate": 0.01,
        },
        "LrScheduler": {
            "type": "constant",
        },
        "emaDecay": 0.0,
    },
}


class SaveModelCheckpoint(ModelCheckpoint):
    """
    Saves model.pt for eval
    """

    def _save_checkpoint(self, trainer: "pl.Trainer", filepath: str) -> None:
        super()._save_checkpoint(trainer, filepath)
        dirname = os.path.dirname(filepath)
        modelname = os.path.basename(filepath)[:-5]
        if trainer.is_global_zero:
            torch.save(
                trainer.lightning_module.model, os.path.join(dirname, f"{modelname}.pt")
            )
            shutil.copy(
                os.path.join(dirname, f"{modelname}.ckpt"),
                os.path.join(dirname, "best.ckpt"),
            )
            shutil.copy(
                os.path.join(dirname, f"{modelname}.pt"),
                os.path.join(dirname, "best.pt"),
            )

    def _remove_checkpoint(self, trainer: "pl.Trainer", filepath: str) -> None:
        super()._remove_checkpoint(trainer, filepath)
        modelpath = filepath[:-4] + "pt"
        if trainer.is_global_zero:
            if os.path.exists(modelpath):
                os.remove(modelpath)


class LogAllLoss(pl.Callback):

    def __init__(self, properties) -> None:
        super().__init__()
        self.properties = properties
        self.title = False

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.global_rank == 0:
            if not self.title:
                content = f"{'epoch':^10}|{'step':^10}|{'lr':^10}|{'total':^21}"
                for prop in self.properties:
                    content += f"|{prop:^21}"
                log.info(content)
                self.title = True

            loss_metrics = trainer.callback_metrics

            # 检查是否有 val_loss（sanity check 阶段可能没有）
            if "val_loss" not in loss_metrics:
                return

            epoch = trainer.current_epoch
            step = trainer.global_step
            lr = trainer.optimizers[0].param_groups[0]["lr"]

            # val_loss: Lightning 已自动全局聚合的 epoch 平均值
            val_loss = np.sqrt(loss_metrics["val_loss"].detach().cpu().numpy())

            # train_loss: 当前 step 当前卡的值（训练开始前可能没有）
            if "train_loss" in loss_metrics:
                train_loss = np.sqrt(loss_metrics["train_loss"].detach().cpu().numpy())
                content = f"{epoch:^10}|{step:^10}|{lr:^10.2e}|{train_loss:^10.4f}/{val_loss:^10.4f}"
                for prop in self.properties:
                    train_prop = np.sqrt(
                        loss_metrics[f"train_{prop}"].detach().cpu().numpy()
                    )
                    val_prop = np.sqrt(
                        loss_metrics[f"val_{prop}"].detach().cpu().numpy()
                    )
                    content += f"|{train_prop:^10.4f}/{val_prop:^10.4f}"
            else:
                # 训练开始前只显示 val loss
                content = (
                    f"{epoch:^10}|{step:^10}|{lr:^10.2e}|{'N/A':^10}/{val_loss:^10.4f}"
                )
                for prop in self.properties:
                    val_prop = np.sqrt(
                        loss_metrics[f"val_{prop}"].detach().cpu().numpy()
                    )
                    content += f"|{'N/A':^10}/{val_prop:^10.4f}"
            log.info(content)


def update_dict(d1, d2):
    for key in d2:
        if key in d1 and isinstance(d1[key], dict):
            update_dict(d1[key], d2[key])
        else:
            d1[key] = d2[key]
    return d1


def get_stats(data_dict, dataset):
    if data_dict["meta"] is not None:
        with open(data_dict["meta"]) as f:
            stats = yaml.load(f, Loader=yaml.FullLoader)
        n_neighbor = stats["nNeighbor"]
        elements = stats["elements"]
        ground_energy = stats["ground_energy"]
        std = stats["std"]
        mean = stats["mean"]
    else:
        if type(data_dict["nNeighbor"]) is float:
            n_neighbor = data_dict["nNeighbor"]
        else:
            n_neighbor = float(dataset.n_neighbor_mean)

        dataset_elements = dataset.all_elements
        if isinstance(data_dict["elements"], list):
            elements = data_dict["elements"]
        else:
            elements = dataset_elements

        if type(data_dict["groundEnergy"]) is float:
            ground_energy = [data_dict["groundEnergy"]] * len(elements)
        elif isinstance(data_dict["groundEnergy"], list):
            ground_energy = data_dict["groundEnergy"]
        else:
            try:
                ground_by_element = dict(zip(dataset_elements, dataset.ground_energy))
                ground_energy = [ground_by_element[e] for e in elements]
            except:
                ground_energy = [0.0] * len(elements)
        if type(data_dict["mean"]) is float:
            mean = data_dict["mean"]
        else:
            mean = 0.0
        if type(data_dict["std"]) is float:
            std = data_dict["std"]
        else:
            try:
                std = dataset.forces_std
            except:
                std = 1.0
        dataset._train_dataloader = None
        dataset._valid_dataloader = None

    EnvPara.ELEMENTS = elements
    log.info(f"n_neighbor   : {n_neighbor}")
    log.info(f"all_elements : {elements}")
    log.info(f"ground_energy  : {ground_energy}")
    log.info(f"std   : {std}")
    log.info(f"mean  : {mean}")
    return ground_energy, mean, std, n_neighbor, elements


def get_cutoff(p_dict):
    cutoff = p_dict["cutoff"]
    cut_dict = p_dict["Model"]["CutoffLayer"]
    if cut_dict["type"] == "cos":
        return CosineCutoff(cutoff=cutoff)
    elif cut_dict["type"] == "cos2":
        return SmoothCosineCutoff(cutoff=cutoff, cutoff_smooth=cut_dict["smoothCutoff"])
    elif cut_dict["type"] == "poly":
        return PolynomialCutoff(cutoff=cutoff, p=cut_dict["p"])
    else:
        raise Exception(
            "Unsupported cutoff type: {}, please choose from cos, cos2, and poly!".format(
                cut_dict["type"]
            )
        )


def get_radial(p_dict, cutoff_fn):
    cutoff = p_dict["cutoff"]
    radial_dict = p_dict["Model"]["RadialLayer"]
    if "gaussian" in radial_dict["type"]:
        radial_fn = BehlerG2(
            r_max=cutoff, n_max=radial_dict["nBasis"], cutoff_fn=cutoff_fn
        )
    elif "bessel" in radial_dict["type"]:
        radial_fn = BesselPoly(
            r_max=cutoff, n_max=radial_dict["nBasis"], cutoff_fn=cutoff_fn
        )
    elif "chebyshev" in radial_dict["type"]:
        if "minDist" in radial_dict:
            r_min = radial_dict["minDist"]
        else:
            r_min = 0.5
            log.warning(
                "You are using chebyshev poly as basis function, but does not given 'minDist', "
                "this may cause some problems!"
            )
        radial_fn = ChebyshevPoly(
            r_max=cutoff, r_min=r_min, n_max=radial_dict["nBasis"], cutoff_fn=cutoff_fn
        )
    else:
        raise Exception("Unsupported radial type: {}!".format(radial_dict["type"]))
    if "MLP" in radial_dict["type"]:
        radial_fn.cutoff_fn = None
        if radial_dict["activateFn"] == "silu":
            activate_fn = nn.SiLU()
        elif radial_dict["activateFn"] == "relu":
            activate_fn = nn.ReLU()
        else:
            raise Exception(
                "Unsupported activate function in radial type: {}!".format(
                    radial_dict["activateFn"]
                )
            )
        return MLPPoly(
            n_hidden=radial_dict["nHidden"],
            radial_fn=radial_fn,
            activate_fn=activate_fn,
            cutoff_fn=cutoff_fn,
        )
    else:
        return radial_fn


def get_spin_radial(p_dict, elements):
    spin_max = p_dict["maxSpin"]
    spin_min = p_dict.get("minSpin", 0.001)
    spin_radial_dict = p_dict.get(
        "SpinRadialLayer", p_dict.get("Model", {}).get("SpinRadialLayer", {})
    )
    spin_radial_type = spin_radial_dict.get("type", "chebyshev")
    if spin_radial_type in ["linear", "linearChebyshev"]:
        if isinstance(spin_max, (dict, list, tuple)) or isinstance(
            spin_min, (dict, list, tuple)
        ):
            return ElementLinearSpinChebyshevPoly(
                spin_max=spin_max,
                elements=elements,
                spin_min=spin_min,
                n_max=12,
            )
        return LinearSpinChebyshevPoly(
            spin_max=spin_max, spin_min=spin_min, n_max=12
        )
    if spin_radial_type not in ["chebyshev", "quadraticChebyshev"]:
        raise ValueError(f"Unsupported spin radial type: {spin_radial_type}")
    if isinstance(spin_max, (dict, list, tuple)) or isinstance(
        spin_min, (dict, list, tuple)
    ):
        return ElementSpinChebyshevPoly(
            spin_max=spin_max,
            elements=elements,
            spin_min=spin_min,
            n_max=12,
        )
    return SpinChebyshevPoly(spin_max=spin_max, spin_min=spin_min, n_max=12)


def get_model(p_dict, elements, mean, ground_energy, std, n_neighbor):
    model_dict = p_dict["Model"]
    target = p_dict["Train"]["targetProp"]
    target_way = {}
    if (
        ("energy" in target)
        or ("site_energy" in target)
        or ("forces" in target)
        or ("virial" in target)
        or ("stress" in target)
        or ("spin_torques" in target)
    ):
        target_way["site_energy"] = 0

    long_range = model_dict.get("longRange", {})
    lr_targets = long_range.get("targetProp", [])
    lr_method = long_range.get("method", "")
    if lr_method not in ("", "ewald", "pme"):
        raise ValueError("Model.longRange.method must be empty, ewald or pme")
    if any(prop not in ("charge", "dipole", "quadrupole") for prop in lr_targets):
        raise ValueError("Model.longRange.targetProp supports charge, dipole and quadrupole")
    if "quadrupole" in lr_targets and (
        lr_method != "pme" or not {"charge", "dipole"}.issubset(lr_targets)
    ):
        raise ValueError("Quadrupoles require PME with both charge and dipole")
    if "quadrupole" in lr_targets and model_dict.get("tensorReadout", "none") != "none":
        raise ValueError("CDQ-PME requires tensorReadout=none")
    if bool(lr_targets) != bool(lr_method):
        raise ValueError("Long-range targets and method must be enabled together")
    if lr_method and (model_dict["net"] != "miao" or "site_energy" not in target_way):
        raise ValueError("Long-range interactions require an ordinary miao energy model")
    if 'charge' in lr_targets:
        target_way["charge"] = 0
    if 'dipole' in lr_targets:
        target_way["dipole_pme"] = 1
    if 'quadrupole' in lr_targets:
        target_way["quadrupole"] = 2

    if "dipole" in target:
        target_way["dipole"] = 1
    if "polarizability" in target:
        target_way["polar_diag"] = 0
        target_way["polar_off_diagonal"] = 2
    if "direct_forces" in target:
        target_way["direct_forces"] = 1
    if "peratom_tensor" in target:
        target_way["peratom_tensor_diag"] = 0
        target_way["peratom_tensor_offdiag"] = 2
    if "l3_tensor" in target:
        target_way["l3_tensor_diag"] = 1
        target_way["l3_tensor_offdiag"] = 3
    if "peratom_l3_tensor" in target:
        target_way["peratom_l3_tensor_diag"] = 1
        target_way["peratom_l3_tensor_offdiag"] = 3
    cut_fn = get_cutoff(p_dict)
    emb = AtomicEmbedding(
        elements, model_dict["nEmbedding"]
    )  # only support atomic embedding now
    radial_fn = get_radial(p_dict, cut_fn)
    max_r_way = expand_para(model_dict["maxRWay"], model_dict["nLayer"])
    max_out_way = expand_para(model_dict["maxOutWay"], model_dict["nLayer"])
    tensor_readout = model_dict.get("tensorReadout", "none")
    if tensor_readout not in ("none", "quadratic", "cubic", "dpa4c"):
        raise ValueError("Model.tensorReadout must be none, quadratic, cubic or dpa4c")
    if tensor_readout == "none":
        max_out_way[-1] = max(target_way.values())
    elif (model_dict["net"] != "miao" or "site_energy" not in target_way
          or any(key not in ("site_energy", "charge", "dipole_pme") for key in target_way)
          or max_out_way[-1] != 2 or max_r_way[-1] < 2):
        raise ValueError("Tensor readout requires ordinary miao energy/forces/virial, maxOutWay=2 and final maxRWay>=2")
    output_dim = expand_para(model_dict["nHidden"], model_dict["nLayer"])
    max_n_body = expand_para(model_dict["maxNBody"], model_dict["nLayer"])

    if model_dict["net"] == "miao":
        model = MiaoNet(
            embedding_layer=emb,
            radial_fn=radial_fn,
            n_layers=model_dict["nLayer"],
            max_r_way=max_r_way,
            max_out_way=max_out_way,
            output_dim=output_dim,
            activate_fn=model_dict["activateFn"],
            target_way=target_way,
            mean=mean,
            std=std,
            norm_factor=n_neighbor,
            tensor_readout=tensor_readout,
            lr_method=lr_method,
        ).to(p_dict["device"])
    elif model_dict["net"] == "miaomiao":
        model = MiaoMiaoNet(
            embedding_layer=emb,
            radial_fn=radial_fn,
            n_layers=model_dict["nLayer"],
            max_r_way=max_r_way,
            max_out_way=max_out_way,
            max_n_body=max_n_body,
            output_dim=output_dim,
            activate_fn=model_dict["activateFn"],
            target_way=target_way,
            mean=mean,
            std=std,
            norm_factor=n_neighbor,
        ).to(p_dict["device"])
    elif model_dict["net"] == "spinmiao":
        max_r_way = expand_para(
            model_dict["maxRWay"], model_dict["nLayer"] + model_dict["nSpinLayer"]
        )
        max_out_way = expand_para(
            model_dict["maxOutWay"], model_dict["nLayer"] + model_dict["nSpinLayer"]
        )
        output_dim = expand_para(
            model_dict["nHidden"], model_dict["nLayer"] + model_dict["nSpinLayer"]
        )
        max_m_way = expand_para(model_dict["maxMWay"], model_dict["nSpinLayer"])
        spin_radial_fn = get_spin_radial(p_dict, elements)
        if model_dict["soc"]:
            model = SOCSpinMiaoNet(
                embedding_layer=emb,
                spin_radial_fn=spin_radial_fn,
                radial_fn=radial_fn,
                n_layers=model_dict["nLayer"],
                n_spin_layers=model_dict["nSpinLayer"],
                max_r_way=max_r_way,
                max_m_way=max_m_way,
                max_out_way=max_out_way,
                output_dim=output_dim,
                activate_fn=model_dict["activateFn"],
                target_way=target_way,
                mean=mean,
                std=std,
                norm_factor=n_neighbor,
            ).to(p_dict["device"])
        else:
            model = SpinMiaoNet(
                embedding_layer=emb,
                spin_radial_fn=spin_radial_fn,
                radial_fn=radial_fn,
                n_layers=model_dict["nLayer"],
                n_spin_layers=model_dict["nSpinLayer"],
                max_r_way=max_r_way,
                max_m_way=max_m_way,
                max_out_way=max_out_way,
                output_dim=output_dim,
                activate_fn=model_dict["activateFn"],
                target_way=target_way,
                mean=mean,
                std=std,
                norm_factor=n_neighbor,
                include_p0=model_dict.get("SpinPairBasis", {}).get(
                    "includeP0", False
                ),
                spin_self_head=model_dict.get("SpinSelfHead", None),
            ).to(p_dict["device"])

    assert isinstance(model_dict["Repulsion"], int), "Repulsion should be int!"
    module_dict = {"main": model}
    if "site_energy" in target_way:
        module_dict["ground_energy"] = GroundEnergy(
            atomic_number=elements, ground_energy=ground_energy
        )
    if model_dict["Repulsion"] > 0:
        assert (
            "site_energy" in target_way
        ), "Only support 'repulsion' when learning energy"
        module_dict["repulsion"] = TwoBody(
            embedding_layer=emb, cutoff_fn=cut_fn, k_max=model_dict["Repulsion"]
        )

    return MultiAtomicModule(module_dict)


def main(
    *args,
    input_file="input.yaml",
    output_folder="outDir",
    load_model=None,
    load_checkpoint=None,
    **kwargs,
):
    is_rank0 = int(os.environ.get("RANK", "0")) == 0

    # Default values
    p_dict = DefaultPara
    with open(input_file) as f:
        update_dict(p_dict, yaml.load(f, Loader=yaml.FullLoader))

    # === rank0 专属：创建输出目录 & 写文件 ===
    p_dict["outputDir"] = os.path.join(p_dict["workDir"], output_folder)
    if is_rank0:
        if os.path.exists(p_dict["outputDir"]):
            i = 1
            while os.path.exists(f"{p_dict['outputDir']}{i}"):
                i += 1
            shutil.move(p_dict["outputDir"], f"{p_dict['outputDir']}{i}")
            os.system(f"cp log.txt input.yaml allpara.yaml {p_dict['outputDir']}{i}")
        os.makedirs(p_dict["outputDir"])

        with open("allpara.yaml", "w") as f:
            yaml.dump(p_dict, f)

    # === 所有进程必须执行：随机种子 & 环境参数 ===
    setup_seed(p_dict["seed"])
    log.info("Using seed {}".format(p_dict["seed"]))

    EnvPara.ELEMENT_MODE = p_dict["Model"]["eleMode"]
    EnvPara.CONV_MODE = p_dict["Model"]["convMode"]
    EnvPara.EDGE_UPDATE_MODE = p_dict["Model"]["updateEdge"]
    EnvPara.SHARE_RADIAL_PARA = p_dict["Model"]["shareRadialPara"]
    if p_dict["precision"] == "double":
        EnvPara.FLOAT_PRECISION = torch.float64
    # === 所有进程必须执行：数据集 & dataloader ===
    log.info(f"Preparing data...")
    dataset = LitAtomsDataset(p_dict)
    dataset.setup()
    ground_energy, mean, std, n_neighbor, elements = get_stats(p_dict["Data"], dataset)
    stats = {
        "cutoff": float(p_dict["cutoff"]),
        "nNeighbor": float(n_neighbor),
        "elements": elements,
        "ground_energy": [float(e) for e in ground_energy],
        "std": float(std),
        "mean": float(mean),
    }
    if is_rank0:
        with open("metadata.yaml", "w") as f:
            yaml.dump(stats, f)
    if load_model is not None and "ckpt" not in load_model:
        log.info(f"Load model from {load_model}")
        model = torch.load(load_model, weights_only=False)
    else:
        ## TODO
        # mean and ground energy?
        model = get_model(p_dict, elements, mean, ground_energy, std, n_neighbor)
        model.register_buffer("all_elements", torch.tensor(elements, dtype=torch.long))
        model.register_buffer(
            "cutoff", torch.tensor(p_dict["cutoff"], dtype=torch.float64)
        )
    if load_model is not None and "ckpt" in load_model:
        lit_model = LitAtomicModule.load_from_checkpoint(
            load_model, model=model, p_dict=p_dict
        )
    else:
        lit_model = LitAtomicModule(model=model, p_dict=p_dict)
    if load_checkpoint is not None:
        ckpt = torch.load(load_checkpoint)
        p_dict["Train"]["maxEpoch"] += ckpt["epoch"]
        p_dict["Train"]["maxStep"] += ckpt["global_step"]
    # === rank0 专属：logger & callbacks ===
    logger = pl.loggers.TensorBoardLogger(save_dir=p_dict["outputDir"])
    callbacks = [
        SaveModelCheckpoint(
            dirpath=p_dict["outputDir"],
            filename="{epoch}-{step}-{val_loss:.4f}",
            save_top_k=5,
            monitor="val_loss",
        ),
        LearningRateMonitor(),
        LogAllLoss(p_dict["Train"]["targetProp"]),
    ]
    trainer = pl.Trainer(
        strategy=p_dict["strategy"],
        logger=logger,
        callbacks=callbacks,
        default_root_dir=".",
        max_epochs=p_dict["Train"]["maxEpoch"],
        max_steps=p_dict["Train"]["maxStep"],
        enable_progress_bar=False,
        log_every_n_steps=p_dict["Train"]["logInterval"],
        val_check_interval=p_dict["Train"]["evalStepInterval"],
        check_val_every_n_epoch=p_dict["Train"]["evalEpochInterval"],
        gradient_clip_val=p_dict["Train"]["gradClip"],
        inference_mode=not lit_model.required_derivatives,
    )

    if load_checkpoint is not None:
        log.info(f"Load checkpoints from {load_checkpoint}")
        trainer.fit(
            lit_model,
            train_dataloaders=dataset.train_dataloader(),
            val_dataloaders=dataset.val_dataloader(),
            ckpt_path=load_checkpoint,
        )
    else:
        trainer.fit(lit_model, datamodule=dataset)


if __name__ == "__main__":
    main()
