# HotPP Flash 快速上手

**在 `PreparedInference` 中设置 `backend="flash"`。** 已用 `backend="fused"` 的程序可保持原样，两者调用同一套内核。省略 `backend` 时默认使用 `fast`。

## 1. 准备环境

使用本仓库的 `flash` 或 `native_cuda` 分支。已验证环境为 Linux 或 WSL2、NVIDIA GPU、支持 CUDA 12.8 的驱动、Python 3.12 和 PyTorch 2.11.0+cu128。Flash 使用 Triton，默认编译路径建议备好 GCC、G++ 和 Python 开发头文件。通常无需单独安装 CUDA Toolkit。

在源码根目录使用 [uv 安装说明](CLUSTER_INSTALL_UV_CN.md) 中的环境。已有可用环境可跳过安装。

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt -e .
uv pip check
```

安装后运行 `python -c "import torch, triton"`，确认两者都能导入。

## 2. 开启并验证

将可信的完整 MiaoNet 模型 `model.pt` 和结构 `POSCAR` 放在当前目录。把以下代码保存为 `flash_demo.py`，执行 `python flash_demo.py`。无需重训。仅对可信文件使用 `weights_only=False`，Lightning 检查点需先恢复为模型对象，TorchScript 文件不能直接传入。

```python
import torch
from ase.io import read
from hotpp.inference import PreparedInference

assert torch.cuda.is_available(), "PyTorch 未检测到 CUDA"
torch.set_float32_matmul_precision("highest")
model = torch.load("model.pt", map_location="cpu", weights_only=False)
model = model.cuda().float().eval().requires_grad_(False)
engine = PreparedInference(
    model,
    backend="flash",
    radial_table="inline",
    compensated=True,
    properties=("energy", "forces", "virial"),
)
result = engine.predict_atoms(read("POSCAR", format="vasp"))
print("总能量 (eV)", result["energy_p"].item())
print("力和位力的形状", result["forces_p"].shape, result["virial_p"].shape)
print("后端、融合层、捕获次数", engine.backend, engine.fused_layers, engine.captures)
```

输出如 `flash (0, 1) 1` 表示第 0、1 层已融合，CUDA 图已捕获一次。`fused_layers` 为空表示没有层命中融合内核。首次调用包含编译和捕获，连续推理请在循环外创建一次 `engine`。

示例开启径向插值和补偿矩阵乘法，换势后请先核对精度。只需融合算子时，删掉 `radial_table` 和 `compensated` 两行即可。使用径向表时请移除 `fuse_radial=True`。只算能量和力时，用 `properties=("energy", "forces")` 并去掉打印位力的代码。

已有 GPU 邻居表可直接调用 `engine(batch)`。详见 [Flash 输入与参数说明](FUSED_INFERENCE_CN.md)。
