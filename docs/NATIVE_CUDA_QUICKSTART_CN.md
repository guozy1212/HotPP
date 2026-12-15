# HotPP Native CUDA 快速上手

**在 `PreparedInference` 中设置 `backend="native_cuda"`，HotPP 会在首次创建实例时自动编译。** 适用于普通短程 MiaoNet，支持 16、32、64、128 通道的兼容模型。无需重训，也无需手动构建共享库。

## 1. 准备环境

使用本仓库的 `native_cuda` 分支。已验证环境为 Linux 或 WSL2、NVIDIA GPU、支持 CUDA 12.8 的驱动、Python 3.12 和 PyTorch 2.11.0+cu128。自动编译还需要 **CUDA Toolkit 12.8**（含 `nvcc`、头文件和 cuBLAS）、兼容的 C++17 编译器及可写的缓存目录。PyTorch 的 CUDA 运行库不包含这套编译工具。

在源码根目录使用 [uv 安装说明](CLUSTER_INSTALL_UV_CN.md) 中的环境。已有可用环境可跳过安装。

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt -e .
uv pip check
```

在运行推理的终端里检查工具链。如果 `nvcc` 不在搜索路径中，先设置 `CUDA_HOME` 为实际的 Toolkit 安装目录。

```bash
# 按需取消下一行注释并替换为实际路径
# export CUDA_HOME=/usr/local/cuda-12.8
export PATH="${CUDA_HOME:-/usr/local/cuda}/bin:$PATH"
unset HOTPP_NATIVE_LIBRARY
nvcc --version
g++ --version
```

## 2. 开启并验证

将可信的完整 MiaoNet 模型 `model.pt` 和结构 `POSCAR` 放在当前目录。把以下代码保存为 `native_demo.py`，执行 `python native_demo.py`。仅对可信文件使用 `weights_only=False`，Lightning 检查点需先恢复为模型对象，TorchScript 文件不能直接传入。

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
    backend="native_cuda",
    radial_table="inline",
    compensated=False,
    properties=("energy", "forces", "virial"),
)
result = engine.predict_atoms(read("POSCAR", format="vasp"))
print("总能量 (eV)", result["energy_p"].item())
print("力和位力的形状", result["forces_p"].shape, result["virial_p"].shape)
print("后端、捕获次数", engine.backend, engine.captures)
assert engine.native.raw_cuda_graph_exec()
```

首次输出 `native_cuda 1` 且断言通过，说明原生 CUDA 图已建立。编译产物默认保存在 `~/.cache/hotpp/native_cuda/`，设置了 `XDG_CACHE_HOME` 时改用该目录下的 `hotpp/native_cuda/`。相同环境后续启动可复用缓存，仍需保留 `nvcc`。连续推理请在循环外创建一次 `engine`。

显式指定 `native_cuda` 可避免 `auto` 在 16、32 通道模型上选择 Flash。示例使用严格 FP32 矩阵乘法和内联径向插值。换势后请先核对精度，关闭插值可设 `radial_table=False`。只算能量和力时，用 `properties=("energy", "forces")` 并去掉打印位力的代码。

大体系用 32 或 64 通道模型时，保持示例中的内联径向插值和严格 FP32 设置即可。支持的多层模型在显存紧张时会自动重算当前帧的部分中间结果。也可在构造时用 `workspace_limit_bytes` 限制引擎工作区。首次推理后，`engine.native.workspace_bytes` 给出实际字节数，`engine.native.retained_layers` 为 0 表示保留完整中间结果。模型、输入输出和外部邻居表另占显存。

已有 GPU 邻居表可直接调用 `engine(batch)`。详见 [原生引擎的模型限制、显存预算和输入说明](NATIVE_CUDA_CN.md)。
