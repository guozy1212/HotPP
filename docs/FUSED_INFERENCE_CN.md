# HotPP Flash 融合推理

**`backend="flash"` 和 `backend="fused"` 是同一个后端的两个名称。** 两者使用相同的实现和默认参数，已有 `fused` 代码可以继续使用。省略 `backend` 仍使用旧的 `fast` 路径。直接调用原始 PyTorch 模型可以关闭推理后端。无需修改权重或重新训练。

## 接入已有程序

在装有 CUDA PyTorch 和 Triton 的 Linux 环境中，从包含本版代码的仓库根目录执行 `python -m pip install -e .`。在原有 `PreparedInference` 初始化处显式设置以下三项即可复现完整加速配置。若已有 `fuse_radial=True`，请先移除它。

```python
runtime = PreparedInference(
    model,
    backend="flash",
    radial_table="inline",
    compensated=True,
)
```

两种名称都默认关闭插值和补偿式矩阵乘法。只写 `backend="flash"` 会使用融合算子、原始径向网络和常规 FP32 矩阵乘法。上面的完整配置包含两项数值近似，换模型后需验收精度。原有容量参数、输入模式和编译选项可以继续使用。默认容量系数为 1.2，可选用数值参数 `capacity_factor=1.05` 作为较小预留的起点。当前没有自动缩容功能。

## 用 ASE 读取单点结构

训练程序保存的完整 Python 模型可以直接使用。仅对来源可信的完整模型使用 `weights_only=False`。`.ckpt` 需要先恢复成模型对象。旧 ASE 接口通过 `torch.jit.load` 读取的 TorchScript 文件不能直接传给此接口。

```python
import torch
from ase.io import read
from hotpp.inference import PreparedInference

torch.set_float32_matmul_precision("highest")
model = torch.load("best.pt", map_location="cpu", weights_only=False)
model = model.cuda().float().eval().requires_grad_(False)
runtime = PreparedInference(model, backend="flash", radial_table="inline", compensated=True)
result = runtime.predict_atoms(read("POSCAR", format="vasp"))
print(result["energy_p"].item(), result["forces_p"].shape)
print(runtime.backend, runtime.fused_layers, runtime.captures)
```

`predict_atoms` 逐帧在 CPU 上用 ASE 构建有向邻居，自动传入周期位移和单位形变矩阵，返回可跨步保存的独立 GPU 张量。它不会调用结构原有的计算器。第一帧包含准备和捕获开销，后续结构复用同一实例。单步模型计时不包含 ASE 建邻居和主机传输。

## 直接传入 GPU 上的单帧 batch

```python
import torch
from hotpp.inference import PreparedInference

torch.set_float32_matmul_precision("highest")
# model 是已恢复的普通 MiaoNet 或其复合模型。batch 含一帧及完整有向邻居。
model = model.cuda().float().eval().requires_grad_(False)
runtime = PreparedInference(
    model,
    properties=("energy", "forces"),
    backend="flash",
    radial_table="inline",
    compensated=True,  # 可选。去掉这一行即可使用常规 FP32 矩阵乘法
)
print(runtime.fused_layers)  # 实际采用融合实现的层号，从 0 开始
with torch.enable_grad():
    result = runtime(batch)
energy = result["energy_p"].detach().clone()
forces = result["forces_p"].detach().clone()
```

同一模型连续使用同一个实例。保存跨步输出时要复制，下一次图重放会覆盖输出缓冲区。更新权重或更换设备后重新建立实例。不要将推理实例写回 checkpoint。不要用 `torch.inference_mode()` 禁用坐标求导。

| 配置 | 适用条件 |
|---|---|
| `backend="fast"` | 旧的优化推理路径，默认值 |
| `backend="flash"` 或 `backend="fused"` | 逐边消息和方向导数采用融合核，保留原始径向网络 |
| 另设 `radial_table=True` | 使用经校验的三次 Hermite 插值，单独计算每条边的三组径向因子 |
| 另设 `radial_table="inline"` | 在消息和求导内核内插值，省去三组逐边因子及其梯度的大数组，优先用于较大体系 |
| 另设 `compensated=True` | 对符合条件的通道矩阵及输入梯度启用补偿式矩阵乘法。默认关闭，可与径向表独立选择 |

插值是一种可选近似。准备时用 FP64 计算节点值和斜率，检查存成 FP32 后在每段的 1/4、1/2、3/4 位置与原函数及其导数是否相符。未通过会加密网格，达到上限仍不满足时拒绝创建。截断函数单独解析计算。启用前请在代表性结构上对照完整双精度模型，检查能量、力及所需应力。若模型不适合插值，可保留 `backend="fused"` 并设置 `radial_table=False`。

## 如何分层对照

1. 用原始模型的 FP64 输出检查误差，以已编译并捕获的 `backend="fast"` 计时作为基线。
2. 使用 `backend="fused", radial_table="inline"` 检查融合消息计算、径向插值和常规 FP32 投影。
3. 保持层、输入和边容量相同，再设 `compensated=True`，检查矩阵乘法带来的额外收益。建议在多个等密度扩胞上逐一检查。每步重新传入几何与邻居，预热后轮换顺序计时，窗口两端同步 GPU。按同轮的基线耗时除以新耗时，再取中位数。每原子步微秒数等于整步毫秒数乘 1000 再除以原子数。

补偿式矩阵乘法将输入分块、权重分行，以 2 的整数次幂缩放，拆成 FP16 主项和缩放后的 FP16 余项。计算主项乘积和两个交叉项，使用 FP32 累加，省去余项相乘。梯度使用单独分解的转置权重。只对展平后至少 4096 行、输入和输出宽度均在 64、128、192、256 之中的矩阵启用。准备时检查两个方向的权重重构误差，任一元素相对误差超过 2×10⁻⁶ 或幅值越界则保留常规投影。该检查只约束权重。运行时同一块输入中相差悬殊的分量仍可能下溢，强相消也可能放大相对误差。对这种模型请关闭该选项。此近似不能保证与常规 FP32 逐位相同。

## 输入和运行边界

- 采用项目的 Linux CUDA 环境。开发环境为 PyTorch 2.11.0+cu128、配套 Triton、RTX 4090。运行设备与模型相同，保持 FP32 highest，关闭 autocast。仅支持冻结模型及一次能量求导。训练力损失需要更高阶导数，训练仍走原入口。
- 每次调用传入新的几何量。至少包含 `coordinate[N,3]`、`atomic_number[N]`、`batch[N]`、`n_atoms[1]`、`idx_i[E]`、`idx_j[E]`、`offset[E,3]`、`scaling[1,3,3]`。应力还需 `volume[1]`，长程另需 `cell[1,3,3]`。不要传入此前模型调用留下的距离、方向或矩缓存。重复使用输入时注意原生模型会修改输入字典。
- 邻居表由调用方构建。提供每条物理有向边和对应周期镜像位移。可以改变邻居的顺序、数量或身份。融合后端在每次图重放时重新计算两个方向的 CSR 索引，同一步所有层复用。不要把边索引或偏移列为静态输入。物理边端点必须有效。
- `staged_inputs=True` 允许把 FP64 几何和整数边输入复制到持久的模型缓冲区，几何在此转换为 FP32。此模式求 virial 或 stress 时需显式指定 `static_input_keys=("scaling",)` 且保持该张量不变。若 scaling 本身变化，使用普通输入模式。
- 默认预留 20% 的边容量并向上对齐。容量内缩短的尾部用 cutoff 外自环补齐，超出容量或原子数变化会重新准备。固定邻居对照可同时设置 `capacity_factor=1.0, capacity_multiple=1`。真实 MD 应评估重捕获开销。
- 适用于 `node_j`、无边更新、与元素无关且无偏置的径向混合。按耦合路径和通道数选择算子，支持 16、32、64、128 通道及 0→0/1/2、0/1/2→0/1/2、0/1/2→0 三类完整路径。其他层保留原路径。全模型没有适配层时给出错误，可显式使用 `fast`。并行策略根据矩阵形状、节点数和边容量选择，独立于元素种类、具体坐标和模型文件。
- 径向表适用于 Bessel 基、平滑 MLP 和受支持的多项式、余弦或平滑余弦截断。不可与 `fuse_radial=True` 同开。推理后端不新增长程求和算法，原长程约定仍适用。
- 只承诺已验证的数值容差。归约次序、通道投影合并和可选径向插值均可能影响末位。不同模型的误差需要分别验收。

## 计算路径与验证

1. `fused_topology.py` 每次从原始边表生成正反向分组。正向按中心原子汇总，反向可以按源原子归并梯度，也可以按中心原子读取梯度后以 FP32 原子加法累加到源原子。
2. `fused_message.py` 和 `fused_endpoints.py` 直接计算方向投影，保留一般二阶张量的全部九个分量。冻结的初始原子嵌入无需计算输入梯度，仍逐边计算距离和方向导数。`fused_forward.py` 分块处理邻居与通道，`fused_adjoint.py` 对邻居多的中间层复用同一中心的输出梯度。
3. `fused_inference.py` 按输出阶数合并路径投影、归一化和自相互作用的冻结权重。合成使用 FP64，执行默认使用 FP32，标量偏置只加一次。`fused_linear.py` 提供可选的补偿式投影。`fused_activation.py` 融合 TensorSilu 门控和残差。
4. `fused_radial.py` 生成并检查径向表。`fused_radial_inline.py` 在正反向内核中使用同样的径向函数和一阶导数。

运行单元检查时请分别使用支持 CUDA 和 CPU 解释器的进程。

```bash
HOTPP_TEST_CUDA=1 python -m pytest -q unittests
TRITON_INTERPRET=1 CUDA_VISIBLE_DEVICES="" HOTPP_TEST_CUDA=0 python -m pytest -q \
  unittests/test_fused_message.py unittests/test_fused_topology.py \
  unittests/test_fused_radial.py unittests/test_fused_activation.py \
  unittests/test_fused_forward.py unittests/test_fused_adjoint.py \
  unittests/test_fused_linear.py
```

测试包括完整张量公式与自动微分对照、无序边、跨 cutoff 更换邻居、周期回绕、倾斜晶胞、原子重排、同容量重放、扩容重捕获和旧入口检查。短程验证以同权重 FP64 普通模型为参考。能量误差限为 10⁻⁴ eV/atom，力分量为 10⁻³ eV/Å，virial 分量为 10⁻³ eV/atom。短测只能确认实现与参考的一致性，无法代替 DFT 拟合评估或长期 MD 稳定性检查。
