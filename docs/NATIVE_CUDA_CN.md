# HotPP 原生 CUDA 推理引擎

该后端用于已有普通 MiaoNet 的短程推理，一张图处理一个结构。训练接口及权重格式保持原样。选择后端时以实际工作负载的测量为准，原生实现仍在优化。

## Python 调用

```python
import torch
from hotpp.inference import PreparedInference

torch.set_float32_matmul_precision("highest")
# 仅对可信训练产物加载完整 Python 对象
model = torch.load("best.pt", map_location="cuda", weights_only=False)
model = model.float().eval().requires_grad_(False)
engine = PreparedInference(model, backend="native_cuda",
                           properties=("energy", "forces", "virial"),
                           radial_table="inline")
result = engine(batch)
energy = result["energy_p"].detach().clone()
forces = result["forces_p"].detach().clone()
virial = result["virial_p"].detach().clone()
print(engine.backend, engine.captures, engine.capacity, engine.native.workspace_bytes)
```

在循环外构造实例。同一实例每次调用都会更新坐标、种类、边和周期偏移。直接调用返回借用的 GPU 张量，下一次调用可能覆盖其内容。单点也可以用 `engine.predict_atoms(atoms)`，由 ASE 在 CPU 上构建邻居，返回独立的 GPU 张量。需要应力时加上 `"stress"`。训练生成的完整模型可以直接使用，Lightning checkpoint 需先恢复成模型对象，TorchScript 导出物不能直接用作构造参数。

| 选择 | 执行机制 |
|---|---|
| 直接调用原始模型 | PyTorch eager，可将独立副本转成 FP64 作对照 |
| `backend="fast"` | 原有优化版，仍是默认入口 |
| `backend="flash"` 或 `"fused"` | 同一套 Triton 融合内核。完整测速配置还需显式设置 `radial_table="inline", compensated=True` |
| `backend="native_cuda"` | 专用 CUDA C++ 图，原生求导，默认严格 FP32 矩阵乘法，能量用 FP64 累加 |

`compile_model` 和 `flatten` 是旧后端的 PyTorch 调度选项。原生引擎直接创建 CUDA Graph，热路径不经过 `torch.compile`、PyTorch 自动微分或 Triton 消息内核。通过 `PreparedInference` 调用时，`radial_table=False` 为默认值，逐层计算原始径向网络及一阶导数，使用额外的逐边暂存空间。显式设为 `"inline"` 启用经过建表校验的三次插值近似。换势后应先用多帧数据核验。兼容性检查失败会报告具体错误，不会无提示切换到其他后端。可以用同一份模型另建一个 Flash、fast 或 eager 参考实例。

## 支持范围

- Linux 或 WSL，单 NVIDIA GPU。输入模型是冻结的 FP32 MiaoNet，可附加 GroundEnergy。训练时保存的 FP64 cutoff 元数据可读。
- 原子类型嵌入、`node_j`、无边更新、全程等宽 16、32、64、128 通道、0→0/1/2 的首层、零个或多个完整 0/1/2 中间层以及 0/1/2→0 的末层。支持 TensorSilu、Bessel 加平滑 MLP、无偏置且与元素无关的径向混合、标量能量 MLP 读出。
- 能量、保守力、virial 和 stress。能量单独请求时跳过反向传播。纯能量和力请求不启动晶胞梯度归约。仅一阶导数。当前版本不处理自旋、长程电荷、张量不变量读出或训练损失。
- `compensated=True` 是独立的可选数值近似。支持的矩阵拆成两个半精度数，三次乘积用 FP32 累加；两个方向的权重重构检查不通过时使用普通 FP32 投影。实际打包情况记录在权重对象中，打包数不代表执行次数。归约顺序也可能影响末位。

## 输入、邻居与生命周期

调用者提供一帧的完整有向物理边。所有张量位于当前 GPU，整数可用 int32 或 int64。索引从零开始。长度单位 Å，能量单位 eV。

大晶胞建议用 FP64 提供 `coordinate` 和 `offset`。只要其中之一为 FP64，引擎就用双精度缓冲两者，在 GPU 上先算 `x[j] + offset − x[i]`，再将相对位移转成 FP32 用于网络计算。这样可避免较大的绝对坐标分别舍入后再相减。已经舍入的输入无法还原。网络权重、应变矩阵和体积仍为 FP32。两者都为 FP32 时保留原单精度路径。可从 `engine.native.geometry_dtype` 查看本次输入精度。切换精度会重新建图，连续调用建议保持输入类型一致。`predict_atoms` 在原生后端自动保留 ASE 的双精度几何。

| 字段 | 形状 | 含义 |
|---|---|---|
| `atomic_number` | N | 原子序数，必须在模型支持范围内 |
| `coordinate` | N×3 | 笛卡尔坐标 |
| `idx_i`, `idx_j` | E | 中心和邻居原子，二者均须有效 |
| `offset` | E×3 | 周期镜像笛卡尔偏移。同一原子对可有多个镜像。排除零距离 |
| `scaling` | 1×3×3 | 应变求导用线性变换，常用单位矩阵 |
| `volume` | 1 | 请求 stress 时的正体积，单位 Å³ |
| `batch`, `n_atoms` | N, 1 | 沿用单结构接口，batch 全零 |

调用者负责按当前几何和物理 cutoff 生成完整有向边，建议在 FP64 下完成邻居筛选。原生引擎不搜索邻居。每次重放都用当前边重建双向 CSR，重新计算距离和方向，随后在各层共享。邻居数减少时跳过容量内多余的槽位。Python 入口在原子数改变或边数超容量时重新建图。直接调用 C++ 时由调用方在写入前检查容量，空槽的中心索引用 `INT64_MIN` 标记。

每个并发执行流使用独立实例。可在目标流上调用 `engine.fresh_native()` 共享同一设备上的冻结权重。跨流使用前须先等待权重准备完成。各实例独立持有输入、输出、工作区和图。模型权重变化后请重新构造实例。

## 计算与导数

对每条边，令 `r=x[j]+offset-x[i]`、`d=|r|`、`u=r/d`。按中心累加标量、向量和矩阵路径，复用 `v·u`、`q=T u` 和 `u·q`。二阶张量保留全部九个独立分量。冻结的通道投影、归一化和自相互作用在准备时合成。反向使用每条路径的转置算子；`q=T u` 的方向导数使用 `Tᵀ`。对标量激活求 SiLU 导数，对高阶激活的门函数 `a=sigmoid(w‖x‖²+b)`，输入梯度为 `a g+2w a(1-a)(g·x)x`。

每层直接累加距离和方向的导数。各层结束后仅做一次坐标变换

```text
g_r = u g_d + (g_u − u (u·g_u))/d
F_i += g_r
F_j -= g_r
virial -= r_initial ⊗ g_r
stress = −virial / volume
```

virial 的两个索引按行向量晶胞右乘应变矩阵的约定排列。非单位变换下返回变换后笛卡尔力。周期自镜像的净坐标力为零，其晶胞导数仍须保留。力单位 eV/Å，virial 为 eV，stress 为 eV/Å³。

请求梯度时，每层保留通道映射结果和激活前张量。反传时原位写入激活梯度，投影完成后同一块存储又可用于特征梯度。最后一层只输出标量，输入梯度可借用路径工作区的空闲部分。只求能量时，各层可以共用临时特征缓冲。原生工作区由 CUDA 分配，独立于 Torch 显存统计。

64 通道模型的各层若具有相同截断函数，内核按 `float4` 连续读取每段三次多项式的系数。Python 在初始化时重排一次冻结表，独立文件仍使用原始布局。每步根据当前距离计算一次截止函数值和导数。各层保留自己的插值密度，分别计算区间编号和局部坐标。不同截断函数或不兼容的布局继续使用逐层计算。

### 高配位与矩阵计算

通道变换使用现有的 64×64 FP32 权重及其转置副本。标量、向量和矩阵三个秩的任务在同一次内核启动中分块执行，各自使用独立权重，反向按模型的残差结构累加。当首层消息核已经生成逐位对称的方向外积时，首层投影只读取上三角的 6 行，门函数的范数和反向投影仍按完整的 9 行计算。需要普通 9 行输入的路径保留全部分量。补偿权重与其他通道宽度保留原有矩阵实现。

高配位逐中心反向按每批 64 条边解码插值区间、方向和包络。在计算当前边的梯度时，可提前读取下一条边的三组系数。超出截断的边不贡献梯度。超过 64 个邻居时分批处理。

首层和末层也有专用的 64 通道内核。首层只需累加标量、向量和方向外积的 6 个独立分量，再写出完整的 3×3 矩阵。末层前向按特征来源遍历反向 CSR，复用同一个原子的特征，分别向相关中心写入 3 个标量。首末层反向直接对标量、向量点积和二次型求导。二次型的方向导数使用 `(T + Tᵀ) u`，其中包含一般张量的上下三角。边和梯度不跨步保留。

图捕获时，64 通道中间层按边容量选择调度策略。实际工作量由本步的 CSR 和真实截断决定。对于每原子至少 16 个槽位且可共享截止函数的内联表，前向把 51 个累加量缩为 46 个，输出接口仍然保留 51 个分量。

- 标量乘 `u ⊗ u` 的路径只有 6 个独立分量。其余三条矩阵路径保留全部 9 项。
- 以 `f₁`、`f₂` 表示两条径向权重。两个标量分别等于 `f₁ v ⊗ u` 和 `f₂ (T u) ⊗ u` 的迹。反传时将两个标量梯度分别加到对应矩阵的对角线上。调整归约顺序会带来浮点末位差异。
- 严格 FP32 反传在同一个核中依次处理激活、投影和消息求导。每个中心只加载一次激活梯度，直接在寄存器中计算投影，避免写出整层路径梯度。不同中心向同一邻居累加梯度时使用原子加法，结果不保证逐位复现。
- 低配位且可共享截止函数时，反向将每条边的两个 warp 的结果先在共享内存中合并，一次写回几何梯度。每组最多处理 32 条边，一个中心可以有多组，超过 32 个邻居也不截断。
- 显式开启补偿计算时，对兼容的 64 倍数矩阵，准备阶段将权重高低项按 Tensor Core 所需顺序交错存放。每步用 FP32 累加三项乘积。权重打包耗时计入准备阶段，空间计入原生工作区。该模式仍通过补偿投影计算输入梯度。

兼容的 FP32 中间层把向量与矩阵的投影、门函数和残差加法合并。每个线程处理 4 个输出通道的全部分量，直接计算范数并更新残差，需要反向时才保留激活前的值。前向使用权重原有的 FP32 转置副本，SM80 及以上通过异步拷贝预取下一块输入与权重。

当原子数超过 2,048、通道数为 64、可共享截断函数且反向投影兼容时，每次只物化至多 2,048 个中心的 51 路前向结果。所有源原子的特征已在本层开始前准备好，所以跨块的边仍然读取完整特征。路径工作区按 `max(16 N, 51 × 2048) × 64` 个 FP32 数分配，给末层反传留足空间。该优化自动选择，无需手工设置分块大小。仅请求能量时使用原来的临时特征复用策略。

关闭插值时，原生 CUDA 核同时计算 Bessel 基的值和导数。每层 MLP 将原函数值和切向导数按行拼接，一次乘法同时传递两者，偏置只加到原函数值，激活后导数按链式法则更新。截断函数及其导数在最后一次映射前应用。正向和反向分别重算该层的值与斜率，复用同一段逐边工作区。第一版独立文件导出仅包含内联径向表，关闭插值时请保留 Python 模型。

## 构建和独立部署

Python 路径按需调用 nvcc，将只含程序的共享库放到 `$XDG_CACHE_HOME/hotpp/native_cuda` 或用户缓存目录。预编译示例以 RTX 4090 为例，其他显卡应指定对应 SM。

```bash
cmake -S hotpp/native_cuda -B build/native -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DHOTPP_OFFLINE=ON
cmake --build build/native --parallel 3
export HOTPP_NATIVE_LIBRARY="$PWD/build/native/libhotpp_native.so"
```

补偿矩阵内核要求实现该指令的编译目标为 `compute_80` 或更高。仅含旧目标 PTX 的库即使在较新显卡上加载，也会在准备补偿路径时报告不兼容。可以按实际显卡重新编译，或使用严格 FP32。该检查不改变每步计算。

离线加载功能可选，需要 OpenSSL 的 libcrypto。用 `hotpp.native_cuda.archive.export_model(model, path)` 离线保存新文件并记录返回的 SHA-256。文件包含处理后的模型参数，按原始权重的保密等级管理。C++ 调用方使用 `offline.h` 中的 `hotpp::offline::Model(path, expected_sha256)`，创建持有固定设备指针的 `Frame`，再用 `model.prepare(frame, n, capacity, stream)` 生成计划。每步更新输入缓冲，调用 `plan.replay(stream)`。保留所有缓冲区及其所有者直到流上工作完成。外部可信校验和用于验证来源，内部摘要只检验完整性。

C++ 也可向 `model.prepare(frame, n, capacity, stream, Geometry64{positions, offsets})` 传入两块双精度设备缓冲。此时可以将 `frame.positions` 和 `frame.offsets` 置空。原四参数调用仍接受 FP32。升级旧预编译库后如需双精度输入，请重新编译。

## 回归与比较

```bash
HOTPP_TEST_CUDA=1 python -m pytest -q unittests/test_native_cuda.py unittests/test_native_archive.py
python tools/benchmark_native.py --model /data/best.pt --structure /data/POSCAR \
  --output /data/benchmarks/run.json --windows 6 --profile
```

使用可信的原始模型和仓库外的输出路径。比较同一帧的完整能量及力，预热后交替执行。用每轮的耗时比值取中位数，分别记录初始化、图捕获、误差和峰值分配。eager 与 FP64 对照在大结构上需要更多显存。此工具的计时不包括外部邻居搜索或积分。独立文件的 C++ 验证器与九帧重放程序需要单独编译，在 `unittests/test_native_archive.py` 开头附有构建命令和两个可选环境变量。缺少相关程序时，pytest 会跳过对应的独立程序测试。
