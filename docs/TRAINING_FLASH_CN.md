# Flash 训练

在原训练 YAML 中合并下面的字段，保留模型、数据、损失、学习率及其余优化器参数。以下为单卡 PME 的示例。

```yaml
device: cuda
precision: float
Train:
  acceleration:
    mode: flash
    longRange: true
    cudaGraph: true
  Optimizer:
    implementation: fused
```

短程模型将 `longRange` 设为 `false`。长程模型的物理定义仍来自 `Model.longRange`。
已有配置默认 `mode: none`。可以在原始模型上新训或从原检查点续训。验证、保存及推理仍使用原模型。
`implementation: fused` 选择 PyTorch 的 Adam 或 AdamW 融合实现，优化器更新在图外执行。

## 运行条件

- Linux 或 WSL2 的 NVIDIA GPU。实测环境为 RTX 4090、Python 3.12、PyTorch 2.11.0+cu128 和配套 Triton。需要 PyTorch 的 `torch.library.custom_op` 接口。无需编译 Native CUDA 扩展。
- 使用 FP32，矩阵乘法精度保持 `highest`，关闭自动混合精度。使用标准 MiaoNet、`convMode: node_j`、`updateEdge: no_update`。支持 0、1、2 阶标准张量积路径，融合层的通道宽度可选 16、32、64、128。部分层无法融合时保留原有 layout 计算，全部不匹配时提示使用 `mode: layout`。
- 推荐标签为 `energy`、`forces`、`virial`、`stress`，按需组合。训练不使用冻结参数的推理实例，也不需要设置径向插值表。每次计算都使用当前权重，支持力与位力损失所需的参数混合二阶导数。
- `cudaGraph` 默认关闭。打开时限单卡短程或 PME 模型，支持主势和基态能量项。使用标准均方误差或带缺失标签掩码的均方误差。在创建运行时之前完成设备放置和参数冻结。改变设备、参数存储或冻结范围后应重新创建运行时。
- 结构大小或 PME 网格组合高度分散时，图复用率会下降。可以关闭 `cudaGraph` 单独使用融合算子，或对照[动态形状编译模式](TRAINING_ACCELERATION_CN.md)。Ewald 可用 `longRange: true` 搭配 `cudaGraph: false`。

## 每个训练步做了什么

| 部分 | 实现 | 用途 |
| --- | --- | --- |
| 元素相关映射 | 在元素较少时先做共享矩阵乘法，再选取对应元素通道 | 避免为每条边物化整块权重矩阵 |
| 径向网络 | 每步用最新参数合并适配的 MLP 末层和三路混合 | 减少逐边线性层和中间张量，同时保留两组参数的梯度 |
| 消息传递 | 按本批次邻居重建双向 CSR，融合张量积和邻居求和 | 减少高阶边张量读写 |
| 力和位力反传 | 直接计算方向导数和 Hessian 向量积 | 避免显式构造二阶导数矩阵，保留对径向参数及方向的导数 |
| PME | 按原网格分组，融合实数 FFT 频域能量及其导数 | 保留网格、插值阶数、自能和影响函数，减少中间存储 |
| CUDA Graph | 捕获预测、损失和参数梯度，优化器在图外更新 | 减少 CPU 发射开销。每步复制新批次数据和网格分组索引，直接读取更新后的权重 |

图按输入形状、边容量、PME 网格及分组大小区分。首次遇到新形状时先执行普通 Flash 训练，重复形状才录图。
所有层都能融合时，边数可在同一容量内变化，多余槽位按掩码置零。最多保留 16 个图，超出后新形状走普通 Flash。
每个图会占用额外显存。速度评估应分别记录录图开销、不同真实批次的平均时间和稳定重放时间。

## 验证

在仓库根目录、装好测试依赖的环境中运行以下命令。

```bash
HOTPP_TEST_CUDA=1 python -m pytest -q unittests/test_training*.py
```

测试覆盖普通 FP64 参考下的预测和逐参数梯度、首中末层混合二阶导数、空边、奇偶网格、三斜晶胞、非恒等应变、结构和标签变化、优化器更新与检查点。评估新模型时先对齐同一初始权重、同一批输入和同一损失配置，再比较计时。
