# 电荷、偶极和四极矩的 Ewald 与 PME 训练及推理

在标准 MiaoNet 配置中合并以下字段，保留其余数据、损失和优化器设置。模型会从二阶节点特征读出原子四极矩，使用包含长程项的总能量计算力和应力。旧电荷或偶极模型缺少四极矩头的参数，启用前需要训练相应的读出层。

```yaml
precision: float
Model:
  net: miao
  tensorReadout: none
  maxRWay: 2
  maxOutWay: 2
  longRange:
    method: pme
    targetProp: [charge, dipole, quadrupole]
Train:
  targetProp: [energy, forces]
  acceleration:
    mode: flash
    longRange: true
    cudaGraph: true
```

`Model.longRange.targetProp` 可选电荷、偶极和四极矩的任意非空组合。Ewald 和 PME 都支持下列配置。模型只创建所选多极矩的读出层。训练标签仍由 `Train.targetProp` 指定。

| 长程项 | `Model.longRange.targetProp` |
|---|---|
| C | `[charge]` |
| D | `[dipole]` |
| Q | `[quadrupole]` |
| CD | `[charge, dipole]` |
| CQ | `[charge, quadrupole]` |
| DQ | `[dipole, quadrupole]` |
| CDQ | `[charge, dipole, quadrupole]` |

普通训练可省略 `acceleration`。分组批处理可用 `mode: layout` 和 `longRange: true`，并关闭 `cudaGraph`。单卡 Flash 的通道、精度和录图条件见 [Flash 训练](TRAINING_FLASH_CN.md)。结构和网格分组频繁变化时，建议分别测试开启和关闭录图的耗时。

改用 Ewald 时，将 `method` 改为 `ewald`，并设置 `cudaGraph: false`。两种求解器都支持 `layout`、`functional`、`compile` 和 `flash`。Ewald 和电荷、偶极模型沿用相同的优化策略。

- 训练按结构批量计算半球倒格矢，复用相位的正弦和余弦。Flash 融合神经网络算子，长程部分使用批量张量运算。Ewald 支持推理录图，训练录图仍只适用于短程或 PME 模型。
- Ewald 的 `compile` 将网络、长程能量和力或应力求导放在同一张动态图中编译。启用四极矩时，损失使用图返回的预测值计算，以免编译器融合每原子能量归一化和相减，改变小残差。
- 固定晶胞的 Ewald 推理缓存六个独立的波矢乘积。计算应力或维里时，从可求导晶胞重新计算这些量。切换晶胞时按原规则重新准备推理图。

要启用 PME 拆分编译训练，将上例中的 `acceleration` 换成 `{mode: compile, longRange: true, cudaGraph: false}`。第一遍网络输出所选多极矩。PME 按网格分组求导，再按原子顺序合并各阶多极矩的能量导数。第二遍网络将所选多极矩的响应计入力和晶胞导数。启用四极矩时，两遍网络使用相同的去迹投影。`mode: functional` 使用同一求导逻辑，可用于编译前的数值对照。

## 约定

- 四极矩 PME 使用七阶插值。除标准读出外，可在 `eleMode: none` 下使用 `quadratic`、`cubic` 或 `dpa4c` 能量读出，并由单独的读出层生成所选多极矩。
- `quadrupole_p` 的形状为 `[N, 3, 3]`。从读出张量减去迹的三分之一乘单位阵，得到无迹张量 $Q$。
- 四极项在网格上加入 $\tfrac12 Q:\nabla\nabla W$，在倒空间对应 $-\tfrac12 k^T Q k$。电荷、偶极、四极矩共用一个密度网格，保留交叉作用。网格投影只取对称部分。
- 为兼容已有 CDQ 权重，自能修正使用整个无迹张量，包含反对称分量。每个原子的该项为 $-2\alpha^5\lVert Q\rVert_F^2/(5\sqrt{\pi})$，与其他 PME 项共同乘以 `norm_factor`。
- Ewald 将四极项和电荷合并为实部振幅 $q-\tfrac12 k^T Q k$，偶极贡献为 $i k\cdot d$。四极自能为 $-\lVert Q\rVert_F^2/[10\sigma^5(2\pi)^{3/2}]$，和倒空间求和一起乘以 `norm_factor`。Ewald 保留本分支的默认值 `90.0474`。从其他实现迁移时应核对训练时的取值，该系数不在 Ewald 的 `state_dict` 中。若原模型使用 `1.0`，请在创建训练或推理运行时前设置 `model.models["main"].lr_model.norm_factor = 1.0`。
- 单精度下，网格累加顺序和总能量的舍入都可能影响力损失的梯度。核对时应使用相同权重、几何和标签，分别检查力、长程能量和四极矩头的参数梯度。

## 推理与验证

`PreparedInference(model, backend="fast", compile_model=False)` 可用于已冻结的 CUDA 模型。使用元素相关径向混合的模型（如 `eleMode: node_i`）应使用 `fast` 推理后端。推理和训练的融合条件不同。直接调用普通模型可取得 `quadrupole_p` 和 `energy_lr`。

在仓库根目录运行以下测试。第一组使用独立的倒空间求和与自动微分检查网格计算，并覆盖混合晶胞、力、应力、训练反传与保存加载。第二组需要支持 Flash 的 NVIDIA GPU。

```bash
python -m pytest -q unittests/test_cdq*.py unittests/test_long_range.py
HOTPP_TEST_CUDA=1 python -m pytest -q unittests/test_cdq*.py unittests/test_long_range_inference.py unittests/test_training_flash.py
```
