# ChunkKdaFwdFinalize C3 开发期验证与性能追踪

日期：2026-10-23
当前迭代：iter0011（设计完成，待实现）

## 1. 固定环境与目标

- 910B4 卡 4、Arch22、CANN 9.2.0、固定种子 20260817。
- **C3 增量主基线**：已接受 C1 wheel `26.9.1+iter.10.devfe8af4a`，其 kernel 与 `eecc7b35` 的 patch 已核验一致。
- **总体锚点**：`baseline_card4/summary.csv` 与原始 wheel `26.9.1+opt.kda.glm53.devef248b7`。
- 唯一变量：Arch22 `StageC0` 将 A/V 的 GM→L1 移到 QH `ComputeProduct` 之后，保留 AV 计算前的 MTE2→MTE1 和其他既有等待。
- 默认接受标准：chunk_kda_fwd 全矩阵 geomean ≥2%，无稳定 case 劣化 >1%；任一 case 劣化 >5% 立即回退。C1 的用户特批不自动套用。

## 2. 瓶颈与同步证明

T4096/T16384 的 Finalize AIC MTE2 为 82.9%/84.6%，Cube 为 13.2%/12.4%。Q/H 与 A/V 使用不同 L1 区域和 L0A/L0B，A/V 的搬运可与 QH MMAD 重叠。

执行顺序固定为：

```text
Load Q/H
等待 Q/H MTE2 ready 和既有 L0C free
ComputeProduct(QH, initC=true)
Load A/V
等待 A/V MTE2 ready（含尾块填零）
ComputeProduct(AV, initC=false，累加同一 L0C)
StoreOutput
```

- QH 前的 `l0OutputInFlight_` 等待不变，保护共享 L0C 的上一代 Fixpipe。
- AV `ComputeProduct` 前的 `l0OperandInFlight_` 等待不变，保护上一组 L0A/L0B 和 QH→AV 的累加顺序。
- AV 的 MTE2 ready 同时覆盖 A/V 搬运与尾块填零，禁止在 ready 前发起 L1→L0。
- 不新增或删除事件 ID，不改变 `ComputeProduct`、`LoadOperands`、L0 地址、A5 或 fused 路径。

## 3. 性能用例与测量

全部使用卡 4、预热 10、20 launch median、同会话 C1 基线一轮/候选两轮、完整 56 case。另报原始锚点、Finalize kernel-only、chunk 全矩阵、fused/V2 和其他算子漂移。

| case | 路径 | C1 基线聚合 µs | 原始锚点聚合 µs | 目标 |
| --- | --- | ---: | ---: | --- |
| T512 | fused | 937.149 | 957.589 | 不作为 C3 收益来源，稳定退化不超过1% |
| T1024 | fused | 1854.417 | 1856.877 | 同上 |
| T2048 | fused | 3637.683 | 3669.883 | 同上 |
| T4096 | V2 | 5935.719 | 5989.230 | 全矩阵达标且无不可接受退化 |
| T8192 | V2 | 10769.305 | 10871.058 | 同上 |
| T16384 | V2 | 20417.668 | 20639.482 | 同上 |
| T32768 | V2 | 40818.146 | 41234.335 | 同上 |

Finalize kernel 的 C1 基线分别为 T4096 481.620 µs、T8192 901.258 µs、T16384 1754.415 µs、T32768 3526.240 µs。原始终点分别为 481.220/899.748/1753.805/3528.041 µs。

| 模型 case | 轮次 / 状态 | 触发证据或预计关键路径 | 结构决策或候选与唯一主要变量 | 精度结果 | 性能前后值 | 瓶颈变化 | 依据或结论 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| chunk 全矩阵 | iter0011 / 待实测 | Finalize AIC MTE2 83%–85% | QH MMAD 后再搬 A/V；其他不变 | 待测 | 待测 | 待测 | 精度或收益不达标则回退 |

## 4. 验证计划与追溯

1. 构建明确 iter.11 wheel，核对加载版本和 patch SHA256。
2. GLM `chunk_kda_fwd` 两项冒烟，再跑完整 GLM 13/13。
3. ATK chunk_kda_fwd 全部 48 个精度 case，只允许既有 `{254,255,262,263,270,271}` 六个失败；检查 validRows=1/63、varlen、state/layout 与输出 layout。
4. ATK determinism=100、GLM fused/V2 各 100 轮、56/56 指纹；mssanitizer 沿用用户既有豁免，不记通过。
5. 精度完成后测完整 56-case 性能，并采 T4096/T16384 的 Pipe/Memory，检查 MTE2/Cube 重叠趋势与搬运字节是否不变。
6. 接受时更新正式设计和 ATK README 的全部模型 case，删除本开发期记录；失败则回退并归档。

| 设计项 | 代码位置与实际实现 | 开发期证据 |
| --- | --- | --- |
| QH 发射与 A/V 搬运重叠 | `StageC0` 的 Arch22 分支 | GLM/ATK 的 full/tail/varlen/layout 与确定性 |
| L0C 与 L0A/L0B 生命周期 | 原 `l0OutputInFlight_` / `l0OperandInFlight_` 等待 | 多 head、多 chunk、尾块和连续任务 |
| A/V ready 与尾块填零 | 移动后的 `MTE2_MTE1` 等待 | validRows=1/63 和不完整 chunk |
| 性能机制 | Finalize AIC MTE2/Cube 与 kernel median | C1 基线与候选两轮、原始锚点和 Pipe/Memory |
