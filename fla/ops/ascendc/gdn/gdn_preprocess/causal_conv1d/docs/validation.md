# CausalConv1d 开发期验证与性能追踪

日期：2026-10-22
当前迭代：iter0008 / U1（UPDATE planner 波次与尾波优化，待实现）

## 1. 固定环境

- 910B4 卡 4、arch22、CANN 9.2.0、固定种子 20260817。
- 基线 wheel：`26.9.1+opt.kda.glm53.devef248b7`；基线数据：`baseline_card4/summary.csv`。
- 目标 case：`gate/glm_perf/cases.json` 中全部 causal_conv1d_update decode/MTP，含 C24576 与 C3072。
- 卡 4 诊断：`reviews/all4_bound_candidates_20261022/`。
- 接受标准：UPDATE 全矩阵 geomean ≥2%，无稳定 case 劣化 >1%；任一 case 劣化 >5% 立即回退。

## 2. 基线 bound 与 task 证据

| case | baseline µs | 卡 4 诊断 |
| --- | ---: | --- |
| decode N1 | 13.530 | Scalar/固定段+尾波；48 task/40 核 |
| decode N32 C3072 | 15.000 | Scalar/MTE 固定段与尾波 |
| decode N32 | 24.700 | Vector/MTE/尾波混合 |
| decode N128 | 65.351 | Vector+高 GM 流量 |
| MTP N64 T6 | 124.582 | Vector+MTE，第二遍 state/x 读取可查 |

`ChooseCanonicalUpdateBaseDimChoice` 当前 exact 优先，N1/N8 为 48 task/40 核。U1 成本模型见 `reviews/all4_bound_candidates_20261022/profiling/update_tiling_cost_model.csv`。

## 3. U1 唯一变量与判读矩阵

仅修改 `ChooseCanonicalUpdateBaseDimChoice` 的候选与成本比较：增加 624/2464，exact/tail 一起按 `(waves,remainder,grid)` 比较。

- N1 期望 624/40；N8 期望 2464/10；N32 以上保持 4096/6；N32 C3072 期望 2048/2。
- 若 host 实际选择不符合模型，先修 planner，不进入性能。
- 若新选择导致小 N 没有收益或大 N/C3072 退化，按结果回退。
- 不把 weight 驻留、MTP 第二遍读取或 FN 改动混入本轮。

## 4. 验证计划

1. 构建明确 iter.8 wheel，核对加载版本与实际 baseDim/cnt/grid/blockDim。
2. GLM 精度与 ATK causal_conv1d accuracy；ATK 当前主要覆盖 FN，UPDATE 必须补定向：
   - decode N1/N8/N32/N64/N128、C3072；
   - MTP T4/T6 full/partial、accepted=0/1、varlen、channel tail；
   - FP16、bias、其他 W 作为受影响公共路径回归。
3. 确定性：相关 UPDATE case 100 轮逐位一致；56 个指纹保持 shape/dtype/布局。
4. 性能：UPDATE 全矩阵同会话 baseline/candidate 两轮；微秒 case 增到 50–100 launch，两轮偏差 >3% 的 case 不参与裁决。
5. 记录每核 task、时长和尾波变化；不能只凭 planner 模型宣称收益。
6. mssanitizer 沿用用户既有豁免，不记通过。
7. 归档：`iterations/iter0008_conv_update_tiling/`，含 change、build、精度、性能、分析和 verdict；失败也保留。

## 5. 性能追踪表

| 模型 case | 轮次 / 状态 | 触发证据或预计关键路径 | 候选与唯一变量 | 精度结果 | 性能前后值 | 瓶颈变化 | 依据或结论 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| UPDATE 全矩阵 | iter0008 / 待实测 | 小 N 固定段/尾波；大 N 不增加小 task 开销 | planner 候选与 `(waves,remainder,grid)` 成本 | 待测 | 待测 | 待测 | 模型不符或收益不达标则回退 |
| N32 C3072 | iter0008 / 待实测 | 当前 3 波，静态可降 2 波 | 1024/3→2048/2 | 待测 | 待测 | 待测 | 需单独确认不是搬运粒度退化 |
