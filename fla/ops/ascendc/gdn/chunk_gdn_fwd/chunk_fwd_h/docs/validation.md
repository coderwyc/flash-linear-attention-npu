# ChunkFwdH Arch22 FP32 state UB 常驻开发期验证

日期：2026-10-22
当前迭代：iter0010 / C1（设计已评审，待实现）

## 1. 固定环境与目标

- 910B4 卡 4、Arch22、CANN 9.2.0、固定种子 20260817。
- 基线 wheel：`26.9.1+opt.kda.glm53.devef248b7`；性能锚点：`baseline_card4/summary.csv`。
- 唯一变量：Arch22、`STATE_FP32=true` 的 rolling state 从逐 chunk GM 往返改为 UB 跨 chunk 常驻。
- 不改变公开接口、tiling key、head 映射、两个数据槽、事件编号、FP32 计算顺序、BF16 state、Arch35 或 fused FwdH。
- 接受标准：chunk_kda_fwd 全矩阵 geomean ≥2%，无稳定 case 劣化 >1%；任一 case 劣化 >5% 立即回退。

## 2. 参考与差异

- 开发参考：`CHUNK_DEPENDENT V1`，来源 commit `a14961e9dfe8c8264768d67fb447101873da4ecf`；采用 chunk 顺序、状态依赖和 ready/free 闭环方法。
- Arch35 已有 UB 常驻参考，但不移植其单数据槽、lookahead 或 mode 0x4 同步。Arch22 保留两个 32 KiB 数据槽与 mode2 协议。
- 卡 4 证据：T4096/T16384 的 ChunkFwdH MTE2 为 43.3%/43.8%，MTE3 为 36.3%/36.7%；中间 state 流量估算可消减约 508/2044 MiB。该估算不是收益承诺。

## 3. UB、生命周期与数值约束

| 地址区间 | 用途 | 生命周期 |
| --- | --- | --- |
| UB `[0,32)` KiB | local slot 0 数据 | 原样保留 |
| UB `[32,64)` KiB | local slot 1 数据 | 原样保留 |
| UB `[64,128)` KiB | local slot 0 的 64 KiB FP32 state | 首块初始化，跨 chunk 保留，下一 work unit 重新初始化 |
| UB `[128,192)` KiB | local slot 1 的 64 KiB FP32 state | 同上 |

- UB 总申请保持 192 KiB；BF16 state 地址保持 `[64,96)`、`[96,128)`。
- FP32 且无初态时，临时 BF16 H0 使用对应 state bank 的低 32 KiB；现有 MTE3 free credit 消耗完后才允许 Stage3 覆盖。FP32 有初态时不生成零 H0。
- `PrefetchStage3Head` 只在首块有初态时读取完整 state；`LoadStage3Tile` 不再读取 state。
- `ComputeStage3Tile` 仍按 8 行执行 zero-init、decay、加 D、Cast 和输出，运算顺序与 dtype 不变。中间块不写 rolling-state workspace；末块按原粒度写 final_state。
- 首 tile 的 MTE2→V 等待覆盖 D 和 initial state；末次 MTE3→MTE2 free 保证 H/final_state 读取完成后才复用数据槽或进入下一 work unit。
- `kDecayWorkspaceOffset` 由 host 保留以维持统一布局，Arch22 FP32 路径不再访问该区域。

## 4. 模型 case 与统一性能口径

全部使用 `gate/glm_perf/run_all.sh`，预热 10、采样 20 launch，取 median；同会话 baseline 一轮、候选两轮，另与卡 4 锚点比较。V2 固定为 Prepare+ChunkFwdH+Finalize 的 median 求和， fused 只统计 fused kernel。

| case | 路径 | 目标 kernel | 基线聚合 µs | 本轮目标 |
| --- | --- | --- | ---: | --- |
| T512 | fused | chunk_kda_fwd | 957.589 | 不作为收益来源，稳定退化不超过1% |
| T1024 | fused | chunk_kda_fwd | 1856.877 | 同上 |
| T2048 | fused | chunk_kda_fwd | 3669.883 | 同上 |
| T4096 | V2 | 三 kernel 求和 | 5989.230 | 全矩阵达标且无不可接受退化 |
| T8192 | V2 | 三 kernel 求和 | 10871.058 | 同上 |
| T16384 | V2 | 三 kernel 求和 | 20639.482 | 同上 |
| T32768 | V2 | 三 kernel 求和 | 41234.335 | 同上 |

性能追踪：

| 模型 case | 轮次 / 状态 | 触发证据或预计关键路径 | 结构决策或候选与唯一主要变量 | 精度结果 | 性能前后值 | 瓶颈变化 | 依据或结论 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| chunk 全矩阵 | iter0010 / 待实测 | ChunkFwdH GM/L2/MTE | Arch22 FP32 state UB 常驻；其余不变 | 待测 | 待测 | 待测 | 精度或收益不达标则回退 |

## 5. 验证计划与追溯

1. 构建明确 iter.10 wheel，核对实际加载版本。
2. GLM 13/13；ATK chunk_kda_fwd 只允许既有 6 个备案例外，不得新增失败。
3. 直接 `chunk_fwd_h` 的 GDN scalar-g：B1/HK16/HV64、T65/T130，两个 local state slot、零 H0、多 chunk 和尾块；基线已 2/2 通过。
4. ATK 覆盖 initial/final state、单/多 chunk、varlen、StateT/layout；ATK determinism=100，GLM fused/V2 各 100 轮，56/56 指纹。
5. 精度完成后测完整 56-case 性能矩阵；另采 ChunkFwdH 的 Pipe/Memory，核对中间 state MTE2/MTE3 是否下降。mssanitizer 沿用用户既有豁免，不记通过。

| 设计项 | 代码位置与实际实现 | 开发期证据 |
| --- | --- | --- |
| UB bank 与首块 H0 别名 | `arch22/chunk_fwd_h_vec.h` 的常量与 `InitBuffers` | 容量复核、T65/T130、ATK 边界 |
| 首块 state 加载与跨 chunk 常驻 | `PrefetchStage3Head`、`LoadStage3Tile` | initial 两档、单/多 chunk、varlen |
| 逐行 FP32 顺序与末块写回 | `ComputeStage3Tile`、`ConsumeStage3Head` | GLM/ATK/GDN、确定性和指纹 |
| ready/free 与 work unit 收口 | 原 `IoReadyEvent/IoFreeEvent/IoDoneEvent`，不新增事件 | 多 head、多 chunk、尾块和跨 work unit 回归 |
