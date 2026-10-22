# RecurrentKda 开发期验证与性能追踪

日期：2026-10-22
代码基线：`ef248b77`
当前迭代：iter0006 / R1（待实现）

本记录对应 `docs/api.md`、`docs/design.md`、`tests/atk/recurrent_kda/README.md` 和仓内 `docs/agents/03-方案设计.md` V2。当前算子没有额外 TilingKey；R1 只改变 beta 输入队列的 UB 核算，不改变公开接口、数学语义或 Stage 边界。

## 1. 固定环境与性能口径

- 设备：910B4 卡 4，arch22 通用 kernel；采集前确认独占。
- CANN：9.2.0；基线 wheel：`26.9.1+opt.kda.glm53.devef248b7`。
- 输入：`gate/glm_perf/cases.json` 中全部 recurrent decode/MTP case，固定种子 20260817。
- 基线：`/home/wht/kda-opt-archive/baseline_card4/summary.csv`。
- 正式性能：同会话 baseline/candidate，至少两轮、预热 10、通常 20 launch 取 median；小 case 增至 50–100 launch。
- 目标：recurrent 全矩阵 geomean 提升至少 2%，无稳定 case 劣化超过 1%；任一 case 劣化超过 5% 立即回退。
- 诊断：`/home/wht/kda-opt-archive/reviews/all4_bound_candidates_20261022/profiling/`，19 组合、57 launch；诊断 launch 不替代正式性能。

## 2. 当前实现基线

任务按 `(sequence,value_head)` 划分，GLM 每序列 64 个 value head，40 个 AIV 执行；V 方向按 `vStep` 切片，V 在外、token 在内。已有 state 输入双缓冲和输出队列，不得将其作为新候选重复引入。

| case | baseline median µs | 卡 4 bound 证据 |
| --- | ---: | --- |
| decode N1 | 35.111 | 固定段/尾波+Scalar；非 HBM |
| decode N32 | 468.129 | vec 59.8%、scalar 45.8%、main 619 GB/s |
| decode N128 | 1817.356 | vec 61.9%、scalar 47.2%、main 648 GB/s |
| MTP N32 T6 full | 1833.427 | vec 85.7%，Vector 主导 |

当前 UB 公式位于 `op_host/recurrent_kda_tiling_processor.h:655-774`，kernel 队列位于 `op_kernel/recurrent_kda.h:156-175`。`BUFFER_NUM=1`，因此 host 的 beta 预留与 kernel 单槽队列口径一致。

GLM 代入 `MAX_MTP=8,aNv=64,aDv=aDk=128,UB=192KiB` 后：

| beta 队列核算 | vStep | R | stateOut | attnOut | 选择依据 |
| --- | ---: | ---: | ---: | ---: | --- |
| 当前固定按 FP32 | 48 | 3 | 2 | 2 | 相同 R 时优先更深输出队列 |
| 仅按真实 BF16 修正 | 64 | 2 | 1 | 2 | 较少 R 优先 |

复算证据：`reviews/all4_bound_candidates_20261022/profiling/recurrent_ub_profile.csv`。

## 3. R1 唯一变量与设计约束

只修改 beta **输入队列**的 dtype 字节核算：

1. host `CalcFixedUbBytes` 使用 `ctx_.betaDtype` 对应的字节数；FP32=4，BF16/FP16=2。
2. kernel `InitLocalBuffers` 使用 `betaDtype_` 计算 `betaUbSize`；FP32 按 8 元素/32B 对齐，BF16/FP16 按 16 元素/32B 对齐。

保持不变：

- `betaInUb` 的 FP32 计算区、`betaBatchSize`、Cast/Adds 和 sigmoid 数学顺序；
- q/k/v/gate、state、输出、同步协议、TilingKey、公开 API/ABI；
- V 切片内每个元素的计算顺序，仅允许 tiling 合法选择新的 `vStep/R/stateOut/attnOut` 组合。

预期机制：R=3→2 后减少 V 切片、Compute、输出循环和同步次数；state 总字节数不承诺下降。主要风险是 stateOut 由 2 变 1 可能增加 MTE3 等待，必须同时记录收益与队列指标。

## 4. 性能追踪表

| 模型 case | 轮次 / 状态 | 触发证据或预计关键路径 | 结构决策或候选与唯一主要变量 | 精度结果 | 性能前后值 | 瓶颈变化 | 依据或结论 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| recurrent 全矩阵 | iter0006 / 待实测 | Vector+Scalar；R=3 的 V 切片循环 | 仅 beta 输入队列真实 dtype/对齐核算 | 待测 | 待测 | 待测 | R 未变成 64/2 或收益不超波动则放弃 |
| decode/MTP 代表 case | 基线 | 见 `bound_analysis_card4.md` | 当前 FP32 队列核算 | 既有 GLM 13/13 | 见 `baseline_card4/summary.csv` | vec/scalar/MTE 见卡 4 诊断 | 基线已归档 |

## 5. 验证计划

1. 构建：沿用裁剪算子列表和 `FLA_NPU_SOC=ascend910b`；安装文件名明确为 iter.6 的 wheel，核对 `importlib.metadata.version`。
2. 结构核验：记录新 wheel 的实际 vStep/R/stateOut/attnOut；若无法从现有日志取得，则以 host 公式复算、MemoryUB 和搬运次数交叉验证，不添加生产日志。
3. 精度：
   - GLM 自建 13/13，覆盖 BF16 beta、decode N1/N128、MTP full/partial。
   - ATK recurrent accuracy 保持通过；补充 FP32/FP16 beta 和 T6/N32/N64 的针对性检查。
   - 重点检查 R=2 时 stateOut=1 的输出/state 生命周期；不得修改 golden 或容差。
4. 确定性与指纹：相关 GLM case 100 轮逐位一致；56 个输出指纹保持 shape/dtype/布局，记录数值差异。
5. mssanitizer：沿用用户既有迭代豁免，不记通过。
6. 性能：recurrent 全矩阵和同会话基线两轮；同时观察未修改算子，两轮偏差超过 3% 的 case 不参与裁决。
7. 归档：`iterations/iter0006_recurrent_beta_ub/` 保存 change、构建、精度、确定性、性能 raw/summary、分析和 verdict；无收益回退代码并重跑 GLM 精度。
