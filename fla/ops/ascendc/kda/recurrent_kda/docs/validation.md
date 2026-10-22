# RecurrentKda 开发期验证与性能追踪

日期：2026-10-22
代码基线：`ef248b77`
当前迭代：iter0007 / R2（beta sigmoid 跨 V 复用，待实现）

本记录对应 `docs/api.md`、`docs/design.md`、`tests/atk/recurrent_kda/README.md` 和仓内 `docs/agents/03-方案设计.md` V2。当前算子没有额外 TilingKey；iter0006 的 vStep/R 改动已回退，iter0007 只复用 beta sigmoid 计算结果，不改变公开接口、数学语义、tiling 或预取协议。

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

## 3. R2 唯一性能变量与设计约束

只做 beta sigmoid 跨 V 复用：

1. 每个 head 先为 T 个 token 各执行一次原 `LoadBeta`（含原 `SigmoidScalar` 和 allow_neg_eigval），缓存最多 8 个 FP32 结果。
2. R 个 V 切片从缓存读取对应 beta，不再为每个 V 重复计算。调用数由 R×T 降为 T，保持逐位结果和预取/tiling 不变。

保持不变：

- `SigmoidScalar`、betaBatchSize、Cast/Adds 和 sigmoid 数学顺序；
- vStep、stateOut、stateIn/Out 队列、跨 head 预取、公开 API/ABI；
- q/k/v/gate、state 数学和输出。

预期机制：减少标量 Exp、PipeBarrier 和 V_S；不减少 state GM 流量。主要风险是最多 8 个 FP32 的本地缓存可能 spill，必须以实测决定。

## 4. 性能追踪表

| 模型 case | 轮次 / 状态 | 触发证据或预计关键路径 | 结构决策或候选与唯一主要变量 | 精度结果 | 性能前后值 | 瓶颈变化 | 依据或结论 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| recurrent 全矩阵 | iter0007 / 待实测 | decode Vector+Scalar、MTP Vector 主导；V 内重复 sigmoid | 每 head 预计算并缓存 T 个 beta，V 切片复用 | 待测 | 待测 | 待测 | 不改变 tiling/预取；收益不超波动则放弃 |
| decode/MTP 代表 case | 基线 | 见 `bound_analysis_card4.md` | 当前 FP32 队列核算 | 既有 GLM 13/13 | 见 `baseline_card4/summary.csv` | vec/scalar/MTE 见卡 4 诊断 | 基线已归档 |

## 5. 验证计划

1. 构建：沿用裁剪算子列表和 `FLA_NPU_SOC=ascend910b`；安装文件名明确为 iter.6 的 wheel，核对 `importlib.metadata.version`。
2. 结构核验：记录新 wheel 的实际 vStep/R/stateOut/attnOut；若无法从现有日志取得，则以 host 公式复算、MemoryUB 和搬运次数交叉验证，不添加生产日志。
3. 精度：
   - GLM 自建 13/13，覆盖 BF16 beta、decode N1/N128、MTP full/partial。
   - ATK recurrent accuracy 保持通过；补充 FP32/FP16 beta 和 T6/N32/N64 的针对性检查。
   - 重点检查 R=2 时 stateOut=1 的输出/state 生命周期；不得修改 golden 或容差。
4. 确定性与指纹：相关 GLM case 100 轮逐位一致；比较在 NPU 上完成，NaN 掩码、max_abs_diff 和 diff_count 语义与原比较器一致（自测 5/5），避免大 state 的 D2H 拷贝；56 个输出指纹保持 shape/dtype/布局，记录数值差异。
5. mssanitizer：沿用用户既有迭代豁免，不记通过。
6. 性能：recurrent 全矩阵和同会话基线两轮；同时观察未修改算子，两轮偏差超过 3% 的 case 不参与裁决。
7. 归档：`iterations/iter0006_recurrent_beta_ub/` 保存 change、构建、精度、确定性、性能 raw/summary、分析和 verdict；无收益回退代码并重跑 GLM 精度。

## 6. 初版实现失败与修正

初版错误地用同一个 `betaUbSize` 描述真实 dtype 输入队列和 FP32 `betaInUb`，导致 BF16 下 FP32 计算区也被减半。T6 写出 384 个 FP32，超过缩减后的 256 个并覆盖 `gateInUb`，实测 state matched_ratio 约 2/3。D1（host 保持原 R=3）中 N1 恢复、T6 仍失败，与该代码路径一致。

当前修正版将 `betaQueueSize`（真实 dtype）与 `betaUbSize`（固定 FP32）分离，符合第 3 节“FP32 计算区不变”的约束。初版 GLM/beta/determinism 失败日志和 D1 记录保留在归档仓 `iterations/iter0006_recurrent_beta_ub/diagnostics.md`，不作为性能结果。

## 7. iter0006 结论与 iter0007 方向

iter0006 的 D4（vStep=64/R=2 + 禁用跨 head 预取）在全矩阵仅 +0.813%，decode 稳定退化超过 5%，已判劣化回退；回退后 GLM 13/13 全绿。D3/D5 的诊断和初轮异常数据均保留在归档仓，不作为最终性能结论。

iter0007 改为只复用 beta sigmoid：每 head 预计算 T 个值，R 个 V 切片共享，不再改变 vStep、stateOut 或预取。目标是在不引入 decode 流水回退的前提下减少标量重复工作。
