# R1 变更验证记录（recurrent_kda / A5）

状态：本 MR 交付范围已完成（实现、case A 实测、精度与语义边界验证、原始产物归档）。
1.20x 逐 case 达标与全 case 正式验收属后续优化轮次，不在本 MR 验收范围。

## 1. 变更

仅 `arch35`（Ascend950PR）`recurrent_kda`：用 `NeedStore` 将逐 token 状态 GM 写回合并为
「末 token 必写、无 `ssm_state_indices` 只写末次、有 indices 仅在槽切换处写」；arch22 不变，
算术与归约顺序不变。设计说明见 [design.md](design.md) §14。

## 2. 环境与方法

| 项 | 值 |
| --- | --- |
| 设备 / 软件 | Ascend950PR（arch35），独占；CANN 9.1.0、torch 2.7.1 + torch_npu 2.7.1 |
| 对比 | 旧版 `9f3bcfcf` ↔ R1 新版，同一构建命令与私有 OPP 隔离目录 |
| 采集 | `torch_npu.profiler`（ACL），warmup=5 / active=10；计时区外构造输入，调用前后同步 |
| 口径 | `op_summary` 的 `Task Duration(us)` 均值，10 次采样（std <2%） |
| 用例 | `a5_decode_a`：B=1,T=8,H=8,HV=96,K=V=128,BSND；对照组 `chunk_kda_fwd`：B=1,T=2048,H=HV=32,chunk=64 |

## 3. 结果

| 指标 | 旧版 | 新版 | 加速比 |
| --- | ---: | ---: | ---: |
| `RecurrentKda` kernel duration | 27.71 us | 25.13 us | **1.10x** |
| `RecurrentKda` wall-clock | 57.97 us | 56.42 us | 1.03x |
| 对照 `chunk_kda_fwd` 三核合计 | 447.24 us | 446.70 us | 1.00x |

精度：`recurrent_kda` Pass(1/1)、`chunk_kda_fwd` Pass(48/48)。kernel 均值差 2.58 us，
合并标准误 0.199 us（t≈12.9），大于 2σ 阈值 0.94 us，收益可排除测量噪声；对照组在噪声内。

**达标结论**：1.20x 目标对应 kernel ≤23.092 us / wall ≤48.308 us，当前 1.10x **未达标**，
由后续优化轮次承接。「写回字节降 87.5%」为流量口径，不作为耗时或 B/C/D 可达性结论。

## 4. 语义与边界验证（5/5 PASS）

| Case | 验证维度 | 结果 |
| --- | --- | --- |
| A | out / final_state NPU vs CPU fp64 逐元素比对 | PASS |
| B | `inplace_final_state` True vs False | PASS，max_abs=0 |
| C | `ssm_state_indices` 槽切换 | PASS，out max_abs=0 |
| D | varlen 空段 | PASS |
| E | `output_final_state=False` | PASS，final_state=None |

容差 A：`atol=2.0, rtol=0.1`（bf16 累积误差）；B–E：`1e-2`。原始结果归档于 A5 测试环境
`archive_r1_iteration/`（24 文件 / 434K，含 CSV、复现脚本与对比报告）。

## 5. 交付范围

本 MR 已完成：R1 实现、case A 实测与精度、语义边界验证 5/5、Level1 管线采集与原始产物归档。
后续轮次：`storeStateEveryToken=1` 调用链接线与同二进制对照、旧版 Level1 收益归因、
B/C/D 全 case 基线与 1.20x 逐 case 达标；G2/G3/G6 属全 case 正式验收阶段，不阻塞本 MR。

## 6. 归档说明（2026-11-13）

本提交为本地归档，合并了 R1 实现提交与实测记录提交，不用于向主仓提交 PR。
主仓 PR #1096 已把 arch35 重写为 class-based engine，并在无 `ssm_state_indices` 时
只在末 token 写回，与本改动的主要收益点等价；有 indices 时逐 token 写回是 API 契约，
本改动的「仅槽切换处写」不适用于该实现。上述实测数据来自旧实现，不代表当前 main
性能，也不建议合入主仓。

## 7. R2 状态（本轮：仅代码实现，无设备实测）

本轮在 `kernel_perf_improve` 分支实现 R2「V 维任务并行」（详见 [design.md](design.md) §15）：
任务域 `B × H_v → B × H_v × vChunkNum`，A5 的 case B/C/D 核占用按设计从
8 / 6 / 2 提升到 32 / 24 / 8。以上均为**结构计算值，不是实测性能结论**。

- 未执行任何 A5 设备测试；`out` / `final_state` 的逐位一致、case A–D 的
  `Task Duration(us)` 与 1.20x 达标判定全部待设备侧完成。
- 单变量 A/B 通过环境变量在同一二进制切换：
  `RKDA_VCHUNK_PARALLEL=0`（R1 基线）↔ `=1`（R2）；
  另有 `RKDA_VCHUNK_STEP`、`RKDA_STORE_STATE_EVERY_TOKEN` 两个分档开关。
- `atk_recurrent_kda_mss.json` 已补 A5 `vChunkNum>1` 最小用例（id 1），
  待 `-scope=mssanitizer` 跑通；`docs/design.md` §15.7 列出完整验证门禁。
- 本文 §3 的 1.10x 结论只属于 R1，**不得与 R2 收益合并汇报**。

## 8. R3 状态（本轮：仅代码实现，无设备实测）

R2 的 A5 实测为回归：case A `54.68 → 65.29 us`（0.84x / +19.4%），精度与 R1 完全一致，
对照组 `chunk_kda_fwd` ±0.3%。据此本轮（R3，见 [design.md](design.md) §16）改两处：

- **R3-A 占用感知 V 切分**：`B * H_v >= AIV`（case A：96 ≥ 56）时不再切分 V，
  自动规则下 case A 的 `vChunkNum=1`、`vStep` 沿用 UB 选定值（与 R1 一致）；
  case B/C/D 继续切分（`vChunkNum = 4/8/8`，任务数 32/48/16）。
- **R3-B 融合状态步进**（K==128）：单遍寄存器常驻更新，state 每 token 只读写一次，
  dot 用寄存器 `Duplicate` 广播、rank-1 更新与点积累加用 `MulAddDst`，2 行/迭代。
  热循环每行指令数约 28 → 17（指令数口径，非实测）。

**口径注意**：R3-B 的 `MulAddDst` 为单次舍入乘加，与 R1/R2 存在 FP32 ULP 级差异；
需要逐位对齐时用 `RKDA_FUSE_STATE_PASSES=0` 回到两段式。bf16 输出仍在既有 abs/rel/cos
容差内，但**不得再声称「与 R1 逐位一致」**，除非该项关闭。

- 未执行任何 A5 设备测试：case A–D 的 `Task Duration(us)`、精度、`-scope=mssanitizer`
  与 1.20x 判定全部待设备侧完成。
- 单变量开关：`RKDA_FUSE_STATE_PASSES`（1/0）与 `RKDA_VCHUNK_PARALLEL`
  （0 关 / 1 自动 / 2 旧 R2 固定宽度），两组对照分别记录，不与 R1/R2 收益混算。
- mss 用例 id 1（case D shape）自动规则下为 `vStep=16 / vChunkNum=8`，仍覆盖 `vChunkNum>1` 分支。
- 本文 §3 的 R1 1.10x 与 §7 的 R2 结论保持不变；R3 收益待测，尚无任何性能结论。
