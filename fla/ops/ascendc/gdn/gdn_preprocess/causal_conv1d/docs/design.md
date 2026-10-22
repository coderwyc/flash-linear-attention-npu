# CausalConv1d 设计与 iter0008 候选

方案设计规则版本：V2

## 1. 目标与范围

本文件记录当前 FN/UPDATE 实现及 iter0008 的 UPDATE planner 优化。只改变 UPDATE 的通道 task 选择，不改 FN、公开接口、数学顺序、状态布局或数值容差。

当前 GLM 目标为 W=4、无 bias、activation=silu、BF16；同时保留 FP16、bias、varlen 和其他 W 的回归要求。

## 2. 当前实现与 Stage

### 2.1 调用链

Python Stable wrapper → `aclnnCausalConv1dGetWorkspaceSize` → host validation/planner → `causal_conv1d` L0 → `CausalConv1dUpdate::ProcessDefault`。

### 2.2 UPDATE Stage

| Stage | 功能 | 主要数据/约束 |
| --- | --- | --- |
| S0 metadata/tiling | 判断 decode2D/varlen，计算 baseDim/baseDimCnt/grid/blockDim | batch、D、coreNum；当前 candidates={4096,2048,1024,512,384,192} |
| S1 weight/bias | 每个 `(seq,channel tile)` task 读取 W 行 weight 并转 FP32 | 跨 sequence 的相同 channel tile 会重复读取；不是每 token 重载 |
| S2 InitRing | 读取 W-1 行旧 state 与首个 x | 5 个 BF16 ring slot，支持 accepted offset |
| S3 RunSeq | 逐 token 做 W-tap 累加和 activation | 保持原 FP32 顺序；weightF 在 task 内复用 |
| S4 WriteBack | decode 三行 state 或 speculative 全量 state | old-state 与 x 可能有第二遍读取；同步必须闭环 |

UB 按编译期 MAX_BLOCK_DIM=4096 分配：5 个 BF16 ring slot、2 个 BF16 output slot、8 个 FP32 calc slot，约 184 KiB。UPDATE workspace=0，本轮不调整这些区域。

## 3. 当前 task 映射

kernel 使用 grid-stride：

```text
gridSize = batch * baseDimCnt
task = blockIdx; task += blockNum
seq = task / baseDimCnt
channelStart = (task % baseDimCnt) * baseDim
```

GLM C=24576 时，N=1/N8 当前为 baseDim=512 或 4096、baseDimCnt=48、grid=48、blockDim=40，形成 40+8 的第二段；大 N 为 cnt=6。C3072 当前为 cnt=3。

## 4. iter0008：按波次和尾波选择 UPDATE tiling

### 4.1 问题

`ChooseCanonicalUpdateBaseDimChoice` 先找 exact divisor，再按 `grid-coreNum` 最接近 40 选择，未直接比较波次数和尾波。小 N 的 48 task/40 核产生固定第二段；大 N 的小 tile 又会增加 task 开销，不能一刀切减小 baseDim。

### 4.2 唯一变量

仅修改 planner 的候选与成本比较：

- 候选增加 624、2464（均为 16 的倍数，支持现有 channel tail）。
- exact/tail 一起比较，不再让 exact 自动遮蔽更优 tail。
- 成本顺序为 `(waves, remainder, grid)`：先减少 `ceil(grid/coreNum)`，再减少 `grid%coreNum`，最后减少 grid。

模型结果（coreNum=40）：

| case | 当前 | 新成本选择 | 机制 |
| --- | --- | --- | --- |
| N1 C24576 | 512/48，2 波 | **624/40，1 波** | 消除 40+8 的第二段 |
| N8 C24576 | 4096/6，2 波余 8 | **2464/10，2 波余 0** | 两波均衡，且 channel-invariant |
| N32/64/128 C24576 | 4096/6 | **保持 4096/6** | 不增加小 task 开销 |
| N32 C3072 | 1024/3，3 波 | **2048/2，2 波** | 减少一波并保留较大搬运粒度 |

这里只改变 host 选择，kernel 的 grid-stride 和 tail 处理不变。N8 的 cnt=10 还为后续 per-core weight 驻留提供 channel-invariant 条件，但 weight 驻留不属于本轮改动。

### 4.3 风险与边界

- 新增 task 数变化会改变 MTE 调用、同步和 weight 重读次数，不能仅凭波次模型宣称收益。
- 非整除 channel tail 必须复用现有 curBaseDim/tail 逻辑；不得假设 C 整除 baseDim。
- varlen 不等长序列仍需检查每核实际负载，不能只按均匀 T 推断。
- 若新成本在大 N 或 C3072 产生退化，按 case 回退，不修改 golden/容差。

### 4.4 采用结论

- GLM 13/13、ATK causal_conv1d、UPDATE 定向 14/14、两个 100 轮确定性、56/56 指纹逐位一致。
- UPDATE 全矩阵：同会话 +7.085%，卡 4 锚点 +6.130%；decode +4.542%，MTP +8.055%。
- 4 个不稳定小 case 及 C3072 经 50-launch 双轮复核，未形成稳定退化证据。
- 采用 `(waves,remainder,grid)` 成本选择与新增 624/2464，不引入 weight 驻留或其他优化变量。

## 5. 验证与接受标准

- 先跑 GLM 与 UPDATE 定向精度，再跑确定性和指纹，最后测性能。
- 性能以卡 4 同会话 baseline/candidate 的 UPDATE 全矩阵为准，目标 geomean ≥2%，无稳定 case 劣化 >1%；任一 case 劣化 >5% 立即回退。
- 记录实际 baseDim/cnt/grid/blockDim、每核 task 与时长、MTE 指令和尾波变化。

## 6. FN rolling 实现与 iter0009 候选

### 6.1 当前 W=4 rolling

FN 以 8 个 channel tile × 5 个 token tile 使用全部 40 核。每 token 先消费旧 s0 形成输出，再推进三份 partial state：s0=s1+x*w2、s1=s2+x*w1、s2=x*w0。arch22 当前推进使用 3 次 Mul + 2 次 Add，连同输出和 Cast 约 10 次高层 Vector 调用；T1024/T16384 的 AIV vec 为 92.0%/96.7%。

### 6.2 iter0009 唯一变量

仅修改 `AdvanceFnLocalPartials` 的 W=4 arch22 路径：

- 用两次 MulAddDst + 一次 Mul 完成上述三式，再交换三个 tensor 的角色，减少为约 8 次 Vector 调用/token。
- 其他 W、bias、activation、tiling、varlen、MTE 和公开接口不变。
- MulAddDst 与原 Mul+Add 可能产生不同舍入，必须先满足 mixed tolerance，不能用修改容差的方式接受。

### 6.3 风险与验证

- 重点覆盖 len 1/2/3、奇偶 token、多序列 varlen 和 init 两档。
- 性能目标为 FN 全矩阵 geomean ≥2%，无稳定 case 劣化 >1%；任一 case 劣化 >5% 立即回退。
- 若收益不足或舍入不满足，回退并保留分析。
