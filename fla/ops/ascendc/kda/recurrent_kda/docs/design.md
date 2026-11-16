# RecurrentKda 设计方案

## 1. 背景

KDA recurrent 用于小步长 decode/MTP 场景，按 token 顺序更新 KDA 状态并生成输出。上游常用 API 支持
raw gate、`A_log/dt_bias/lower_bound/safe_gate`、`beta sigmoid` 和两种 state 布局。该实现的目标
是在一个 KDA 独立算子中完成这些语义，避免把 gate 预处理拆成 `KdaGateCumsum + recurrent` 两段公共实现，也不复用
GDN recurrent 的函数接口。

## 2. 目标与非目标

### 2.1 目标

- 提供 Ascend C 实现类型的 `recurrent_kda`，覆盖 `fla_npu.ops.ascendc`、aclnn 和 `<<<>>>` 入口；legacy 通路不属于支持范围。
- 对齐常用上游 API：`raw gate`、`A_log`、`dt_bias`、`lower_bound`、`safe_gate`、`beta sigmoid`、`allow_neg_eigval`。
- 支持 `BSND` 和 `TND`，支持 device `cu_seqlens` 变长序列、容量化 state pool 和 speculative slot 索引。
- 保持 KDA recurrent 与 GDN recurrent 接口解耦。

### 2.2 非目标

- 不提供内部 state 矩阵任意转置或步长采样的低性能 gather/scatter 路径。
- 不支持把 `KdaGateCumsum` 的输出流水作为公开前置步骤。
- A2/A3 通过第 17 节的时间窗口支持长序列；保持逐 token recurrent 公式和 AIV-only 路径。A5 仍限制每段长度 <=8。

## 3. 能力边界

实现类型：`ascendc`

支持范围以当前公共接口和实现约束为准，Shape 符号引用 [KDA 模型符号表](../../README.md#model-shape-symbols)。

| 维度 | 支持范围 |
| --- | --- |
| SOC | `ascend910b`、`ascend910_93`、`ascend950` |
| Layout | `BSND`、`TND` |
| Q/K/V dtype | BF16 |
| K/V | `K=128,V=128` 或 `K=128,V=256` |
| Heads | `1<=H_k,H_v<=256`，且 `H_v % H_k == 0` |
| Gate/Beta dtype | FP32/BF16/FP16，kernel 在 UB 中转为 FP32 计算 |
| State dtype | FP32/BF16 |
| Gate 模式 | 预计算 step log gate；kernel 内 raw gate |
| State layout | V-first `[state_capacity,H_v,V,K]`；K-first `[state_capacity,H_v,K,V]` |

## 4. 数学与接口语义

若 use_qk_l2norm_in_kernel=True，A2/A3 对每个 token/head 的 q/k 在最后一维
按 FP32 计算 x / sqrt(sum(x*x) + 1e-6)，随后仅 q 乘以 scale。
A5 保持现有无 epsilon 的实现。
关闭该属性时不执行归一化。

`use_gate_in_kernel=false` 时，`g` 已经是 step log gate。`use_gate_in_kernel=true` 时，kernel 内转换 raw gate：

```text
gate = -exp(A_log) * softplus(g + dt_bias)                 # safe_gate=False
gate = lower_bound * sigmoid(exp(A_log) * (g + dt_bias))   # safe_gate=True
```

`use_beta_sigmoid_in_kernel=true` 时：

```text
beta = sigmoid(beta)
if allow_neg_eigval:
    beta = 2 * beta
```

每个 token 的 recurrent 更新为：

```text
S = exp(gate_t) * S
delta = beta_t * (v_t - S @ k_t)
S = S + outer(delta, k_t)
o_t = S @ q_t
```

`H_v % H_k == 0`，每个 value head 通过 `floor(h_v / (H_v / H_k))` 映射到一个 query/key head。

## 5. 整体架构

- `op_host/op_api/aclnn_recurrent_kda.cpp`：校验 dtype、layout、shape、可选输入组合；不读取 device metadata 的值；
  对规则非连续 Q/K/V 保留 stride/storage offset，已验证布局回退连续化，token/head 置换或
  正 stride 重叠 descriptor 明确拒绝；非连续 state 以
  `CreateView` 保留真实存储信息；创建 L0 executor。
- `op_host/recurrent_kda_tiling.cpp`：读取 Q/K/V 与输入/输出 state stride、shape、属性和可选输入存在性，
  填充 `RecurrentKdaTilingData`，计算 block dim 与 UB 切分。
- `op_kernel/recurrent_kda.cpp`：单个 AIV kernel 完成 q/k normalize、raw gate 转换、state decay、delta 更新、输出和最终状态写回。
- `torch_custom/fla_npu/csrc/src/stable_recurrent_kda.cpp` + `fla_npu/ops/ascendc/_stable.py`：提供解耦的 Python 入口（Stable-ABI 适配层），不注册 legacy `torch.ops.npu`；纯 ctypes 执行后端及回退已删除。
- legacy `torch.ops.npu.npu_recurrent_kda` 不属于当前支持范围，不作为公共接口维护。

## 6. Tiling 设计

### 6.1 任务划分

Tiling 按逻辑序列和 value head 拆分任务。提供 `cu_seqlens` 时，`seq_num=len(cu_seqlens)-1`，使用与
fla-org 一致的累计边界语义，第 `i` 条序列范围为 `[cu_seqlens[i], cu_seqlens[i+1])`；未提供时，
BSND 按 batch 行划分序列，TND 视为一条序列。接口面向 decode / MTP 短序列：每个相邻 offset
的差值表示 varlen 每段长度；A2/A3 不再限制为 8，A5 每段与 dense 单序列仍须 <=8。提供 cu_seqlens 时，末项表示有效 token 数，可小于图捕获的
token capacity。
R1 保持 `B × H_v` 的任务域；R2（§15，仅 A5）在此基础上把 V 维作为第三个任务维，
任务域变为 `B × H_v × vChunkNum`，非 A5 与 R2 关闭时仍为 `B × H_v`。

### 6.2 Tiling Data

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `vectorCoreNum` | `uint32_t` | 使用的 AIV core 数 |
| `ubCalSize` | `uint32_t` | 平台 UB 预算上限 |
| `ubRestBytes` | `uint32_t` | A2/A3 命名 scratch 实际字节数；A5 保持原剩余预算语义 |
| `t` / `seqLen` | `uint32_t` | token 总数与输入物理序列轴长度 |
| `nk` / `dk` | `uint32_t` | query/key head 数与 K 维 |
| `nv` / `dv` | `uint32_t` | value head 数与 V 维 |
| `sBlockNum` / `b` | `uint32_t` | state pool 容量与逻辑序列数 |
| `ssmStateStride` | `uint32_t` | 二维 speculative state 索引的行 stride；packed 一维索引时为 0 |
| `query/key/value TokenStride` | `uint64_t` | Q/K/V 相邻逻辑 token 的元素 stride |
| `query/key/value HeadStride` | `uint64_t` | Q/K/V 相邻 head 的元素 stride |
| `vStep` | `uint32_t` | 单次处理的 V 方向步长（R2 开启时也是单个 v-chunk 的宽度） |
| `vChunkNum` | `uint32_t` | V 维任务划分数 = `ceil(dv / vStep)`；1 表示 R2 关闭（旧二维任务域） |
| `stateOutBufferNum` / `attnOutBufferNum` | `uint32_t` | UB ring buffer 数 |
| `scale` / `lowerBound` | `float` | query scale 与 safe gate 下界 |
| `layout` | `uint32_t` | BSND/TND 编码 |
| `has*` | `uint32_t` | 可选输入存在性 |
| `use*` / `safeGate` / `stateVFirst` | `uint32_t` | 属性分支 |

### 6.3 模板化方案与 tiling key

当前 kernel 通过 `REGISTER_TILING_DEFAULT(RecurrentKdaTilingData)` 使用默认 tiling data，不引入额外 tiling key。
dtype 固定为 BF16 QKV，state dtype 由编译宏 `DTYPE_INITIAL_STATE` 实例化；layout、gate/beta 分支和可选输入存在性由
tiling data 驱动，避免把 runtime shape 组合扩张到 tiling key。

## 7. Kernel 设计

### 7.1 计算流程

1. 解析当前任务对应的逻辑序列、value head、query/key head 和状态槽。
2. 加载初始状态到 UB 工作区；Python 仅在非原位模式下允许 `initial_state=None`，并预先创建全零状态。
3. 按 Q/K/V 各自 token/head stride 计算 GM 首地址并二维搬运到紧凑 UB；随后按属性执行 q/k
   normalize、raw gate 转换和 beta sigmoid。
4. 对状态做 gate decay，计算 `S @ k`、delta 和 outer 更新。
5. 计算 `S @ q` 写回 `out`，并把状态原位写回命中的 state pool 槽。

### 7.2 内存规划

| 内存层级 | Buffer | 生命周期 | 用途 |
| --- | --- | --- | --- |
| GM | 输入/输出 tensor | kernel 全程 | q/k/v/g/beta/state/out 与 device metadata |
| GM | workspace | kernel 调用期间 | 无算法专用 GM 中转；按标准运行时预留 16 MiB system workspace |
| UB | state 工作区 | 单任务内复用 | 保存 `[V,K]` 局部状态片段 |
| UB | q/k/v/g/beta 临时区 | 单 head 内复用 | normalize、gate、beta 与输出计算 |

### 7.3 流水与同步

算子为 AIV-only recurrent 小步长 kernel，单任务内部按 token 串行维护状态依赖。调用侧保证不同活跃序列不共享写槽，
任务分配保证每个 `(seq/value head)` 的输出区域独立。`--cce-auto-sync=off` 保持不变，UB 复用由本 kernel 内顺序和
必要的 vector pipe barrier 维护，不依赖 GDN recurrent 的同步协议。

### 7.4 边界处理

- 提供 `cu_seqlens` 时，首项必须为 0，offset 必须单调不减，末项为有效 token 数且不得超过输入 token
  capacity。host 只检查 rank/dtype，device kernel 校验值。
- 相邻 offset 相等时表示空序列；该序列不产生 token 输出，也不读取 `ssm_state_indices/num_accepted_tokens` 或 state。
- 末项小于 capacity 时，仅 `[0,cu_seqlens[-1])` 的有效输出和 state side effect 有定义；padding tail 输出不作保证。
- 一维 `ssm_state_indices` 按 packed token 偏移读取；二维索引按 `[seq_idx,step]` 读取，第二维必须覆盖对应序列长度。
- `num_accepted_tokens` 只在提供 `ssm_state_indices` 时有效，用于定位 MTP decode 的初始状态槽。

## 8. 平台设计

| 平台 | SOC | 实现策略 | 分支差异 |
| --- | --- | --- | --- |
| A2 | `ascend910b` | 公共 AIV kernel | 无 |
| A3 | `ascend910_93` | 公共 AIV kernel | 无 |
| A5 | `ascend950` | arch35 特化 AIV kernel | RegBase/DataCopy 路径，并对 `K=128` 使用融合归约实现 |

## 9. 精度设计

Q/K/V 公开输入为 BF16，gate/beta 保持 FP32/BF16/FP16 输入 dtype，并在 kernel 的 UB 中转为 FP32 计算。state 可为 FP32 或 BF16；推荐 FP32 状态以降低小步长多 token 更新中的累计误差。

## 10. 性能设计

目标场景是 decode/MTP recurrent 小步长，主要瓶颈是状态矩阵读写和每 token 的 `S @ k`、`outer(delta,k)`、`S @ q`。
当前实现已使用输入/输出双缓冲，并在 arch35 的 `K=128` 路径采用融合归约和 repeat DataCopy；后续优化仍应以
状态搬运、向量流水和同步开销为重点。

## 11. 测试设计

测试工程作为本地开发资产保留，不纳入版本控制，远程仓库文档不依赖其目录结构。本地验收矩阵覆盖：

- BSND raw gate + unsafe gate + beta sigmoid。
- BSND safe gate + `allow_neg_eigval`。
- TND 预计算 log gate + 空 initial_state。
- Kimi/KDA 关键泛化 shape：GVA head 映射、`K=128,V=128` dense raw gate、`K=128,V=256` TND safe gate。
- Kimi K3 TP16：本地 head 数 6、`K=V=128`、BF16 Q/K/V、raw+safe gate、TND packed decode/MTP 1-8；
  覆盖 `[0,1,4,4,5]` 非等长序列、二维 slot 索引、容量化 state pool、非连续槽更新和未命中槽保持不变。
- 空序列覆盖 `[0,1,1,4,4,8]`，确认重复 offset 对应的空序列不读取索引或 state。
- Kimi H96/D128 smoke：`H=H_v=96,K=V=128,safe_gate=True`，运行时生成非等距 `cu_seqlens`，
  覆盖 cu_seqlens 长度和值泛化。
- Kimi 完整长上下文 stress target：`T_total=12288,H=H_v=96,K=V=128,safe_gate=True` 作为本地 stress case，
  因当前单 kernel 计算量较大，不纳入默认通过矩阵。
- 非连续 state 覆盖 V-first/K-first、FP32/BF16、原位/非原位、slot pool guard 与未命中槽。
- 负向参数组合：长序列、`safe_gate` 与 raw gate 组合、内部矩阵非稠密 stride 与外层重叠 stride。

## 12. 验证修复记录

A2/A5 精度验证过程中修复以下问题：

- `scale/lower_bound` 的 aclnn 公开参数为 `double`，AICore attr 为 `float`；L0 加入显式 cast，避免 tiling 读取到错误标量。
- A5 tiling 对 `GetOriginShape()` 返回对象生命周期更敏感；tiling context 改为持有 shape 副本，避免 optional/required shape 指针悬挂。
- q/k L2 normalize 后从 UB 标量读取 norm 前补充 V->S 同步，避免 scalar 读到旧值导致 raw/safe gate case 精度偏差。

## 13. 已知限制与演进计划

- 当前仅支持 BF16 QKV。
- Q/K/V 直接非连续访问仅支持 feature 致密、head/token 不重叠的正 stride；BSND `B>1` 还要求
  batch 维可按 `T * tokenStride` 扁平化。已验证的 feature-gap、zero-stride、batch-gap view
  自动回退连续化；token/head 置换或正 stride 重叠 descriptor 明确拒绝。
- 当前 `K/V` 仅支持 `K=128,V=128` 或 `K=128,V=256`。
- A2/A3 内部时间窗口容量为 8，支持多窗口序列；A5 每段仍限制为 <=8。
- state 最后两维必须为行主序稠密矩阵；slot/head 维可有间隔但不得重叠。
- 显式 slot 模式要求所有活跃序列的写槽互不冲突，且 slot 值位于 state pool 容量范围内。
- 后续若扩展长序列或更多 dtype，需要同步更新 op_host 校验、tiling、kernel、本地测试 case 和 API 文档。

## 14. R1 状态合并回写（本次变更要点）

本次只改 `arch35`（A5 / ascend950）的 `recurrent_kda` 状态回写频率，arch22 行为不变。

- **问题**：decode 常态 `shouldStoreState_` 恒真，每个 token 都对整块 state 做
  `AllocTensor + Cast + EnQue` 与 GM 写回；而 state 在 UB 内原地递推、不回读 GM，
  外部只能观察到每个 state 槽的最后一次写入。
- **改法**：新增 `NeedStore(t)` 门控 —— 末 token 必写；无 `ssm_state_indices` 时只写末次；
  有 indices 时仅在 state 槽切换处写。`Compute` 增加 `storeState` 参数，`ProcessHead`
  只在新写回时 flush pending。
- **内部预留**：tiling 级字段 `storeStateEveryToken`（默认 0；=1 保持逐 token 写回旧行为）
  已加入 `op_kernel/recurrent_kda_struct.h` 与 `op_host/recurrent_kda_tiling_processor.h`；
  公开 attr 与调用链接线尚待补齐，当前不能从外部设置。
- **影响面**：不改算术与归约顺序；`out` / `final_state` 已通过 5/5 语义边界验证
  （见 [validation.md](validation.md) §4）。T=8 时写回字节数按结构估算降 87.5%，
  这是**流量**口径，不等于耗时降幅。

实测结果、达标差距与门禁状态见 [docs/validation.md](validation.md)；本次单 case 实测 1.10x，
未达 1.20x 目标。

## 15. R2 V 维任务并行（本轮实现细节，A5 only）

对应资料库 `kimi_kda_optimize`「优化方案排序」🥈 2：`recurrent_kda` R2 V 维任务并行。
**本轮只实现代码与静态验证，不含设备实测**；性能收益与 1.20x 达标仍以 `target.md` §2 的
`Task Duration(us)` 口径判定。R1（§14）与 R2 是两个独立变量，必须分轮实验、分别记录收益。

### 15.1 问题与可分性

现状（`arch35/recurrent_kda.h` 的 `Process` / `ProcessHead`）：任务域只有 `B × H_v`，
一个核拿到 `(batch, head)` 后在核内按 `vStep` 串行遍历全部 V 列。A5 有 56 个 AIV，
case B/C/D 分别只有 8 / 6 / 2 个任务，核占用 8 / 6 / 2；case A 的 96 任务也有
40 核做 2 任务、16 核做 1 任务的长尾。

V 维可分的依据（逐元素独立，**无跨 V 归约**）：kernel 把状态视为 `[V, K]`，
每个 V 列 `S[:,v]` 的递推为

```text
dot[v]   = sum_k S[v,k] * k[k]            // 归约只沿 K 维
delta[v] = beta * (v_t[v] - dot[v])
S[v,:]   = exp(gate[k]) * S[v,:] + delta[v] * k[:]
o_t[v]   = sum_k S[v,k] * q[k]            // 归约只沿 K 维
```

`q/k/gate/beta` 是 head 级 K 维输入，与 V 列无关；`v_t`、`out`、`state` 都按 V 列切分。
因此把 `[0, dv)` 切成 `vChunkNum` 个互不重叠的 v-chunk 交给不同核，每个核从各自的
`state[:, vOffset:vOffset+curSingleV, :]` 出发独立递推即可，无需跨核同步或归约。

### 15.2 任务域与 work id 三维解码

`vStep` 语义扩展为「单个 v-chunk 的宽度」，`vChunkNum = ceil(dv / vStep)`。
任务线性编号（v-chunk 变化最快，同一 head 的相邻 chunk 分到相邻 task id）：

```text
taskIdx = ((batch * H_v) + head) * vChunkNum + vChunk
vChunk  = taskIdx % vChunkNum
head    = (taskIdx / vChunkNum) % H_v
batch   = taskIdx / (H_v * vChunkNum)
vOffset = vChunk * vStep
curSingleV = min(vStep, dv - vOffset)       // 尾块可不满
```

`taskNum = B * H_v * vChunkNum`，grid-stride（`taskIdx += GetBlockNum()`）保持不变。
`vChunkNum = 1` 时 `vOffset ≡ 0`、解码退化为原二维公式，R1 路径逐位不变。
R2 后（`dv=128`、`vStep=32` → `vChunkNum=4`）任务数：A 96→384、B 8→32、
C 6→24、D 2→8；A5 的 `blockDim = min(taskUnits, aivNum)` 不变，因此核占用按上表提升。

### 15.3 Host tiling 改动（逐文件）

| 文件 | 改动 |
| --- | --- |
| `op_kernel/recurrent_kda_struct.h` | 末尾加 `uint32_t vChunkNum`（1 = R2 关闭）。host/device 共用同一头文件，无新 TilingKey |
| `op_host/recurrent_kda_tiling_processor.h` | `RecurrentKdaTilingContext` 加 `enableVChunkParallel`（默认 1）、`vChunkStep`（默认 32）；`FillTilingShapeData` 先写 `vChunkNum=1`；`FinalizeVStepFromUb` 在 R2 生效时把 `selected.vStep` 收敛到 `min(原 vStep, 对齐后的 vChunkStep)`，再写 `vChunkNum=ceil(dv/vStep)`；`UpdateDynamicBlockDimByTaskUnits` 的 `taskUnits` 改为 `B * H_v * vChunkNum` |
| `op_host/recurrent_kda_tiling.cpp` | `BuildProcessorContext` 从环境变量读 3 个开关；`DoOpTiling` 在 `CalUbSize()` 之后二次刷新 blockDim；`PrintTilingData` 增加 `vChunkNum` |

**为什么需要二次刷新 blockDim**：现有链路 `AnalyzeShapes() → ProcessShapes()` 先算 blockDim，
`DoOpTiling() → CalUbSize() → ProcessUb()` 后才算出 `vStep`。R2 的 `vChunkNum` 依赖 `vStep`，
所以 `ProcessShapes` 阶段按 `vChunkNum=1` 得到与 R1 相同的 blockDim，`CalUbSize` 之后用最终
`vChunkNum` 再刷新一次（R2 关闭时两次结果相同）。`PostTiling` 的 `SetBlockDim` 取的就是刷新后的值。

**vStep 收敛规则**（仅 `isA5 != 0 && enableVChunkParallel != 0`）：把环境变量给的
`vChunkStep` 向下对齐到 16 的倍数并夹到 `[16, dv]`（原 `selected.vStep < 16` 时不启用 R2），
取 `min(selected.vStep, 对齐值)`。
16 的倍数保证 BF16（16×2B=32B）与 FP32 的 GM 写块都落在 32B 边界，避免相邻 v-chunk
写 `out` / `state` 时产生同一 32B block 的写冲突。缩小 `vStep` 只会降低 UB 占用：
`ubRestBytes = ubSize - fixedUbBytes - queueCoeff * vStep` 随之变大，`tmpBuff` 实际需求变小，
不会突破 UB 预算；buffer 深度（`stateOutBufferNum` / `attnOutBufferNum`）沿用原 profile 选择。
若原 `selected.vStep` 本就小于 `vChunkStep`（UB 紧张、本来就有多个 v-chunk），保持它，
R2 仍把已有的核内串行 v 循环并行化。

**A2/A3 不受影响**：非 A5 一律 `vChunkNum=1`、沿用原 `vStep` 与 wave 折叠公式；
`arch22` kernel 不读新字段、不改代码。

### 15.4 Kernel 改动（仅 `op_kernel/arch35/recurrent_kda.h`）

1. 构造函数读 `vChunkNum`（0 视为 1），派生 `vChunkParallel_ = vChunkNum > 1`。
2. `RKDATaskInfo` 增加 `vOffset`；`PrepareNextTask` 按 §15.2 三维解码，同时保留原有
   `cu_seqlens` 空段跳过、`ValidateStateSlots` 与 `ResolveInitialStateSlot`。
3. `Process()` 的 `taskNum` 改为 `B_ * NV_ * vChunkNum`，并把 `currentTask.vOffset` 与
   `nextTask.vOffset` 一并传入 `ProcessHead`（`CopyInBeta` 仍是每 task 一次）。
4. `ProcessHead` 用 `vBegin = vChunkParallel_ ? vOffset : 0`、
   `vEnd = vChunkParallel_ ? min(vBegin + vStep_, realV_) : realV_` 收窄 v 循环；
   R2 开启时每个 task 恰好处理一个 chunk，`v_i` 即该 chunk 的 GM 偏移。
   `attnOffset` / `curVOffset` / `CopyOutState(..., v_i, curSingleV)` 全部沿用 `v_i`，
   所以 `out` 与 `final_state` 的写区域自动按 V 列分片。
5. **跨 task 预取链**（本项最容易出错的地方，也是排序版文档点名的 `vOffset` 要求）：
   原实现在最后一个 v-chunk 时为下一 task 预取 `(nextStateSlot, nextHead, vOffset=0)`，
   下一 task 用 `statePrefetched` 直接消费。R2 后下一 task 可能落在同一 head 的另一个
   v-chunk，因此
   - 核内预取游标的终止条件由 `< realV_` 改为 `< vEnd`（`vEnd` 同时是 v 循环边界），
     否则本 task 会越界预取属于其它核的 v-chunk，打乱 `stateInQueue_` 的 FIFO；
   - 为下一 task 预取时改用 `PrefetchState(nextStateSlot, nextHead, nextVOffset, nextSingleV)`，
     `nextSingleV = min(vStep_, realV_ - nextVOffset)`；
   - `nextVOffset` 初值在 `statePrefetched` 时用 `vBegin + vStep_`（队列头已是本 task 的 chunk），
     否则用 `vBegin`。
   这样队列始终最多 2 个在途 chunk：本 task 1 个 + 下一 task 1 个，消费顺序与 R1 一致。
6. `CopyInQKVGate` 仍搬入整段 `q/k/v/gate`（每个 v-chunk 重复一次），
   `CopyInBeta` 与 raw-gate / qk-norm 的标量预处理也随之每 chunk 重做一次。这是排序版文档已列明的
   MTE2 + scalar 增量（decode 输入约 6KB/head），本轮**不做** v 读取裁剪或 GM 侧预处理结果复用，
   以最小化位级一致性风险；如后续实测这部分成为新瓶颈，再单独开一轮（单变量）。

### 15.5 语义等价与竞态

- 算术、归约顺序、R1 的 `NeedStore` 判定、pending flush 逻辑都不改；每个 v-chunk 的
  token 循环与原来核内对应 `v_i` 的那轮循环完全同序，期望 `out` / `final_state` 逐位一致。
- 不同 v-chunk 写 `out` 的 `[vOffset, vOffset+curSingleV)` 与 `state` 的对应 V 列切片，
  区域互斥；`vChunkStep` 的 16 倍数约束保证 GM 写块边界对齐，无同块写竞争。
- `ssm_state_indices` 是 head/token 级索引，各 chunk 读到相同槽，写回同一槽的不同 V 列，
  未命中槽仍保持不变；空序列仍被 `PrepareNextTask` 跳过。
- `stateInQueue_` 双缓冲的 EnQue/DeQue 计数在 R2 开启/关闭两条路径下都严格配对：
  关闭时队列按原 v 循环全量流水；开启时每个 task 消费 1 个、最多再为下一 task 预取 1 个。

### 15.6 开关与单变量门禁

公开 attr / aclnn / def.cpp 调用链不改（保持 `target.md` §6 的公开接口契约）。
为能在**同一二进制**做 R1/R2 独立 A/B，host `BuildProcessorContext` 读三个环境变量
（缺省即默认行为，非法值回落到默认）：

| 环境变量 | 默认 | 作用 |
| --- | --- | --- |
| `RKDA_VCHUNK_PARALLEL` | `1` | `0` 关闭 R2，回到 R1 的二维任务域与原 `vStep` |
| `RKDA_VCHUNK_STEP` | `32` | R2 的 v-chunk 宽度上限（向下对齐到 16 的倍数，夹到 `[16, dv]`） |
| `RKDA_STORE_STATE_EVERY_TOKEN` | `0` | R1 回退开关接线（§14 的「待补齐」项，本轮顺带接通，不改变默认值） |

单变量对照：`baseline = RKDA_VCHUNK_PARALLEL=0`（R1 现状），
`opt = RKDA_VCHUNK_PARALLEL=1`，其余环境变量、构建命令、输入与采样口径完全相同。

### 15.7 验证门禁（本轮尚未完成的设备侧工作）

1. 先按 `target.md` §3 补 case A–D 的 A5 `op_summary` 基线；当前 decode 侧 A5 实测仍为零。
2. `out/final_state/gk/Aqk/Akk/w/u/qg/kg/v_new/h` 按 `KDA_FORWARD_VALIDATION_REPORT.md` 的
   abs/rel/cos 口径比对，另跑 §14 的 5/5 语义边界（inplace、槽切换、varlen 空段、
   `output_final_state=False`、K-first/V-first 两布局与 FP32/BF16 state）。
3. `atk_recurrent_kda_mss.json` 已补 A5 `vChunkNum>1` 最小用例（case D shape），
   README 的「TilingKey → mss case id」映射同步更新；该用例须在设备上跑通，
   未跑通不得进入正式验收。本实现不产生新 TilingKey（`tilingKey_` 恒为 0）。
4. 逐 case 记录 `Task Duration(us)`（5 预热 + ≥10 采样），收益须超过同条件重复测量波动；
   R1 与 R2 的收益分别汇报，不合并。
5. 风险复核：每 v-chunk 重复搬入 q/k/v/gate 带来的 MTE2 增量、任务数增大后的调度开销、
   case A 的 384 任务负载均衡，均以设备实测为准；若 case A 回退，可用
   `RKDA_VCHUNK_PARALLEL=0` 或把 `RKDA_VCHUNK_STEP` 调大来分档实验。

### 15.8 明确不做

- 不改 `arch22` kernel、不改公开 API/attr、不新增 TilingKey、不裁 v 输入搬运、
  不把 `S@k/S@q` 投 Cube（`target.md` §6 明令禁止）、不动 host 侧张量分配治理（另一轨 P0-1）。

## 16. R3 融合状态步进 + 占用感知 V 切分（A5 only）

### 16.1 R2 实测回归与归因

R2（§15）在 case A（`B=1,T=8,H=8,HV=96,K=V=128`）上实测 **54.68 → 65.29 us（0.84x，
+19.4%）**，对照组 `chunk_kda_fwd` ±0.3%，精度与 R1 完全一致，属于纯性能回归。

结构性原因（与实测方向一致）：

1. **任务域本来就已占满核**：case A 的 `B × H_v = 96 > 56 AIV`，R1 的 make-span 已经是
   2 个任务单位；V 切分只可能把 make-span 从 2.0 压到 1.75 个单位（最优 12.5%），
   而 `vChunkNum = 4` 会让每个 head 的 q/k/v/gate/beta 准备与任务派发重复 4 次。
2. 单个 v-chunk 任务很小（8 token × 32 行），每个任务的固定开销（QKV+gate 搬入与 Cast、
   beta 搬入、state 预取等待、跨任务预取发布、pending 输出队列）无法被摊薄。
   96→384 任务后这段固定开销按任务数线性放大。

结论：**V 维切分只在 `B × H_v` 未占满 AIV 时才是净收益**（case B/C/D），
对已饱和的 case A 必须保持 R1 的核内 V 循环。

### 16.2 R3-A 占用感知 V 切分（host tiling）

`FinalizeVStepFromUb` 的 V 切分规则改为：

```text
若 是A5 且 开关!=0 且 dv>0：
  maxChunks = dv / 16
  若 开关==2（旧 R2，手工 A/B）：
      vStep = clamp(向下对齐 16 的 vChunkStep, [16, dv]，且 < UB 选定 vStep)
      vChunkNum = ceil(dv / vStep)
  否则（开关==1，默认自动）：
      若 B*H_v < AIV：
          limit = min(AIV / (B*H_v), maxChunks)
          chunk = 不超过 limit 的最大 2 的幂
          while chunk>1 且 dv/chunk > UB 选定 vStep：chunk /= 2
      若 chunk>1：vChunkNum = chunk；vStep = dv / chunk（≤ UB 选定 vStep，预算只减不增）
```

- 2 的幂 + `dv ∈ {128, 256}` 保证 `dv / chunk` 整除且 ≥16，相邻 v-chunk 的
  `out`/`state` GM 写窗口仍落在 16 元素（FP32 64B / BF16 32B）边界。
- 每个任务恰好拥有一个 v-chunk，因此 chunk 宽度必须 ≤ UB 选定 vStep（buffer profile
  按该 vStep 分配）；不满足时把 chunk 减半，最坏退化为 R1 核内 V 循环。
- 各 case 结果（AIV=56，`dv=128`）：

| case | B×H_v | R1 轮次 | R3 vChunkNum / vStep | R3 任务数 / 轮次 |
| --- | ---: | ---: | --- | --- |
| A | 96 | 2 | 1 / 64（UB 选定值） | 96 / 2（与 R1 相同） |
| B | 8 | 1 | 4 / 32 | 32 / 1 |
| C | 6 | 1 | 8 / 16 | 48 / 1 |
| D | 2 | 1 | 8 / 16 | 16 / 1 |

case A 不再切分（恢复 R1 的单任务成本），B/C/D 用切分创造原本不存在的并行度。

### 16.3 R3-B 融合状态步进（kernel，K==128 快路径）

R1/R2 的每个 token 走两遍 V 行循环：

1. `DecayMatVecReduce128`：读 state → 乘 gate → 乘 k → ReduceSum，**写回 decayed state** 与 dot；
2. `ProcessDeltaKQReduce128`：读回 dot 广播、读回 state → 乘 beta 得 delta → `state += delta*k`
   → 乘 q → ReduceSum，再写回 state。

两遍之间有一次 `PipeBarrier<PIPE_V>`。以 case A 计（8 token × 2 chunk × 64 行 = 1024 次行步进，
单任务 27.3 us / 1.65 GHz ≈ 44 cycle/行），该循环是纯粹的指令吞吐瓶颈。

R3 用单遍寄存器常驻实现（`FusedStateStep128`）：

- state 每次 token **只读一次、只写一次**，decayed state 与更新后的 state 都在寄存器中传递；
- 每行的 dot 用 `ReduceSum` + `Duplicate(dot, dot, mask)` **在寄存器内广播**，去掉
  「store 标量 → BRC 读回」的 UB 往返（该模式与 `arch35/recurrent_gated_delta_rule`
  的已验证实现一致）；
- rank-1 更新与点积累加改用 `MulAddDst`；
- 每次迭代处理 **2 个 V 行**，两条独立依赖链并行喂满向量流水；行数为奇数时走单行尾处理。

每行指令数从约 28 降到约 17（-40%），且每 token 少一次 `PipeBarrier` 与一次
state UB 往返。**这是指令数口径的预期，不是实测结论。**

**数值口径**：`MulAddDst` 为单次舍入的乘加，与 R1/R2 的 `Mul + Add` 存在 FP32 ULP 级差异；
算术顺序、归约顺序与 `NeedStore` 判定不变，bf16 输出在 `KDA_FORWARD_VALIDATION_REPORT.md`
的 abs/rel/cos 容差内。需要逐位复核 R1 时用 `RKDA_FUSE_STATE_PASSES=0`
（同一二进制）回到两段式路径。

### 16.4 开关与单变量门禁

| 环境变量 | 默认 | 作用 |
| --- | --- | --- |
| `RKDA_FUSE_STATE_PASSES` | `1` | `0` 关闭融合，回到 R1 两段式（逐位对齐） |
| `RKDA_VCHUNK_PARALLEL` | `1` | `0` 关闭 V 切分；`1` 占用感知自动切分；`2` 旧 R2 固定宽度切分 |
| `RKDA_VCHUNK_STEP` | `32` | 仅开关=2 生效的固定 chunk 宽度 |
| `RKDA_STORE_STATE_EVERY_TOKEN` | `0` | R1 回退开关 |

单变量对照：
- 融合收益：`RKDA_FUSE_STATE_PASSES=1` ↔ `0`（V 切分都取自动）；
- 切分收益：`RKDA_VCHUNK_PARALLEL=0` ↔ `1`（融合都开）。
两项必须分别记录，不得合并汇报。

### 16.5 验证门禁（本轮尚无设备实测）

1. case A–D 逐 case 采 `op_summary Task Duration(us)`（5 预热 + ≥10 采样），
   先用同一二进制做 §16.4 的两组单变量对照。
2. `out/final_state` 按 `KDA_FORWARD_VALIDATION_REPORT.md` 的 abs/rel/cos 比对；
   另跑 §14 的 5/5 语义边界（inplace、槽切换、varlen 空段、`output_final_state=False`、
   K-first/V-first 与 FP32/BF16 state）。
3. `atk_recurrent_kda_mss.json` id 1 在自动规则下为 `vChunkNum=8 / vStep=16`（case D shape），
   须在设备上跑通 `-scope=mssanitizer`；本实现不产生新 TilingKey（`tilingKey_` 恒 0）。
4. case A 的达标判定：R3 只作用于 kernel 内部；若测量口径是端到端 wall clock，
   固定 host/launch 开销会稀释 kernel 收益，须以 `Task Duration(us)` 为准。

### 16.6 明确不做

- 不改 `arch22`、不改公开 API/attr/aclnn 链路、不新增 TilingKey；
- 不把 `S@k/S@q` 投 Cube；不改 host 侧张量分配；
- 不改变 `NeedStore` 语义与 state 槽写回规则；
- 本轮不改 `CopyInQKVGate` 的按 chunk 重复搬入（仅在 `B*H_v < AIV` 的 case B/C/D 生效）。
