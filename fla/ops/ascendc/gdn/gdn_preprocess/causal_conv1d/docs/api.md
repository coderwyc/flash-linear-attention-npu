# CausalConv1d API 与边界

方案设计规则版本：V2

本文件与 `README.md`、`docs/aclnnCausalConv1d.md` 共同记录当前公共接口；优化不得改变这些契约。

## 1. 入口

- Python：`fla_npu.ops.ascendc.causal_conv1d_fn`（FN/prefill）和 `causal_conv1d_update`（decode/MTP）。
- C：`aclnnCausalConv1dGetWorkspaceSize` / `aclnnCausalConv1d`。
- Ascend C L0：同一 `causal_conv1d` kernel，按 runMode 和 tiling key 分派。

## 2. 数据与属性

- `x`：FP16/BF16，dim-last；FN 支持 `(T,D)`、`(B,S,D)`，UPDATE 支持 `(B,D)`、`(B,S,D)` 及带 queryStartLoc 的 `(T,D)`。
- `weight`：`[W,D]`，W=2/3/4，D 为 16 的倍数。
- `bias`：可选 `[D]`。
- `convStates`：`[N,L,D]`，L≥W-1；UPDATE 必须提供且原地更新，FN 可省略。
- `queryStartLoc/cacheIndices/numAcceptedTokens`：可选 INT32 device Tensor；`hasInitialState` 为 BOOL/INT32。
- `activation`：`none`、`silu` 或 `swish`。
- `runMode`：0=FN，1=UPDATE；`headNum=0` 保持 flat 输出。
- `maxQueryLen`：UPDATE varlen 的最大分段长度上界，其他模式为 -1。
- 对应 `*Cpu` Host-array metadata 与 device Tensor metadata 互斥。

## 3. 输出与状态语义

- 输出 dtype 与 x 相同；UPDATE 默认原地写回 x，传入 out 时写 out，并始终原地更新 convStates。
- UPDATE 每个 token 计算全部输出，不因 accepted token 数而跳过 rejected token。
- decode T=1：`new_state=[old_state[1],old_state[2],x[0]]`。
- MTP speculative：`new_state[0]=old_state[offset+1]`、`new_state[1]=old_state[offset+2]`、`new_state[2+t]=x[t]`；`offset=clamp(accepted-1,0,stateLen-3)`。
- full/partial 仅改变 offset 和初始状态选择，不能改成普通三行写回或跳过 token。
- FN 未提供 initial state 时使用零历史；有 initial state 时必须先保护 snapshot 再推进，不能直接删除全局同步。

## 4. 已知限制

- W 仅 2/3/4；D 必须为 16 的倍数；x/weight/bias/state/y dtype 一致。
- `queryStartLoc` 首项为 0、单调不减，实际范围由 metadata 决定。
- `numAcceptedTokens` 仅 UPDATE speculative 且当前要求 W=4。
- `nullBlockId` 非负时跳过保留空状态块，负值禁用。
- 不改变接口、输入布局、状态布局、输出形状、容差或 CPU golden 即为本轮优化的硬约束。
