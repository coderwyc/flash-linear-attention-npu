# ChunkKdaFwd ATK 工程

本目录提供 `chunk_kda_fwd` 的 ATK 单算子工程。通用版本要求、case 范围、测试动作和
结果检查规则见 [`../README.md`](../README.md)。

## 输入限制

- `layout` 支持 `BSND/BNSD/TND/NTD`；`layout` 只描述输入，输出布局由接口固定约定。
- `BSND` 下 `q/k=[B,T,H_k,K]`，`v=[B,T,H_v,V]`，`g=[B,T,H_v,K]`，`beta=[B,T,H_v]`。
- `BNSD` 下 `q/k=[B,H_k,T,K]`，`v=[B,H_v,T,V]`，`g=[B,H_v,T,K]`，`beta=[B,H_v,T]`。
- `TND/NTD` 使用打包 token；`cu_seqlens` 从 `0` 开始、以总 token 数结束且单调不减。
- head 映射满足 `0 < H_k <= H_v <= 128` 且 `H_v % H_k == 0`。
- `q/k/v` 支持 `BFLOAT16/FLOAT16`；`g` 支持 `FLOAT/BFLOAT16`；`beta` 支持 `FLOAT/BFLOAT16`。
- `K/V` 只支持两档且必须同档：`K=V=64` 或 `K=V=128`；混合档（如 `K=64,V=128`）与其它
  取值（含 `V=256`）返回 `ACLNN_ERR_PARAM_INVALID`，负向用例覆盖同类拦截。
- `chunk_size` 支持 `64/128`；rank-4 变长输入要求 `B=1`，逻辑序列数最多 `1024`。
- `use_gate_in_kernel=true` 时必须提供 `A_log`；`safe_gate=true` 时 `lower_bound` 取 `[-5,0)`。
- `initial_state` 如提供，末两维由 `state_v_first` 解释为 `[K,V]` 或 `[V,K]`。

## 精度拓扑

精度标准统一使用 `mixed_tolerance_bm`。显式 CPU 节点调用 executor 的 FP64 路径生成
唯一 golden，显式 NPU 节点只运行 DUT。CPU golden 输出转换为 FP32，NPU 输出保持算子
原始 dtype，由 ATK 按混合容差规则比较。

```text
ATK accuracy task
|-- CPU FP64 golden (output FP32)
`-- NPU DUT
```

## 运行

在仓库根目录准备好 ATK、CANN、OPP 和 Python 包环境后执行：

```bash
bash tests/atk/run_test_cpu.sh -op=chunk_kda_fwd -npu_device_id=0 -scope=accuracy
```

只验证前 5 个 case：

```bash
CASE_START=0 CASE_END=5 \
bash tests/atk/run_test_cpu.sh -op=chunk_kda_fwd -npu_device_id=0 -scope=accuracy
```

确定性回归会重复运行 MSS 用例并逐位比较全部可见输出。MSS 包含 #440 的 63-token 单序列
尾块场景，通过 96 个 value heads 放大并行调度覆盖，同时启用 `disable_recompute=true`、最终状态
和全部中间量：

```bash
DC_LOOP_NUMS=100 \
bash tests/atk/run_test_cpu.sh -op=chunk_kda_fwd -npu_device_id=0 -scope=determinism
```

性能、确定性、mssanitizer 和用例生成均通过统一脚本的对应 `-scope` 执行。

## iter0010：Arch22 FP32 state UB 常驻验收记录

- 被测实现：`arch22/chunk_fwd_h_vec.h` 的 FP32 rolling state UB 常驻，候选 patch 与已测试 wheel
  `26.9.1+iter.10.devfe8af4a` 完全一致。
- 标杆与标准：沿用本文 CPU FP64 golden 和 `mixed_tolerance_bm`，未修改输入生成、容差或固定种子。
- 910B4 卡 4：GLM 13/13；ATK 48 个中 42 个通过，失败仅为既有 `{254,255,262,263,270,271}`；
  直接 `chunk_fwd_h` GDN 2/2；initial/final/state_layout/varlen 差分 5/5 且全部 maxdiff=0。
- ATK determinism=100、GLM fused/V2 各 100 轮均通过；56/56 指纹逐位一致。mssanitizer 沿用用户
  既有豁免，不记通过。

性能使用卡 4 同会话 baseline/candidate 两轮、预热 10、20 launch median。整算子 geomean 为
+0.904585%（会话）/+1.020074%（锚点），**未达到原定 2% 目标**；用户于 2026-10-23 明确接受
整算子正收益即可，批准合入该阈值例外。ChunkFwdH kernel geomean 为 +4.143740%/+4.075875%。

| case | 路径 | baseline µs | candidate run1/run2 µs | speedup | 用户裁决 |
| --- | --- | ---: | ---: | ---: | --- |
| T512 | fused | 956.819 | 937.149 / 937.999 | +2.056% | 接受 |
| T1024 | fused | 1851.467 | 1854.417 / 1841.057 | -0.159% | 接受 |
| T2048 | fused | 3648.983 | 3637.683 / 3653.293 | +0.310% | 接受 |
| T4096 | V2 | 5994.350 | 5935.719 / 5939.629 | +0.978% | 接受 |
| T8192 | V2 | 10870.277 | 10769.305 / 10765.246 | +0.929% | 接受 |
| T16384 | V2 | 20651.903 | 20417.668 / 20442.569 | +1.134% | 接受 |
| T32768 | V2 | 41236.066 | 40818.146 / 40803.285 | +1.013% | 接受 |

所有 chunk case 两轮 median 偏差均小于 1%。原定“整算子 geomean ≥2%”总体目标未达成，
但整算子两种对比口径均为正收益，且无稳定 case 劣化超过 1%，故按用户明确决定接受。
T4096/T16384 的 state UB↔GM 流量减少 508/2044 MiB，MTE3 指令约减少 33%。
