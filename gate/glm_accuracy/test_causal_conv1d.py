"""causal_conv1d_fn / causal_conv1d_update 自建 GLM shape 精度门槛。

golden：仓内 tests/atk/causal_conv1d/executor_causal_conv1d.py 的 run_cpu
（_causal_conv1d_ref，逐 token 因果深度卷积）扩展而来：原实现不覆盖
silu 激活 / has_initial_state / UPDATE 模式 / num_accepted_tokens，本文件按
kernel 语义（fla/ops/ascendc/gdn/gdn_preprocess/causal_conv1d/op_kernel/
causal_conv1d.h）补齐这些路径，CPU FP64 计算：
- FN：y[t] = silu(Σ_j w[j]·x[t-(W-1)+j])，历史窗 = conv_state 行（has_init）
  或全零；写回 state = 序列最后 W-1 个原始 x（WriteBackFnState）。
- UPDATE：hasInit 恒为 true（kernel ProcessDefaultByWindowMode 内
  `const bool hasInit = true;`）；num_accepted_tokens 时
  offset = clamp(accepted-1, 0, state_len-(W-1))，历史窗从 offset 起读；
  state_len >= (W-2)+T 时走 WriteBackStateSpec：state[0]=old[offset+1]、
  state[1]=old[offset+2]、state[2+t]=x[t]；否则退化为普通写回
  （state = 流末尾 W-1 个原始 token）。
- 激活只作用于输出 y，state 保存原始 x。

容差（禁止放宽）：mixed_tolerance_bm BF16 档（ATK 26.9.8
atk/configs/mixed_tolerance_benchmark_config.py V1）：
  rtol=1.56e-2, atol=1.56e-2, matched_ratio>=0.99,
  max_abs_error<=1e0 或 <=32*ULP。x/y/conv_state 均为 BF16。

覆盖（手册 §3.2/§3.4 取档）：
- fn：T∈{1024,16384} × has_initial_state∈{True,False}，通道 24576；
- update：decode N∈{1,128} T=1；MTP N=8 T=4 部分收；通道 24576。

用法：python3 gate/glm_accuracy/test_causal_conv1d.py [--device 2]
退出码非零即存在 FAIL。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.inputs import CONV_WIDTH, build_causal_conv1d_fn, build_causal_conv1d_update
from common.tolerance import mixed_tolerance_check


def _silu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


def _conv_rows(stream: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """stream [W-1+T, C]、weight [W, C] → y [T, C]，y[t]=Σ_j w[j]·stream[t+j]。"""
    width = weight.shape[0]
    cols = [stream[j:j + stream.shape[0] - width + 1] for j in range(width)]
    return sum(w.unsqueeze(0) * c for w, c in zip(weight, cols))


def conv_fn_golden(x, weight, conv_state_row, has_initial_state: bool,
                   compute_dtype=torch.float64):
    """causal_conv1d_fn 单序列 golden。返回 (y, final_state_row)。"""
    cd = compute_dtype
    x64 = x.to(cd)
    w64 = weight.to(cd)
    hist = conv_state_row.to(cd) if has_initial_state else torch.zeros_like(
        conv_state_row, dtype=cd)
    stream = torch.cat([hist, x64], dim=0)
    y = _silu(_conv_rows(stream, w64))
    final_state = stream[x64.shape[0]:x64.shape[0] + CONV_WIDTH - 1]
    return y, final_state


def conv_update_golden(x, weight, conv_state_row, num_accepted,
                       compute_dtype=torch.float64):
    """causal_conv1d_update 单序列 golden。返回 (y, new_state_row)。"""
    cd = compute_dtype
    x64 = x.to(cd)
    w64 = weight.to(cd)
    state = conv_state_row.to(cd)
    state_len = state.shape[0]
    t = x64.shape[0]
    width = w64.shape[0]

    offset = 0
    if num_accepted is not None:
        offset = min(max(int(num_accepted) - 1, 0), state_len - (width - 1))
    hist = state[offset:offset + width - 1]
    stream = torch.cat([hist, x64], dim=0)
    y = _silu(_conv_rows(stream, w64))

    if num_accepted is not None and width == 4 and state_len >= (width - 2) + t:
        new_state = state.clone()
        new_state[0] = state[offset + 1]
        new_state[1] = state[offset + 2]
        new_state[2:2 + t] = x64
    else:
        new_state = stream[t:t + width - 1]
    return y, new_state


def run_fn_case(t: int, has_initial_state: bool, device: str) -> bool:
    from fla_npu.ops.ascendc import causal_conv1d_fn

    tensors, spec = build_causal_conv1d_fn(t, has_initial_state=has_initial_state)
    name = f"causal_conv1d_fn t={t} has_initial_state={has_initial_state}"

    golden_y, golden_row = conv_fn_golden(
        tensors["x"], tensors["weight"], tensors["conv_state"][1], has_initial_state)
    golden_state = tensors["conv_state"].to(torch.float64).clone()
    golden_state[1] = golden_row  # 第 0 行为保留 null 块，应保持不变

    conv_state = tensors["conv_state"].to(device)  # 每次重建（FN 原地写回）
    y = causal_conv1d_fn(
        tensors["x"].to(device), tensors["weight"].to(device), None,
        conv_states=conv_state,
        query_start_loc=tensors["query_start_loc"].to(device),
        cache_indices=tensors["cache_indices"].to(device),
        has_initial_state=tensors["has_initial_state"].to(device),
        activation="silu",
    )
    torch.npu.synchronize()

    ok_y, d_y = mixed_tolerance_check(y, golden_y, torch.bfloat16)
    ok_s, d_s = mixed_tolerance_check(conv_state, golden_state, torch.bfloat16)
    ok = ok_y and ok_s
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    print(f"    y:     {d_y}")
    print(f"    state: {d_s}")
    return ok


def run_update_case(n: int, t: int, accepted: str, device: str) -> bool:
    from fla_npu.ops.ascendc import causal_conv1d_update

    tensors, spec = build_causal_conv1d_update(n, t, accepted=accepted)
    name = f"causal_conv1d_update n={n} t={t} accepted={accepted}"

    # 逐序列 CPU FP64 golden（有效行为第 1..n 行；第 0 行 null 块应保持不变）
    golden_ys = []
    golden_state = tensors["conv_state"].to(torch.float64).clone()
    for seq in range(n):
        acc = None if tensors["num_accepted"] is None else int(
            tensors["num_accepted"][seq].item())
        y_seq, s_seq = conv_update_golden(
            tensors["x"][seq * t:(seq + 1) * t], tensors["weight"],
            tensors["conv_state"][seq + 1], acc)
        golden_ys.append(y_seq)
        golden_state[seq + 1] = s_seq
    golden_y = torch.cat(golden_ys, dim=0)

    x = tensors["x"].to(device)                # UPDATE 原地写回 x，每次重建
    conv_state = tensors["conv_state"].to(device)
    y = causal_conv1d_update(
        x, conv_state, tensors["weight"].to(device),
        bias=None, activation="silu",
        conv_state_indices=tensors["conv_state_indices"].to(device),
        num_accepted_tokens=(None if tensors["num_accepted"] is None
                             else tensors["num_accepted"].to(device)),
        query_start_loc=tensors["query_start_loc"].to(device),
        max_query_len=t,
    )
    torch.npu.synchronize()

    ok_y, d_y = mixed_tolerance_check(y, golden_y, torch.bfloat16)
    ok_s, d_s = mixed_tolerance_check(conv_state, golden_state, torch.bfloat16)
    ok = ok_y and ok_s
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    print(f"    y:     {d_y}")
    print(f"    state: {d_s}")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=2)
    args = parser.parse_args()

    import torch_npu  # noqa: F401
    torch.npu.set_device(args.device)
    device = f"npu:{args.device}"

    results = []
    for t in (1024, 16384):
        for has_init in (True, False):
            results.append(run_fn_case(t, has_init, device))
    results.append(run_update_case(1, 1, "none", device))
    results.append(run_update_case(128, 1, "none", device))
    results.append(run_update_case(8, 4, "partial", device))

    passed = sum(results)
    print(f"test_causal_conv1d: {passed}/{len(results)} PASS")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
