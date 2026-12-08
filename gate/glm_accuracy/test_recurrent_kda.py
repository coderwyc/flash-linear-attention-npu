"""recurrent_kda 自建 GLM shape 精度门槛（CPU FP64 golden 对比）。

golden：仓内 tests/atk/recurrent_kda/executor_recurrent_kda.py 的
recurrent_kda_reference（手册所指 tests/reference/recurrent_kda_reference.py
在该仓不存在，实际 golden 在 executor 中，见 gate/README.md），逐语句复刻，
仅把内部计算精度从 fp32 提升为 fp64（本文件即 CPU FP64 golden）。

容差（禁止放宽）：对齐仓内 mixed_tolerance_bm（ATK 26.9.8
atk/configs/mixed_tolerance_benchmark_config.py，V1 配置）：
  输出 out（BF16）：rtol=1.56e-2, atol=1.56e-2, matched_ratio>=0.99,
                    max_abs_error<=1e0 或 <=32*ULP；
  state pool（FP32）：rtol=9.77e-4, atol=1.53e-5, matched_ratio>=0.99,
                    max_abs_error<=1e-2 或 <=32*ULP。

覆盖（手册 §3.1 矩阵取档）：decode N∈{1,128} T=1；MTP N=8 T=4
num_accepted_tokens 全收/部分收。inplace_final_state=True 会改写 state pool，
每个 case 都重建输入（手册附录 B 警告）。

用法：python3 gate/glm_accuracy/test_recurrent_kda.py [--device 2]
退出码非零即存在 FAIL。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.inputs import RECURRENT_KWARGS, build_recurrent_kda
from common.tolerance import mixed_tolerance_check


# ---------------------------------------------------------------------------
# CPU golden：逐语句复刻 tests/atk/recurrent_kda/executor_recurrent_kda.py 的
# recurrent_kda_reference，内部计算精度提升为 fp64（原实现固定 .float()）。
# ---------------------------------------------------------------------------

def _flatten_bsnd(x: torch.Tensor, layout: str) -> torch.Tensor:
    if layout == "TND":
        return x
    if layout != "BSND":
        raise ValueError("layout must be BSND or TND")
    return x.reshape(x.shape[0] * x.shape[1], *x.shape[2:])


def _seq_ranges(total_tokens: int, cu_seqlens):
    offsets = [int(o) for o in cu_seqlens]
    if offsets[0] != 0 or offsets[-1] != total_tokens:
        raise ValueError("bad cu_seqlens")
    return list(zip(offsets, offsets[1:]))


def _state_slot(ssm_state_indices: torch.Tensor, seq_idx: int, start: int, token: int) -> int:
    if ssm_state_indices.ndim == 1:
        return int(ssm_state_indices[token].item())
    if ssm_state_indices.ndim == 2:
        return int(ssm_state_indices[seq_idx, token - start].item())
    raise ValueError("ssm_state_indices must be packed [T] or speculative [seq_num,max_step]")


def recurrent_kda_golden(q, k, v, g, beta, initial_state, *,
                         cu_seqlens, ssm_state_indices, A_log, dt_bias,
                         num_accepted_tokens, layout, scale,
                         use_qk_l2norm_in_kernel, use_gate_in_kernel,
                         use_beta_sigmoid_in_kernel, allow_neg_eigval,
                         safe_gate, lower_bound, state_v_first,
                         compute_dtype=torch.float64):
    cd = compute_dtype
    q_flat = _flatten_bsnd(q, layout).to(cd)
    k_flat = _flatten_bsnd(k, layout).to(cd)
    v_flat = _flatten_bsnd(v, layout).to(cd)
    g_flat = _flatten_bsnd(g, layout).to(cd)
    beta_flat = _flatten_bsnd(beta, layout).to(cd)
    total_tokens, h, dk = q_flat.shape
    _, hv, dv = v_flat.shape
    scale = (dk ** -0.5) if scale is None else scale

    if use_qk_l2norm_in_kernel:
        q_flat = F.normalize(q_flat, p=2, dim=-1)
        k_flat = F.normalize(k_flat, p=2, dim=-1)
    q_flat = q_flat * scale

    if use_gate_in_kernel:
        gate = g_flat
        if dt_bias is not None:
            gate = gate + dt_bias.to(cd).reshape(hv, dk).unsqueeze(0)
        exp_a = torch.exp(A_log.to(cd)).reshape(1, hv, 1)
        if safe_gate:
            gate = lower_bound * torch.sigmoid(exp_a * gate)
        else:
            gate = -exp_a * F.softplus(gate)
    else:
        gate = g_flat
    gate_decay = torch.exp(gate)

    beta_eff = beta_flat
    if use_beta_sigmoid_in_kernel:
        beta_eff = torch.sigmoid(beta_eff)
        if allow_neg_eigval:
            beta_eff = beta_eff * 2.0

    ranges = _seq_ranges(total_tokens, cu_seqlens)
    state = initial_state.to(cd).clone()
    if not state_v_first:
        state = state.transpose(-1, -2).contiguous()
    out_flat = torch.zeros((total_tokens, hv, dv), dtype=cd)

    for seq_idx, (start, end) in enumerate(ranges):
        if start == end:
            continue
        state_slot = seq_idx
        if ssm_state_indices is not None:
            token = start
            if num_accepted_tokens is not None:
                token = start + int(num_accepted_tokens[seq_idx].item()) - 1
            state_slot = _state_slot(ssm_state_indices, seq_idx, start, token)
        for hv_idx in range(hv):
            h_idx = hv_idx // (hv // h)
            state_cur = state[state_slot, hv_idx].clone()
            for token in range(start, end):
                state_cur = state_cur * gate_decay[token, hv_idx].unsqueeze(0)
                delta = v_flat[token, hv_idx] - torch.mv(state_cur, k_flat[token, h_idx])
                delta = delta * beta_eff[token, hv_idx]
                state_cur = state_cur + torch.outer(delta, k_flat[token, h_idx])
                out_flat[token, hv_idx] = torch.mv(state_cur, q_flat[token, h_idx])
                out_slot = (_state_slot(ssm_state_indices, seq_idx, start, token)
                            if ssm_state_indices is not None else seq_idx)
                state[out_slot, hv_idx] = state_cur

    if not state_v_first:
        state = state.transpose(-1, -2).contiguous()
    out = out_flat.reshape(v.shape) if layout == "BSND" else out_flat
    return out, state


def run_case(n: int, t: int, accepted: str, device: str) -> bool:
    from fla_npu.ops.ascendc import recurrent_kda

    tensors, spec = build_recurrent_kda(n, t, accepted)
    name = f"recurrent_kda n={n} t={t} accepted={accepted}"

    # CPU FP64 golden（输入值与 DUT 逐位一致：同一份 storage 张量升精度）
    golden_out, golden_state = recurrent_kda_golden(
        tensors["q"], tensors["k"], tensors["v"], tensors["g"], tensors["beta"],
        tensors["state_pool"],
        cu_seqlens=tensors["cu_seqlens"],
        ssm_state_indices=tensors["state_indices"],
        A_log=tensors["A_log"], dt_bias=tensors["dt_bias"],
        num_accepted_tokens=tensors["num_accepted"],
        layout=RECURRENT_KWARGS["layout"], scale=RECURRENT_KWARGS["scale"],
        use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True, allow_neg_eigval=False,
        safe_gate=True, lower_bound=-5.0, state_v_first=True,
    )

    # NPU DUT：state pool 每次重建（inplace 写回）
    pool = tensors["state_pool"].to(device)
    out, _ = recurrent_kda(
        tensors["q"].to(device), tensors["k"].to(device), tensors["v"].to(device),
        tensors["g"].to(device), tensors["beta"].to(device), pool,
        cu_seqlens=tensors["cu_seqlens"].to(device),
        ssm_state_indices=tensors["state_indices"].to(device),
        A_log=tensors["A_log"].to(device), dt_bias=tensors["dt_bias"].to(device),
        num_accepted_tokens=(None if tensors["num_accepted"] is None
                             else tensors["num_accepted"].to(device)),
        **RECURRENT_KWARGS,
    )
    torch.npu.synchronize()

    ok_out, d_out = mixed_tolerance_check(out, golden_out, torch.bfloat16)
    ok_state, d_state = mixed_tolerance_check(pool, golden_state, torch.float32)
    ok = ok_out and ok_state
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    print(f"    out:   {d_out}")
    print(f"    state: {d_state}")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=2)
    args = parser.parse_args()

    import torch_npu  # noqa: F401
    torch.npu.set_device(args.device)
    device = f"npu:{args.device}"

    cases = [
        (1, 1, "none"),      # decode 最小 N
        (128, 1, "none"),    # decode 最大 N
        (8, 4, "full"),      # MTP num_accepted_tokens 全收
        (8, 4, "partial"),   # MTP num_accepted_tokens 部分收
    ]
    results = [run_case(n, t, acc, device) for n, t, acc in cases]
    passed = sum(results)
    print(f"test_recurrent_kda: {passed}/{len(results)} PASS")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
