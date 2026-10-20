"""chunk_kda_fwd 自建 GLM shape 精度门槛（CPU FP64 golden 对比）。

golden：仓内 tests/atk/chunk_kda_fwd/executor_chunk_kda_fwd.py 的
_torch_fp64_golden 数学（_gate_cumsum / _stable_causal_scores / 块状态递推），
改为按 chunk 流式计算、只产出 attn_out 与 final_state 两个生产可见输出
（原实现另产出 Aqk/Akk/w/u/qg/kg/v_new/h，本用例不需要，省去以控制内存）。
_stable_causal_scores 逐行复刻（16 行分块的数值稳定 causal 打分）。

容差（禁止放宽）：对齐仓内 mixed_tolerance_bm（ATK 26.9.8
atk/configs/mixed_tolerance_benchmark_config.py，V1 配置）：
  attn_out（BF16）：rtol=1.56e-2, atol=1.56e-2, matched_ratio>=0.99,
                    max_abs_error<=1e0 或 <=32*ULP；
  final_state（FP32）：rtol=9.77e-4, atol=1.53e-5, matched_ratio>=0.99,
                    max_abs_error<=1e-2 或 <=32*ULP。

覆盖（手册 §3.3，两条实现路径各一档）：
- T=512：work_items = HV*ceil(T/64) = 512 < 4096 → 命中**融合** kernel
  （aclnnChunkKdaFwd，kernel 名 chunk_kda_fwd）；
- T=32768：work_items = 32768 >= 4096 → 命中 **V2 三算子组合**
  （aclnnChunkKdaFwdV2：ChunkKdaFwdPrepare → ChunkFwdH → ChunkKdaFwdFinalize）。
路径判据出处：fla_npu/ops/ascendc/_aclnn_ctypes.py
_CHUNK_KDA_FWD_V2_MIN_WORK_ITEMS = 4096（GLM 契约下 force_v2=False：
q/k 由调用方预归一化、beta 预 sigmoid、use_exp2 默认 True）。

用法：python3 gate/glm_accuracy/test_chunk_kda_fwd.py [--device 2]
退出码非零即存在 FAIL。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.inputs import CHUNK_KDA_KWARGS, CHUNK_SIZE, build_chunk_kda_fwd
from common.tolerance import mixed_tolerance_check

_RCP_LN2 = 1.4426950408889634


def _stable_causal_scores(q, k, g, scale, operand_dtype=torch.bfloat16):
    """逐行复刻 executor_chunk_kda_fwd._stable_causal_scores（fp64 计算）。

    q/k/g：[HV, len, K]；返回 (qk*scale, kk)，因果下三角保留。
    operand_dtype：打分因子先量化到该 dtype（复刻 kernel 中间精度），
    与仓内 CPU golden 的 quantize_intermediate 口径一致。
    """
    head_num, length, _ = q.shape
    qk = torch.zeros((head_num, length, length), dtype=q.dtype, device=q.device)
    kk = torch.zeros_like(qk)
    column_ids = torch.arange(length, device=q.device)

    def quantize(t):
        return t.to(operand_dtype).to(q.dtype) if operand_dtype is not None else t

    for row_start in range(0, length, 16):
        row_end = min(row_start + 16, length)
        shift = g[:, row_end - 1:row_end]
        left_factor = torch.exp2(g[:, row_start:row_end] - shift)
        right_factor = torch.exp2(shift - g[:, :row_end])
        right = quantize(k[:, :row_end] * right_factor)
        q_left = quantize(q[:, row_start:row_end] * left_factor)
        k_left = quantize(k[:, row_start:row_end] * left_factor)
        q_scores = torch.bmm(q_left, right.transpose(1, 2)).mul(float(scale))
        k_scores = torch.bmm(k_left, right.transpose(1, 2))
        causal = column_ids[:row_end].unsqueeze(0) <= column_ids[row_start:row_end].unsqueeze(1)
        qk[:, row_start:row_end, :row_end] = q_scores.masked_fill(~causal, 0.0)
        kk[:, row_start:row_end, :row_end] = k_scores.masked_fill(~causal, 0.0)
    return qk, kk


def chunk_kda_golden(q, k, v, g_raw, beta, a_log, dt_bias, scale,
                     chunk_size=CHUNK_SIZE, lower_bound=-5.0,
                     compute_dtype=torch.float64):
    """CPU FP64 流式 golden。输入为算子最终入参（q/k 已 L2 归一化、beta 已
    sigmoid），g_raw 为 raw gate（use_gate_in_kernel + safe_gate 在 golden 内
    复现）。返回 (attn_out [1,T,HV,V] fp64, final_state [1,HV,V,K] v-first fp64)。

    中间量按仓内 CPU golden（_torch_fp64_golden → _reference_model_parallel）
    的 quantize_intermediate 口径量化到 BF16：打分因子、inverse、qk、
    k*beta*exp_g、v*beta、w、u、qg、kg、previous、v_new 均先落 BF16 再参与
    fp64 累加——这与 kernel 的中间精度一致，是 final_state 能过 FP32 档容差
    的前提（纯 fp64 递推会高估 golden 精度）。
    """
    cd = compute_dtype

    def quantize(t):
        return t.to(torch.bfloat16).to(cd)

    q64 = q.to(cd)[0]   # [T, H, K]
    k64 = k.to(cd)[0]
    v64 = v.to(cd)[0]   # [T, HV, V]
    g64 = g_raw.to(cd)[0]
    beta64 = beta.to(cd)[0]  # [T, HV]
    a64 = a_log.to(cd)
    dt64 = dt_bias.to(cd)

    total_t, hv, k_dim = v64.shape[0], v64.shape[1], q64.shape[-1]
    v_dim = v64.shape[-1]

    # use_gate_in_kernel + safe_gate（与 executor _gate_cumsum 同式）
    eig = torch.exp(a64).reshape(1, hv, 1)
    raw = g64 + dt64.reshape(hv, k_dim).unsqueeze(0)
    gate = lower_bound * torch.sigmoid(eig * raw)  # [T, HV, K]

    state = torch.zeros((hv, k_dim, v_dim), dtype=cd)  # K-first 内部表示
    out = torch.zeros((total_t, hv, v_dim), dtype=cd)
    eye_cache: dict[int, torch.Tensor] = {}

    for start in range(0, total_t, chunk_size):
        end = min(start + chunk_size, total_t)
        length = end - start
        gk = torch.cumsum(gate[start:end], dim=0) * _RCP_LN2  # [len, HV, K]，log2 域

        q_block = q64[start:end].permute(1, 0, 2).contiguous()   # [HV, len, K]
        k_block = k64[start:end].permute(1, 0, 2).contiguous()
        v_block = v64[start:end].permute(1, 0, 2).contiguous()   # [HV, len, V]
        beta_block = beta64[start:end].transpose(0, 1).contiguous()  # [HV, len]
        g_block = gk.permute(1, 0, 2).contiguous()               # [HV, len, K]

        exp_g = torch.exp2(g_block)
        qk, kk = _stable_causal_scores(q_block, k_block, g_block, scale)
        strict = torch.ones((length, length), dtype=torch.bool).tril(-1)
        lhs = kk.mul(beta_block.unsqueeze(-1)).masked_fill(~strict, 0.0)
        eye = eye_cache.get(length)
        if eye is None:
            eye = torch.eye(length, dtype=cd)
            eye_cache[length] = eye
        inverse = quantize(torch.linalg.solve_triangular(
            lhs + eye, eye.expand(hv, -1, -1), upper=False))
        qk = quantize(qk)

        w_block = quantize(torch.bmm(inverse, quantize(k_block * beta_block.unsqueeze(-1) * exp_g)))
        u_block = quantize(torch.bmm(inverse, quantize(v_block * beta_block.unsqueeze(-1))))
        last_g = g_block[:, -1]
        kg_block = quantize(k_block * torch.exp2(last_g.unsqueeze(1) - g_block))
        previous = state
        previous_typed = quantize(previous)
        v_new_block = quantize(u_block - torch.bmm(w_block, previous_typed))
        state = (torch.exp2(last_g).unsqueeze(-1) * previous
                 + torch.bmm(kg_block.transpose(1, 2), v_new_block))
        out_block = (torch.bmm(quantize(q_block * exp_g), previous_typed) * float(scale)
                     + torch.bmm(qk, v_new_block))
        out[start:end] = out_block.permute(1, 0, 2)

    final_state = state.transpose(-1, -2).unsqueeze(0)  # v-first [1, HV, V, K]
    return out.unsqueeze(0), final_state


def run_case(t: int, device: str) -> bool:
    from fla_npu.ops.ascendc import chunk_kda_fwd

    tensors, spec = build_chunk_kda_fwd(t)
    path = spec["path"]
    name = f"chunk_kda_fwd t={t} path={path}"

    golden_out, golden_state = chunk_kda_golden(
        tensors["q"], tensors["k"], tensors["v"], tensors["g"], tensors["beta"],
        tensors["A_log"], tensors["dt_bias"], scale=128 ** -0.5)

    result = chunk_kda_fwd(
        tensors["q"].to(device), tensors["k"].to(device), tensors["v"].to(device),
        tensors["g"].to(device), tensors["beta"].to(device),
        128 ** -0.5, CHUNK_SIZE,
        cu_seqlens=spec["cu_seqlens"],
        A_log=tensors["A_log"].to(device),
        dt_bias=tensors["dt_bias"].to(device),
        **CHUNK_KDA_KWARGS,
    )
    torch.npu.synchronize()
    out, final_state = result[0], result[1]

    ok_out, d_out = mixed_tolerance_check(out, golden_out, torch.bfloat16)
    ok_state, d_state = mixed_tolerance_check(final_state, golden_state, torch.float32)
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

    # T=512 → 融合路径；T=32768 → V2 三算子组合（见文件头注释）
    results = [run_case(512, device), run_case(32768, device)]
    passed = sum(results)
    print(f"test_chunk_kda_fwd: {passed}/{len(results)} PASS")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
