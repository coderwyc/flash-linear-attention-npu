"""gate/glm_determinism — 手册 §5.3 确定性门槛（自建 binary equal）。

同一 case 重复 --loops 次（默认 100）：每轮从 CPU 主副本重新拷贝输入
（inplace 类算子每轮拿到逐位相同的输入），全部输出与第 0 轮做逐位比对
（NaN 掩码不一致直接判负，语义同 ATK compare_torch_data）。

用法：
    python3 gate/glm_determinism/determinism_check.py --case rkda_decode_n8_t1 \
        --loops 100 --device 2

退出码非零 = 确定性失败；失败时打印首现分歧的轮次、张量名、最大绝对差。
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "glm_perf"))

from common.bench_driver import load_case

BENCH = {
    "recurrent_kda": "bench_recurrent_kda",
    "causal_conv1d_update": "bench_causal_conv1d_update",
    "causal_conv1d_fn": "bench_causal_conv1d_fn",
    "chunk_kda_fwd": "bench_chunk_kda_fwd",
}


def _bitwise_compare(base: torch.Tensor, cur: torch.Tensor):
    """返回 (equal, max_abs_diff, diff_count)；NaN 掩码不一致时 diff_count=-2。"""
    b = base.cpu()
    c = cur.cpu()
    if b.shape != c.shape or b.dtype != c.dtype:
        return False, float("inf"), -1
    nb = torch.isnan(b)
    if not torch.equal(nb, torch.isnan(c)):
        return False, float("nan"), -2
    mask = ~nb
    if torch.equal(b[mask], c[mask]):
        return True, 0.0, 0
    diff = (b[mask].double() - c[mask].double()).abs()
    return False, diff.max().item(), int((diff > 0).sum().item())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True, help="cases.json 中的 case id")
    ap.add_argument("--loops", type=int, default=100)
    ap.add_argument("--device", type=int, default=2)
    args = ap.parse_args()

    case = load_case(args.case)
    mod = importlib.import_module(BENCH[case["op"]])
    master, _spec = mod.build(case["params"])

    import torch_npu  # noqa: F401
    torch.npu.set_device(args.device)
    device = f"npu:{args.device}"

    base_out = None
    for loop in range(args.loops):
        live = {k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                for k, v in master.items()}
        outs = mod.call(live)
        torch.npu.synchronize()
        if loop == 0:
            base_out = {k: v.detach().clone() for k, v in outs.items()}
            continue
        bad = []
        for name, cur in outs.items():
            eq, maxdiff, cnt = _bitwise_compare(base_out[name], cur)
            if not eq:
                bad.append(f"{name}(max_abs_diff={maxdiff:.6g}, diff_count={cnt})")
        if bad:
            print(f"[FAIL] case={args.case} loop={loop} vs 0: {'; '.join(bad)}")
            return 1
    print(f"[PASS] case={args.case} {args.loops} loops bitwise identical "
          f"({', '.join(base_out)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
