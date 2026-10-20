"""bench_causal_conv1d_fn.py — 手册附录 B 骨架套到 causal_conv1d_fn（prefill）。

单次进程只跑一个 case：
  python3 gate/glm_perf/bench_causal_conv1d_fn.py --case conv_fn_t1024_init_f --repeats 30

调用契约照抄手册 §3.4（x [T, 24576] BF16，has_initial_state 两档）。
FN 原地写回 conv_state——性能测量无影响；指纹走 --dump-fingerprint
（重建输入跑一次）。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.bench_driver import run
from common.inputs import build_causal_conv1d_fn


def build(params):
    return build_causal_conv1d_fn(params["t"], params["channels"],
                                  params["has_initial_state"])


def call(tensors):
    from fla_npu.ops.ascendc import causal_conv1d_fn

    y = causal_conv1d_fn(
        tensors["x"], tensors["weight"], None,
        conv_states=tensors["conv_state"],
        query_start_loc=tensors["query_start_loc"],
        cache_indices=tensors["cache_indices"],
        has_initial_state=tensors["has_initial_state"],
        activation="silu",
    )
    return {"y": y, "conv_state": tensors["conv_state"]}


if __name__ == "__main__":
    sys.exit(run("causal_conv1d_fn", build, call))
