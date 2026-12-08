"""bench_causal_conv1d_update.py — 手册附录 B 骨架套到 causal_conv1d_update。

单次进程只跑一个 case：
  python3 gate/glm_perf/bench_causal_conv1d_update.py --case conv_update_decode_n32_t1 --repeats 30

调用契约照抄手册 §3.2（x [N*T, C] BF16，weight [4, C]，conv_state
[capacity, state_len, C]），另显式传 max_query_len=T：已安装高层包装
（fla_npu/ops/ascendc/_aclnn_ctypes.py）要求 varlen update 必须给非负
max_query_len，差异已记入 gate/README.md。
每次调用原地写回 x 与 conv_state——性能测量无影响；精度/指纹走
--dump-fingerprint（重建输入跑一次）。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.bench_driver import run
from common.inputs import build_causal_conv1d_update


def build(params):
    return build_causal_conv1d_update(params["n"], params["t"], params["channels"],
                                      params.get("accepted", "none"))


def call(tensors):
    from fla_npu.ops.ascendc import causal_conv1d_update

    y = causal_conv1d_update(
        tensors["x"], tensors["conv_state"], tensors["weight"],
        bias=None, activation="silu",
        conv_state_indices=tensors["conv_state_indices"],
        num_accepted_tokens=tensors["num_accepted"],
        query_start_loc=tensors["query_start_loc"],
        max_query_len=int(tensors["query_start_loc"][1].item()),
    )
    return {"y": y, "conv_state": tensors["conv_state"]}


if __name__ == "__main__":
    sys.exit(run("causal_conv1d_update", build, call))
