"""bench_chunk_kda_fwd.py — 手册附录 B 骨架套到 chunk_kda_fwd（prefill）。

单次进程只跑一个 case：
  python3 gate/glm_perf/bench_chunk_kda_fwd.py --case chunk_kda_t4096 --repeats 30

调用契约照抄手册 §3.3（q/k 已由 inputs.py 过 L2 归一化、beta 已预 sigmoid，
与生产 run_chunk_kda 一致）。路径分发由算子按 work_items=HV*ceil(T/64)
自取（阈值 4096）：T∈{512,1024,2048} 融合，T>=4096 V2 三算子组合。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.bench_driver import run
from common.inputs import CHUNK_KDA_KWARGS, CHUNK_SIZE, build_chunk_kda_fwd


def build(params):
    return build_chunk_kda_fwd(params["t"])


def call(tensors):
    from fla_npu.ops.ascendc import chunk_kda_fwd

    result = chunk_kda_fwd(
        tensors["q"], tensors["k"], tensors["v"], tensors["g"], tensors["beta"],
        128 ** -0.5, CHUNK_SIZE,
        cu_seqlens=[0, tensors["q"].shape[1]],
        A_log=tensors["A_log"], dt_bias=tensors["dt_bias"],
        **CHUNK_KDA_KWARGS,
    )
    return {"out": result[0], "final_state": result[1]}


if __name__ == "__main__":
    sys.exit(run("chunk_kda_fwd", build, call))
