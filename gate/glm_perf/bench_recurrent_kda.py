"""bench_recurrent_kda.py — 手册附录 B 骨架补全（decode/MTP 全矩阵）。

单次进程只跑一个 case（msopprof 以进程为单位采集）：
  python3 gate/glm_perf/bench_recurrent_kda.py --case rkda_decode_n32_t1 --repeats 30

调用契约逐字照抄手册 §3.1；输入构造见 gate/common/inputs.py（种子 20260817）。
inplace_final_state=True 每轮迭代持续改写 state pool——性能测量无影响
（手册附录 B），精度/指纹路径走 --dump-fingerprint（重建输入跑一次）。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.bench_driver import run
from common.inputs import RECURRENT_KWARGS, build_recurrent_kda


def build(params):
    return build_recurrent_kda(params["n"], params["t"], params.get("accepted", "none"))


def call(tensors):
    from fla_npu.ops.ascendc import recurrent_kda

    out, _ = recurrent_kda(
        tensors["q"], tensors["k"], tensors["v"], tensors["g"], tensors["beta"],
        tensors["state_pool"],
        cu_seqlens=tensors["cu_seqlens"],
        ssm_state_indices=tensors["state_indices"],
        A_log=tensors["A_log"], dt_bias=tensors["dt_bias"],
        num_accepted_tokens=tensors["num_accepted"],
        **RECURRENT_KWARGS,
    )
    return {"out": out, "state_pool": tensors["state_pool"]}


if __name__ == "__main__":
    sys.exit(run("recurrent_kda", build, call))
