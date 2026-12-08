"""glm_perf bench 脚本的公共驱动（手册附录 B 骨架的参数解析与流程）。

每个 bench 脚本单次进程只跑一个 case（msopprof 以进程为单位采集）：
  --case <id>        从 gate/glm_perf/cases.json 取参（必传）
  --repeats N        算子调用次数，默认 30（warm-up/launch-count 由 msopprof 控制）
  --device N         NPU 设备号，默认 2
  --dump-fingerprint [PATH]  重建输入跑一次前向，存 output_fingerprint.npz
  --dump-spec [PATH]         只构造输入并 dump inputs_spec.json（不碰 NPU）

性能循环体只做算子调用：循环前一次 sync，循环中不 sync 不打印，循环尾一次 sync。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

CASES_JSON = Path(__file__).resolve().parents[1] / "glm_perf" / "cases.json"


def load_case(case_id: str) -> dict:
    doc = json.loads(CASES_JSON.read_text())
    for case in doc["cases"]:
        if case["id"] == case_id:
            return case
    known = [case["id"] for case in doc["cases"]]
    raise KeyError(f"unknown case id {case_id!r}; known: {known}")


def parse_args(op: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog=f"bench_{op}.py")
    parser.add_argument("--case", required=True, help="cases.json 中的 case id")
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--device", type=int, default=2)
    parser.add_argument("--dump-fingerprint", nargs="?", const="output_fingerprint.npz",
                        default=None, help="跑一次前向并存指纹 npz（默认 ./output_fingerprint.npz）")
    parser.add_argument("--dump-spec", nargs="?", const="inputs_spec.json",
                        default=None, help="只 dump 输入规格 json（默认 ./inputs_spec.json）")
    return parser.parse_args()


def run(op: str, build, call) -> int:
    """build(params) -> (tensors_cpu, spec)；call(tensors_on_device) -> outputs dict。"""
    args = parse_args(op)
    case = load_case(args.case)
    if case["op"] != op:
        raise ValueError(f"case {case['id']} 属于 {case['op']}，不能用 bench_{op}.py 跑")

    tensors, spec = build(case["params"])
    spec["case_id"] = case["id"]
    spec["path"] = case["path"]
    spec["kernel_names"] = case["kernel_names"]

    if args.dump_spec:
        Path(args.dump_spec).write_text(json.dumps(spec, ensure_ascii=False, indent=2))
        print(f"inputs spec written: {args.dump_spec}")
        return 0

    import torch_npu  # noqa: F401
    torch.npu.set_device(args.device)
    device = f"npu:{args.device}"

    if args.dump_fingerprint:
        from common.fingerprint import save_fingerprint
        fresh = {name: (t.to(device) if isinstance(t, torch.Tensor) else t)
                 for name, t in tensors.items()}
        outputs = call(fresh)
        torch.npu.synchronize()
        save_fingerprint(args.dump_fingerprint, outputs)
        print(f"fingerprint written: {args.dump_fingerprint} "
                  f"({', '.join(outputs)})")
        return 0

    live = {name: (t.to(device) if isinstance(t, torch.Tensor) else t)
            for name, t in tensors.items()}
    torch.npu.synchronize()
    for _ in range(args.repeats):
        call(live)
    torch.npu.synchronize()
    return 0
