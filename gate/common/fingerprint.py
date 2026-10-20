"""输出指纹：shape/dtype/mean/std/max/min + 抽样 32 元素 exact 值，存/比对 npz。

用途（手册 §4.1.2 / §5.3）：回归时快速发现输出语义被改。shape/dtype/布局
（由抽样位置固定体现）不得变化；数值允许在 mixed_tolerance_bm 容差内波动。

抽样位置固定为 flatten 后均匀等距的 32 个下标，exact 值以 fp64 落盘
（bf16/fp32 的值可精确表示）。统计量（mean/std/max/min）在 fp32 域计算。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

SAMPLE_COUNT = 32

# 数值指纹比对容差：对齐仓内 mixed_tolerance_bm 的 BF16 档（见 README）；
# 指纹只用于回归预警，不替代精度门槛。
FP_RTOL = 1.56e-2
FP_ATOL = 1.56e-2


def fingerprint_tensor(t: torch.Tensor) -> dict[str, Any]:
    """单个张量的指纹。布局敏感：抽样基于 flatten 下标，转置/换布局会变值。"""
    flat32 = t.detach().to(torch.float32).cpu().reshape(-1)
    numel = flat32.numel()
    if numel == 0:
        raise ValueError("fingerprint does not support empty tensors")
    idx = np.linspace(0, numel - 1, SAMPLE_COUNT).astype(np.int64)
    return {
        "shape": np.asarray(t.shape, dtype=np.int64),
        "dtype": np.asarray(str(t.dtype).replace("torch.", "")),
        "mean": np.asarray(flat32.mean().item(), dtype=np.float64),
        "std": np.asarray(flat32.std(unbiased=False).item(), dtype=np.float64),
        "max": np.asarray(flat32.max().item(), dtype=np.float64),
        "min": np.asarray(flat32.min().item(), dtype=np.float64),
        "sample_idx": idx,
        "sample_val": flat32.numpy()[idx].astype(np.float64),
    }


def fingerprint(outputs: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
    """多个输出 → 扁平 npz 键值（<name>__<field>）。"""
    packed: dict[str, np.ndarray] = {}
    for name, tensor in outputs.items():
        if not isinstance(tensor, torch.Tensor):
            continue
        for field, value in fingerprint_tensor(tensor).items():
            packed[f"{name}__{field}"] = value
    return packed


def save_fingerprint(path: str, outputs: dict[str, torch.Tensor]) -> None:
    np.savez(path, **fingerprint(outputs))


def compare_fingerprint(reference: str, outputs: dict[str, torch.Tensor],
                        rtol: float = FP_RTOL, atol: float = FP_ATOL):
    """与已存 npz 比对。返回 (ok, report_lines)。

    shape/dtype/抽样下标必须逐位一致；统计量与抽样值在容差内放行。
    """
    ref = dict(np.load(reference, allow_pickle=False))
    cur = fingerprint(outputs)
    ok = True
    lines: list[str] = []
    names = sorted({key.rsplit("__", 1)[0] for key in ref})
    for name in names:
        prefix = f"{name}__"
        if prefix + "shape" not in cur:
            ok = False
            lines.append(f"[FAIL] {name}: missing in current outputs")
            continue
        shape_same = np.array_equal(ref[prefix + "shape"], cur[prefix + "shape"])
        dtype_same = str(ref[prefix + "dtype"]) == str(cur[prefix + "dtype"])
        idx_same = np.array_equal(ref[prefix + "sample_idx"], cur[prefix + "sample_idx"])
        if not (shape_same and dtype_same and idx_same):
            ok = False
            lines.append(
                f"[FAIL] {name}: shape/dtype/layout changed "
                f"(shape {ref[prefix+'shape'].tolist()} vs {cur[prefix+'shape'].tolist()}, "
                f"dtype {ref[prefix+'dtype']} vs {cur[prefix+'dtype']})")
            continue
        worst = 0.0
        for field in ("mean", "std", "max", "min", "sample_val"):
            r = np.asarray(ref[prefix + field], dtype=np.float64)
            c = np.asarray(cur[prefix + field], dtype=np.float64)
            diff = np.abs(r - c)
            limit = atol + rtol * np.abs(r)
            ratio = float(np.max(diff / np.maximum(limit, 1e-30)))
            worst = max(worst, ratio)
            if ratio > 1.0:
                ok = False
                lines.append(
                    f"[FAIL] {name}.{field}: max diff/limit = {ratio:.4g} "
                    f"(rtol={rtol}, atol={atol})")
        if worst <= 1.0:
            lines.append(f"[OK] {name}: fingerprint within tolerance (worst {worst:.4g})")
    extra = sorted({key.rsplit("__", 1)[0] for key in cur} - set(names))
    for name in extra:
        ok = False
        lines.append(f"[FAIL] {name}: unexpected extra output")
    return ok, lines
