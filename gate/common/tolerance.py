"""mixed_tolerance_bm 精度判定的本地复刻（禁止放宽）。

数值出处：ATK 26.9.8 源码
  atk/configs/mixed_tolerance_benchmark_config.py  MixedToleranceBenchmarkConfig
  atk/tasks/post_process/mixed_tolerance_benchmark_compare.py
    @ACCURACY_REGISTRY.register("mixed_tolerance_bm")
仓内 tests/atk/*/atk_*.json 的 standard.acc=mixed_tolerance_bm 即引用该标准。

判定规则（与 ATK 比较器逐条对应，golden 为 remote、DUT 为 local）：
1. golden 含 NaN/Inf → 直接 PASS 由 ATK 判 valid；本实现要求 golden 必须有限
   （我们的 golden 是 CPU FP64 参考，出现非有限即输入构造错误）。
2. DUT 含 NaN/Inf → FAIL。
3. matched_ratio = mean(isclose(dut, golden, rtol, atol)) >= 0.99。
4. 逐元素 abs_error <= max_abs_error_limit 或 <= 32 * ULP(golden)，
   ULP 在标准 dtype（DUT 输出 dtype）上向 +inf 取 nextafter 间距。
两者同时满足才 PASS。

各 dtype 阈值（V1 配置，即 mixed_tolerance_bm 注册名指向的类）：
  bf16: rtol=1.56e-2  atol=1.56e-2  matched_ratio>=0.99  max_abs<=1e0
  fp16: rtol=1.95e-3  atol=1.95e-3  matched_ratio>=0.99  max_abs<=1e-1
  fp32: rtol=9.77e-4  atol=1.53e-5  matched_ratio>=0.99  max_abs<=1e-2
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

REQUIRED_MATCHED_RATIO = 0.99
MAX_ULP_MULTIPLE = 32


@dataclass(frozen=True)
class MixedToleranceThreshold:
    rtol: float
    atol: float
    required_matched_ratio: float
    max_abs_error_limit: float
    max_ulp_multiple: int = MAX_ULP_MULTIPLE


# 与 ATK MixedToleranceBenchmarkConfig 逐字一致，禁止放宽。
MIXED_TOLERANCE_BM = {
    torch.bfloat16: MixedToleranceThreshold(1.56e-2, 1.56e-2, 0.99, 1e0),
    torch.float16: MixedToleranceThreshold(1.95e-3, 1.95e-3, 0.99, 1e-1),
    torch.float32: MixedToleranceThreshold(9.77e-4, 1.53e-5, 0.99, 1e-2),
}


def _ulp_spacing_towards_positive_inf(golden: torch.Tensor,
                                      ulp_dtype: torch.dtype) -> torch.Tensor:
    """ATK compute_spacing_towards_positive_inf 的等价实现。"""
    spacing_input = golden.to(dtype=ulp_dtype)
    spacing = torch.nextafter(spacing_input, torch.full_like(spacing_input, torch.inf))
    return (spacing - spacing_input).to(torch.float32)


def mixed_tolerance_check(dut: torch.Tensor, golden: torch.Tensor,
                          standard_dtype: torch.dtype | None = None):
    """按 mixed_tolerance_bm 比较 DUT 与 golden。

    dut：NPU 输出（保持原 dtype）；golden：CPU 高精度参考（fp64/fp32）。
    standard_dtype：容差档，默认取 DUT dtype（与 ATK resolve_standard_dtype
    的 original_dtype 路径一致）。返回 (ok, detail_str)。
    """
    if standard_dtype is None:
        standard_dtype = dut.dtype
    threshold = MIXED_TOLERANCE_BM.get(standard_dtype)
    if threshold is None:
        raise ValueError(f"no mixed_tolerance_bm threshold for {standard_dtype}")

    golden32 = golden.detach().to(torch.float32).cpu()
    dut32 = dut.detach().to(torch.float32).cpu()
    if dut32.shape != golden32.shape:
        return False, f"shape mismatch: dut {tuple(dut32.shape)} vs golden {tuple(golden32.shape)}"

    if not torch.isfinite(golden32).all().item():
        return False, "golden contains NaN/Inf (input construction bug)"
    if not torch.isfinite(dut32).all().item():
        return False, "dut contains NaN/Inf"

    close = torch.isclose(dut32, golden32, rtol=threshold.rtol, atol=threshold.atol)
    matched_ratio = close.to(torch.float32).mean().item()

    abs_error = torch.abs(dut32 - golden32)
    ulp_dtype = standard_dtype
    spacing = _ulp_spacing_towards_positive_inf(golden32, ulp_dtype)
    abs_mask = (abs_error <= threshold.max_abs_error_limit) | (
        abs_error <= threshold.max_ulp_multiple * spacing)
    abs_fail = int((~abs_mask).sum().item())

    ok = matched_ratio >= threshold.required_matched_ratio and abs_fail == 0
    detail = (
        f"dtype={standard_dtype}, matched_ratio={matched_ratio:.6f} "
        f"(>= {threshold.required_matched_ratio}), "
        f"max_abs_error={abs_error.max().item():.6g} "
        f"(limit {threshold.max_abs_error_limit:g} or {threshold.max_ulp_multiple}*ULP), "
        f"abs_fail_count={abs_fail}, rtol={threshold.rtol}, atol={threshold.atol}")
    return ok, detail
