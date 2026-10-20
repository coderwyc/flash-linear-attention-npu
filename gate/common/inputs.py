"""4 个 KDA 算子的固定种子输入构造（单一事实来源）。

glm_perf / glm_accuracy / 指纹 dump 三处全部从这里取输入，保证 shape、dtype、
调用参数、随机种子完全一致。所有张量先在 CPU 上用固定种子生成（量化到存储
dtype），再搬到 NPU；同一 case 多次构造结果逐位一致。

种子全程固定 SEED=20260817（手册 §4.1），不得更换。

shape 契约逐字照抄手册 §3（KDA单卡算子自优化操作手册）：
- GLM：B=1，H=HV=64，K=V=128；q/k/v BF16，raw_gate FP32，beta 见下。
- recurrent_kda：state_pool [capacity, 64, 128, 128] FP32（V-first）；
  beta [1, N*T, 64] BF16 raw（use_beta_sigmoid_in_kernel=True）。
- chunk_kda_fwd：q/k 先过 L2 归一化、beta 预先 sigmoid（生产在框架侧做，
  手册 §3.3 注释），beta 为 FP32。
- causal_conv1d：x [tokens, C] BF16，weight [4, C] BF16，
  conv_state [capacity, state_len, C] BF16。decode state_len = W-1 = 3；
  MTP（带 num_accepted_tokens）state_len = (W-1) + T —— 生产分配方式
  （vllm_ascend/models/glm5next/kda.py 注释：conv_state 宽度包含 num_spec），
  且 kernel 的 speculative 写回要求 state_len >= (W-2) + T，否则 aclnn 561002。
- conv cache 索引从 1 开始：高层接口默认 null_block_id=0，第 0 行是保留的
  空状态块，kernel 对指向行 0 的序列整段跳过（文档："nullBlockId 非负时跳过
  保留 null 状态块"），因此 capacity = N+1、indices = 1..N。
"""

from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn.functional as F

SEED = 20260817

# GLM-5.3-Flash 固定维度
H = 64
HV = 64
K = 128
V = 128
SCALE = K ** -0.5
CHUNK_SIZE = 64

CONV_WIDTH = 4
CONV_STATE_LEN = CONV_WIDTH - 1  # decode 档：3
CONV_CHANNELS = 24576            # 生产 qkv 合并通道维（单卡全量）
CONV_CHANNELS_TP8 = 3072         # 线上 TP8 等效

# 生产调用参数（手册 §3，与 vllm-ascend vllm_ascend/ops/kda.py 核对一致）
RECURRENT_KWARGS = dict(
    layout="BSND",
    scale=SCALE,
    output_final_state=False,
    inplace_final_state=True,
    use_qk_l2norm_in_kernel=True,
    use_gate_in_kernel=True,
    use_beta_sigmoid_in_kernel=True,
    allow_neg_eigval=False,
    safe_gate=True,
    lower_bound=-5.0,
    state_v_first=True,
)

CHUNK_KDA_KWARGS = dict(
    layout="BSND",
    initial_state=None,
    output_final_state=True,
    chunk_indices=None,
    safe_gate=True,
    lower_bound=-5.0,
    use_gate_in_kernel=True,
    disable_recompute=False,
    return_intermediate_states=False,
    state_v_first=True,
)


def _gen(seed: int = SEED) -> torch.Generator:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    return gen


def _randn(gen: torch.Generator, shape, dtype: torch.dtype) -> torch.Tensor:
    """CPU 确定性正态输入：fp32 采样后量化到存储 dtype（先量化再搬运）。"""
    return torch.randn(tuple(int(x) for x in shape), generator=gen, dtype=torch.float32).to(dtype)


def _rand(gen: torch.Generator, shape, low: float, high: float,
          dtype: torch.dtype = torch.float32) -> torch.Tensor:
    data = torch.rand(tuple(int(x) for x in shape), generator=gen, dtype=torch.float32)
    return data.mul(high - low).add(low).to(dtype)


def _accepted_tokens(gen: torch.Generator, n: int, t: int, mode: str) -> Optional[list[int]]:
    """num_accepted_tokens：full=全收（全 T）；partial=确定性部分收，取值 [1, T-1]。"""
    if mode == "none":
        return None
    if mode == "full":
        return [t] * n
    if mode == "partial":
        return [1 + (i % (t - 1)) for i in range(n)]
    raise ValueError(f"unknown accepted mode: {mode}")


def _gate_params(gen: torch.Generator, device) -> tuple[torch.Tensor, torch.Tensor]:
    """A_log [HV] FP32 / dt_bias [HV*K] FP32，值域同仓内 ATK 生成器。"""
    a_log = _rand(gen, (HV,), -6.0, -2.0).to(device)
    dt_bias = _rand(gen, (HV * K,), -2.0, 2.0).to(device)
    return a_log, dt_bias


def build_recurrent_kda(n: int, t: int, accepted: str = "none",
                        device: Optional[str] = None, seed: int = SEED):
    """recurrent_kda 输入（手册 §3.1 + 附录 B 骨架）。

    decode：accepted="none"，ssm_state_indices 为一维 packed [N]（total_tokens=N）；
    MTP：accepted="full"/"partial"，ssm_state_indices 为二维 speculative [N, T]，
    state pool 容量 N*T（每条序列每个候选 token 一个槽位，与生产一致）。

    返回 (tensors, spec)；tensors 全部在 CPU（storage dtype），调用方自行 .to(device)。
    精度用例注意：inplace_final_state=True 会改写 state pool，每次运行必须重建。
    """
    gen = _gen(seed)
    q = _randn(gen, (1, n * t, H, K), torch.bfloat16)
    k = _randn(gen, (1, n * t, H, K), torch.bfloat16)
    v = _randn(gen, (1, n * t, HV, V), torch.bfloat16)
    g = _randn(gen, (1, n * t, HV, K), torch.float32)
    beta = _randn(gen, (1, n * t, HV), torch.bfloat16)
    capacity = n if accepted == "none" else n * t
    state_pool = _rand(gen, (capacity, HV, V, K), -0.02, 0.02)
    cu_seqlens = torch.arange(0, n * t + 1, t, dtype=torch.int32)
    if accepted == "none":
        state_indices = torch.arange(n, dtype=torch.int32)
    else:
        state_indices = torch.arange(n * t, dtype=torch.int32).reshape(n, t)
    acc = _accepted_tokens(gen, n, t, accepted)
    num_accepted = None if acc is None else torch.tensor(acc, dtype=torch.int32)
    a_log, dt_bias = _gate_params(gen, "cpu")

    tensors = dict(q=q, k=k, v=v, g=g, beta=beta, state_pool=state_pool,
                   cu_seqlens=cu_seqlens, state_indices=state_indices,
                   num_accepted=num_accepted, A_log=a_log, dt_bias=dt_bias)
    spec = dict(op="recurrent_kda", n=n, t=t, accepted=accepted, seed=seed,
                capacity=capacity, H=H, HV=HV, K=K, V=V,
                shapes={name: (list(t_.shape) if isinstance(t_, torch.Tensor) else None)
                        for name, t_ in tensors.items()},
                dtypes={name: (str(t_.dtype).replace("torch.", "") if isinstance(t_, torch.Tensor) else None)
                        for name, t_ in tensors.items()},
                call_kwargs={k_: (v_ if not isinstance(v_, torch.Tensor) else "tensor")
                             for k_, v_ in RECURRENT_KWARGS.items()})
    return tensors, spec


def build_causal_conv1d_update(n: int, t: int, channels: int = CONV_CHANNELS,
                               accepted: str = "none", seed: int = SEED):
    """causal_conv1d_update 输入（手册 §3.2）。

    x [N*T, C] BF16；weight [4, C] BF16；conv_state [capacity, state_len, C] BF16。
    decode：state_len = W-1 = 3；MTP：state_len = (W-1) + T（见模块头注释）。
    """
    gen = _gen(seed)
    state_len = CONV_STATE_LEN if accepted == "none" else CONV_STATE_LEN + t
    x = _randn(gen, (n * t, channels), torch.bfloat16)
    weight = _randn(gen, (CONV_WIDTH, channels), torch.bfloat16) * 0.5
    # 第 0 行为保留 null 状态块（默认 null_block_id=0，kernel 跳过），索引从 1 起
    conv_state = _randn(gen, (n + 1, state_len, channels), torch.bfloat16)
    conv_state_indices = torch.arange(1, n + 1, dtype=torch.int32)
    query_start_loc = torch.arange(0, n * t + 1, t, dtype=torch.int32)
    acc = _accepted_tokens(gen, n, t, accepted)
    num_accepted = None if acc is None else torch.tensor(acc, dtype=torch.int32)

    tensors = dict(x=x, weight=weight, conv_state=conv_state,
                   conv_state_indices=conv_state_indices,
                   query_start_loc=query_start_loc, num_accepted=num_accepted)
    spec = dict(op="causal_conv1d_update", n=n, t=t, channels=channels,
                accepted=accepted, state_len=state_len, seed=seed,
                shapes={name: (list(t_.shape) if isinstance(t_, torch.Tensor) else None)
                        for name, t_ in tensors.items()},
                dtypes={name: (str(t_.dtype).replace("torch.", "") if isinstance(t_, torch.Tensor) else None)
                        for name, t_ in tensors.items()},
                call_kwargs=dict(bias=None, activation="silu", max_query_len=t))
    return tensors, spec


def build_causal_conv1d_fn(t: int, channels: int = CONV_CHANNELS,
                           has_initial_state: bool = False, seed: int = SEED):
    """causal_conv1d_fn 输入（手册 §3.4）。

    x [T, C] BF16，单序列，conv_state [1, 3, C] BF16；has_initial_state=False 档
    仍传入全零初值行 + 显式 False 标志（与生产 initial_state_mode 张量同形）。
    """
    gen = _gen(seed)
    x = _randn(gen, (t, channels), torch.bfloat16)
    weight = _randn(gen, (CONV_WIDTH, channels), torch.bfloat16) * 0.5
    # 第 0 行为保留 null 状态块，有效序列占用第 1 行
    if has_initial_state:
        conv_state = _randn(gen, (2, CONV_STATE_LEN, channels), torch.bfloat16)
    else:
        conv_state = torch.zeros((2, CONV_STATE_LEN, channels), dtype=torch.bfloat16)
    query_start_loc = torch.tensor([0, t], dtype=torch.int32)
    cache_indices = torch.ones(1, dtype=torch.int32)
    init_flag = torch.tensor([bool(has_initial_state)], dtype=torch.bool)

    tensors = dict(x=x, weight=weight, conv_state=conv_state,
                   query_start_loc=query_start_loc, cache_indices=cache_indices,
                   has_initial_state=init_flag)
    spec = dict(op="causal_conv1d_fn", t=t, channels=channels,
                has_initial_state=bool(has_initial_state), seed=seed,
                shapes={name: list(t_.shape) for name, t_ in tensors.items()},
                dtypes={name: str(t_.dtype).replace("torch.", "") for name, t_ in tensors.items()},
                call_kwargs=dict(bias=None, activation="silu"))
    return tensors, spec


def build_chunk_kda_fwd(t: int, seed: int = SEED):
    """chunk_kda_fwd 输入（手册 §3.3）。

    q/k 先过 L2 归一化（torch 复现生产的 l2norm_fwd 预处理），beta 预先 sigmoid
    且为 FP32（生产 run_chunk_kda 传入 raw_beta.float().sigmoid()）。
    V2/融合路径由算子按 work_items=HV*ceil(T/64) 自取（阈值 4096，见
    fla_npu/ops/ascendc/_aclnn_ctypes.py 的 _CHUNK_KDA_FWD_V2_MIN_WORK_ITEMS）。
    """
    gen = _gen(seed)
    q = _randn(gen, (1, t, H, K), torch.float32)
    k = _randn(gen, (1, t, H, K), torch.float32)
    q = F.normalize(q, p=2, dim=-1).to(torch.bfloat16)
    k = F.normalize(k, p=2, dim=-1).to(torch.bfloat16)
    v = _randn(gen, (1, t, HV, V), torch.bfloat16)
    g = _randn(gen, (1, t, HV, K), torch.float32)
    beta = torch.sigmoid(_randn(gen, (1, t, HV), torch.float32))
    a_log, dt_bias = _gate_params(gen, "cpu")
    cu_seqlens = [0, t]

    tensors = dict(q=q, k=k, v=v, g=g, beta=beta, A_log=a_log, dt_bias=dt_bias)
    spec = dict(op="chunk_kda_fwd", t=t, seed=seed, B=1, H=H, HV=HV, K=K, V=V,
                chunk_size=CHUNK_SIZE, cu_seqlens=cu_seqlens,
                work_items=HV * ((t + CHUNK_SIZE - 1) // CHUNK_SIZE),
                path=("v2" if HV * ((t + CHUNK_SIZE - 1) // CHUNK_SIZE) >= 4096
                      else "fused"),
                shapes={name: list(t_.shape) for name, t_ in tensors.items()},
                dtypes={name: str(t_.dtype).replace("torch.", "") for name, t_ in tensors.items()},
                call_kwargs={k_: (v_ if not isinstance(v_, torch.Tensor) else "tensor")
                             for k_, v_ in CHUNK_KDA_KWARGS.items()})
    return tensors, spec


def to_device(tensors: dict[str, Any], device: str) -> dict[str, Any]:
    """把 CPU 输入搬到指定 NPU 设备（None 值原样保留）。"""
    return {name: (t.to(device) if isinstance(t, torch.Tensor) else t)
            for name, t in tensors.items()}
