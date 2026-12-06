# KDA 前向 A5（Ascend 950 / arch35）五分支优化实机验证指南

本指南用于指导在 **Ascend 950（A5 / `ascend950` / `arch35`）真机环境**下，逐一验证本轮提交的 5 个单变量性能优化分支（覆盖 Prefill `chunk_kda_fwd_prepare` 与 Decode `recurrent_kda`）。

- **基线分支**：`origin/kernel_perf_improve@1095eda8`（已含 Prepare V1→C2 直写 L1 与 FwdH V 维二分）
- **设计约定**：
  - 一方案一分支，所有分支均从 `kernel_perf_improve@1095eda8` 独立切出；
  - 全部支持**默认开启 + 环境变量设 `=0` 回退基线**（同二进制严谨 A/B/A 对比，无需两套构建）；
  - A2 / A3（`arch22`）行为零改动；
  - 4 个严格逐位一致分支 + 1 个标注“非逐位 / 需测 ATK 精度”的高收益实验分支。

> **提示**：5 个 `perf/*` 优化分支保持纯算子代码改动、不包含本文档。在真机切换分支前，先备份一份到 `/tmp/` 方便随时查阅：
> ```bash
> cp fla/ops/ascendc/kda/KDA_A5_PERF_BRANCHES_VALIDATION_GUIDE.md /tmp/kda_a5_guide.md
> ```

---

## 1. 五分支总览与验证清单

| # | 远端分支名 | Commit | 修改算子 / 阶段 | 主攻场景 | 核心优化机制 | 精度属性 | 同二进制 A/B 开关（默认 `1`） | 建议验证顺序 |
| :-: | --- | --- | --- | --- | --- | --- | --- | :-: |
| 1 | `perf/prepare-v3-4row-solve` | `45b180f3` | `chunk_kda_fwd_prepare` (V3) | Prefill **E** (V2) | `StageV3VfGrouped4`：X0/X1 32×32 下三角求逆 4 行寄存器分组，UB 源行 load **992→224**，屏障 **31→8** | 逐位一致 | `FLA_KDA_PREPARE_V3_4ROW=1/0` | 1 |
| 2 | `perf/prepare-v1-row-reuse` | `ed74bbb1` | `chunk_kda_fwd_prepare` (V1) | Prefill **E** (V2) | `StageV1VfRowReuse`：sub-chunk/row-outer 复用每行 `g`/`kHat`，load+cast **224→64 (3.5×)** | 逐位一致 | `FLA_KDA_PREPARE_V1_ROW_REUSE=1/0` | 3 |
| 3 | `perf/prepare-v0-vecbeta-regref` | `378f2860` | `chunk_kda_fwd_prepare` (V0) | Prefill **E** (V2) | `StageV0VfFast`：去循环内无效 `LocalMemBar` + 寄存器直写 `gRef`/`gLast`（省 5 次 UB 重读）+ 64-lane 向量化 `beta` sigmoid（Exp/Div **64→1**） | 逐位一致 | `FLA_KDA_PREPARE_V0_FAST=1/0` | 4 |
| 4 | `perf/rkda-kfirst-zero-copy-transpose` | `cb38380d` | `recurrent_kda` (Decode) | Decode **A/B/C/D** (`state_v_first=False`) | K-first 状态转置直通 `stateInUb`/`stateOutQueue_`：FP32 省去 `stateTransposeBuf_`（释放 512 B/v，`V=256` 时 `vStep 64→96`）与每 token 整块 `DataCopy`；FP32/BF16 均移除 `CopyOutState` 中 `SyncVToMte3`/`SyncMte3ToV`，解锁 `stateOutBufferNum=2` 真正 ping-pong 重叠 | 逐位一致 | `RKDA_KFIRST_ZERO_COPY=1/0` | 2 |
| 5 | `perf/rkda-batch-l2norm-fma` | `37befae0` | `recurrent_kda` (Decode) | Decode **A/B/C/D** | `NormalizeQKAndScale128` 零 `SyncVToS` 批量 Q/K L2Norm + 融合 `scale/norm`；`DecayMatVecReduce128Fast` / `ProcessDeltaKQReduce128Fast` 预乘 `beta*k` + 双行交错 `MulAddDst` FMA（内循环 **9→5 ops/row**） | **非逐位（须先过 ATK 精度）** | `RKDA_BATCH_L2NORM_FMA=1/0` | 5 |

### 目标模型 Case 速查

- **Prefill（V2 Prepare，BF16，K=V=128，`chunk_size=64`）**：
  - **Case E**：`T=65536, Hk=Hv=32, cu_seqlens=[0, 65536]`（`NTD`/`TND`，`work_items=32768 >= 4096`，必走 V2 `ChunkKdaFwdPrepare`）
  - **ATK Prepare 重点大 shape**（`tests/atk/chunk_kda_fwd_prepare/atk_chunk_kda_fwd_prepare_perf.json`）：
    - 位置 `7`（逻辑 ID `0063`）：`B=1, HK=96, HV=96, T=8192` dense BNSD（历史参考 2700 us）
    - 位置 `8`（逻辑 ID `0064`）：`B=1, HK=96, HV=96, T=16384` varlen BNSD（历史参考 5600 us）
- **Decode（`recurrent_kda`，BF16 Q/K/V，K=V=128，默认 `state_v_first=False` 即 K-first）**：
  - **Case A**：`B=1, T=8, Hk=8, Hv=96`, FP32 state（高并发 GVA）
  - **Case B**：`B=2, T=2, Hk=2, Hv=4`, FP32 state（中小并发）
  - **Case C**：`B=1, T=8, Hk=2, Hv=6`, **BF16** state
  - **Case D**：`B=1, T=8, Hk=1, Hv=2`, FP32 state（低并发下限）
  - **扩展 V256**：`B=1, T=8, Hk=2, Hv=6, V=256`, FP32 state（验证分支 4 的 `vStep 64→96` 与 `repeatTime 4→3`）

---

## 2. 真机环境前置检查（只需执行一次）

```bash
# 1. 激活 CANN、Python/ATK 虚拟环境（按真机实际路径替换）
source /usr/local/Ascend/ascend-toolkit/set_env.sh
# source "$ATK_ENV/bin/activate"   # 如使用独立 ATK venv

# 2. 确认芯片为 Ascend950 且目标卡独占空闲
npu-smi info
export ASCEND_RT_VISIBLE_DEVICES=0

# 3. 确认工具链与 Python 入口可用
which atk msopprof msprof
atk --version          # 需 >= 26.8.8
python3 -c "import torch, torch_npu, fla_npu; print(torch.__version__, fla_npu.__file__)"

# 4. 拉取远端全部 5 个新分支
git fetch origin
git branch -r | grep 'origin/perf/'
```

> **重要**：所有性能采数期间必须保持目标 NPU 卡独占（`npu-smi info` 无其他进程占用），避免外部负载造成时间抖动。

---

## 3. 单分支编译、安装与生效核验

每验证一个分支，按以下固定命令切换、仅编受影响的单个算子并隔离安装（**切勿跳过 MD5 与加载路径核验**，否则可能实际跑的是旧 OPP 缓存）：

```bash
# ===== 按当前待测分支设置变量 =====
# Prepare 分支（#1/#2/#3）：OP_NAME=chunk_kda_fwd_prepare
# Decode  分支（#4/#5）：   OP_NAME=recurrent_kda
BRANCH="perf/prepare-v3-4row-solve"
OP_NAME="chunk_kda_fwd_prepare"
OPP_DIR="/tmp/fla_opp_${BRANCH//\//_}"

# 1. 切换到目标分支（干净工作树）
git checkout -B "$BRANCH" "origin/$BRANCH"
git log -1 --oneline

# 2. 单算子编译 run 包（Ascend 950 / A5）
bash build.sh --soc=ascend950 --pkg --vendor_name=fla_npu --ops="$OP_NAME"

# 3. 隔离安装到独立目录并导出自定义 OPP 路径（避免污染系统默认 OPP）
RUN_PKG="$(ls -t ./build_out/fla_npu_linux-*.run | head -n 1)"
rm -rf "$OPP_DIR" && mkdir -p "$OPP_DIR"
"$RUN_PKG" --install-path="$OPP_DIR" --quiet

# 4. 校验 run 包内 libcust_opapi 与编译产物 MD5（必须全 [OK]）
python3 scripts/verify_libcust_opapi_md5.py --run-package "$RUN_PKG"

# 5. 激活本分支刚安装的 OPP（关键！后续所有精度/性能命令都在同一 shell 中执行）
source "$OPP_DIR/vendors/fla_npu_transformer/bin/set_env.bash"
echo "ASCEND_CUSTOM_OPP_PATH=$ASCEND_CUSTOM_OPP_PATH"
```

> 若系统环境中通过默认路径加载 OPP（未使用 `--install-path`），也可改用 `"$RUN_PKG" --install` 覆盖安装，但推荐用 `--install-path="$OPP_DIR"` 隔离不同分支。

---

## 4. Prepare 三个分支验证步骤（分支 1 / 2 / 3）

适用分支与环境变量对应关系：

| 分支 | `ENV_VAR` |
| --- | --- |
| `perf/prepare-v3-4row-solve` | `FLA_KDA_PREPARE_V3_4ROW` |
| `perf/prepare-v1-row-reuse` | `FLA_KDA_PREPARE_V1_ROW_REUSE` |
| `perf/prepare-v0-vecbeta-regref` | `FLA_KDA_PREPARE_V0_FAST` |

### 4.1 第 1 步：同二进制逐位一致快检（约 30 秒，强烈推荐先跑）

在同一个二进制下，把 `ENV_VAR=0`（基线）与 `ENV_VAR=1`（候选）的结果逐元素 `torch.equal` 比对，同时覆盖满块（`T=2048`）、尾块（`T=63`、`T=1`、`T=65`）、`BNSD` 与 `TND`/`NTD`、以及 `use_beta_sigmoid_in_kernel=True/False`：

```bash
export ENV_VAR=FLA_KDA_PREPARE_V3_4ROW   # 按当前分支替换

python3 - <<'PY'
import os, subprocess, sys, torch

env_var = os.environ["ENV_VAR"]
code = r'''
import os, sys, torch, torch_npu
from fla_npu.ops.ascendc import chunk_kda_fwd_prepare, chunk_kda_fwd

torch.npu.set_device("npu:0")
dev = torch.device("npu:0")

def make_case(layout, T, Hk, Hv, beta_sig, varlen):
    g_cpu = torch.Generator(device="cpu").manual_seed(20261206)
    K, V = 128, 128
    if layout == "BNSD":
        q = torch.randn(1, Hk, T, K, generator=g_cpu).to(torch.bfloat16).to(dev)
        k = torch.randn(1, Hk, T, K, generator=g_cpu).to(torch.bfloat16).to(dev)
        v = (torch.randn(1, Hv, T, V, generator=g_cpu) * 0.5).to(torch.bfloat16).to(dev)
        g = torch.randn(1, Hv, T, K, generator=g_cpu).to(torch.float32).to(dev)
        beta = torch.randn(1, Hv, T, generator=g_cpu).to(torch.bfloat16).to(dev)
    elif layout == "TND":
        q = torch.randn(T, Hk, K, generator=g_cpu).to(torch.bfloat16).to(dev)
        k = torch.randn(T, Hk, K, generator=g_cpu).to(torch.bfloat16).to(dev)
        v = (torch.randn(T, Hv, V, generator=g_cpu) * 0.5).to(torch.bfloat16).to(dev)
        g = torch.randn(T, Hv, K, generator=g_cpu).to(torch.float32).to(dev)
        beta = torch.randn(T, Hv, generator=g_cpu).to(torch.bfloat16).to(dev)
    else:  # NTD
        q = torch.randn(Hk, T, K, generator=g_cpu).to(torch.bfloat16).to(dev)
        k = torch.randn(Hk, T, K, generator=g_cpu).to(torch.bfloat16).to(dev)
        v = (torch.randn(Hv, T, V, generator=g_cpu) * 0.5).to(torch.bfloat16).to(dev)
        g = torch.randn(Hv, T, K, generator=g_cpu).to(torch.float32).to(dev)
        beta = torch.randn(Hv, T, generator=g_cpu).to(torch.bfloat16).to(dev)
    a_log = torch.empty(Hv, dtype=torch.float32).uniform_(0.0, 0.6, generator=g_cpu).to(dev)
    dt_bias = torch.empty(Hv * K, dtype=torch.float32).uniform_(-3.0, 0.0, generator=g_cpu).to(dev)
    cu = [0, T] if varlen else None
    out = chunk_kda_fwd_prepare(
        q, k, v, g, beta, K ** -0.5, 64,
        layout=layout, cu_seqlens=cu, safe_gate=True, lower_bound=-5.0,
        use_gate_in_kernel=True, A_log=a_log, dt_bias=dt_bias,
        use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=beta_sig,
        use_exp2=True, backward_mode="save",
    )
    torch.npu.synchronize()
    return [x.cpu() if x is not None else None for x in out]

cases = [
    ("BNSD", 256, 4, 4, True, False),
    ("BNSD", 63,  4, 8, True, False),
    ("BNSD", 1,   4, 4, False, False),
    ("TND",  129, 4, 4, True, True),
    ("NTD",  193, 4, 8, True, True),
]
res = {str(c): make_case(*c) for c in cases}
torch.save(res, sys.argv[1])
'''

def run_with(val, path):
    env = os.environ.copy()
    env[env_var] = str(val)
    subprocess.run([sys.executable, "-c", code, path], env=env, check=True)

run_with(0, "/tmp/prep_base.pt")
run_with(1, "/tmp/prep_opt.pt")
base = torch.load("/tmp/prep_base.pt")
opt = torch.load("/tmp/prep_opt.pt")
for k in base:
    for idx, (a, b) in enumerate(zip(base[k], opt[k])):
        if a is None and b is None:
            continue
        assert a is not None and b is not None, f"{k} slot {idx} None mismatch"
        if not torch.equal(a, b):
            diff = (a.float() - b.float()).abs().max().item()
            raise AssertionError(f"[MISMATCH] {k} slot {idx}: max_abs_diff={diff}")
    print(f"[BIT-EXACT PASS] {k}")
PY
```

### 4.2 第 2 步：ATK 官方精度与确定性回归

```bash
# 1. Prepare 单条冒烟精度（验证通路正常，单条上限 60s）
cd tests/atk/chunk_kda_fwd_prepare
atk node --backend npu --devices 0 -o ./atk_output/acc_smoke \
  node --backend cpu task \
  -c ./atk_chunk_kda_fwd_prepare.json \
  --task accuracy \
  -p ./executor_chunk_kda_fwd_prepare.py \
  -s 0 -e 5 -sp -to 60

# 2. Prepare 全量 200 条精度回归（涵盖 full/tail、GVA、3 种输出模式）
atk node --backend npu --devices 0 -o ./atk_output/acc_full \
  node --backend cpu task \
  -c ./atk_chunk_kda_fwd_prepare.json \
  --task accuracy \
  -p ./executor_chunk_kda_fwd_prepare.py \
  -s 0 -e 200 -sp -to 60

# 3. 回到仓库根目录，跑融合入口 chunk_kda_fwd 精度（验证三算子串联无回归）
cd ../../..
bash tests/atk/run_test_cpu.sh -op=chunk_kda_fwd -soc=ascend950 -npu_device_id=0 -scope=accuracy

# 4. 确定性回归（可选，正式合入前必跑）
cd tests/atk/chunk_kda_fwd_prepare
atk node --backend npu --devices 0 task \
  -c ./atk_chunk_kda_fwd_prepare_mss.json \
  --task accuracy_dc \
  -p ./executor_chunk_kda_fwd_prepare.py \
  -s 0 -e 432 -sp -to 60
cd ../../..
```

### 4.3 第 3 步：同二进制 A/B/A 性能采集

#### 方式 A：使用仓内 `msopprof` 测 ATK 大 shape（位置 7：`H96/T8192`，位置 8：`H96/T16384`）

```bash
cd tests/atk/chunk_kda_fwd_prepare
export ENV_VAR=FLA_KDA_PREPARE_V3_4ROW   # 按当前分支替换

for TAG_VAL in "A1:0" "B:1" "A2:0"; do
  TAG="${TAG_VAL%%:*}"
  VAL="${TAG_VAL##*:}"
  env ${ENV_VAR}=${VAL} msopprof \
    --application="atk node --backend npu --devices 0 task -c ./atk_chunk_kda_fwd_prepare_perf.json --task run -p ./executor_chunk_kda_fwd_prepare.py -s 7 -e 9 -sp -to 60" \
    --output="./atk_output/prof_${ENV_VAR}_${TAG}" \
    --aic-metrics=PipeUtilization \
    --launch-count=10 \
    --warm-up=5 \
    --kill=off
done
cd ../../..
```

#### 方式 B：测目标模型 **Case E**（`T=65536, Hk=Hv=32, K=V=128, TND/NTD, cu_seqlens=[0,65536]`）

使用 `torch_npu.profiler` 采集 `kernel_details.csv` 中的 `Duration(us)`（5 预热 + 10 采样），自动执行 **A1 (`=0`) → B (`=1`) → A2 (`=0`)** 并输出 Prepare kernel 与整条 V2 `chunk_kda_fwd` 汇总均值：

```bash
export ENV_VAR=FLA_KDA_PREPARE_V3_4ROW   # 按当前分支替换

python3 - <<'PY'
import csv, glob, os, shutil, statistics, subprocess, sys

env_var = os.environ["ENV_VAR"]
worker = r'''
import os, sys, torch, torch_npu
from torch_npu import profiler
from fla_npu.ops.ascendc import chunk_kda_fwd

out_dir = sys.argv[1]
layout = sys.argv[2]  # "NTD" or "TND"
torch.npu.set_device("npu:0")
dev = torch.device("npu:0")

T, H, HV, K, V = 65536, 32, 32, 128, 128
gen = torch.Generator(device="cpu").manual_seed(20261206)
if layout == "NTD":
    q = torch.randn(H, T, K, generator=gen).to(torch.bfloat16).to(dev)
    k = torch.randn(H, T, K, generator=gen).to(torch.bfloat16).to(dev)
    v = (torch.randn(HV, T, V, generator=gen) * 0.5).to(torch.bfloat16).to(dev)
    g = torch.randn(HV, T, K, generator=gen).to(torch.float32).to(dev)
    beta = torch.randn(HV, T, generator=gen).to(torch.bfloat16).to(dev)
else:  # TND (sequence-major)
    q = torch.randn(T, H, K, generator=gen).to(torch.bfloat16).to(dev)
    k = torch.randn(T, H, K, generator=gen).to(torch.bfloat16).to(dev)
    v = (torch.randn(T, HV, V, generator=gen) * 0.5).to(torch.bfloat16).to(dev)
    g = torch.randn(T, HV, K, generator=gen).to(torch.float32).to(dev)
    beta = torch.randn(T, HV, generator=gen).to(torch.bfloat16).to(dev)

a_log = torch.empty(HV, dtype=torch.float32).uniform_(0.0, 0.6, generator=gen).to(dev)
dt_bias = torch.empty(HV * K, dtype=torch.float32).uniform_(-3.0, 0.0, generator=gen).to(dev)
cu = [0, T]

def step():
    chunk_kda_fwd(
        q, k, v, g, beta, K ** -0.5, 64,
        layout=layout, cu_seqlens=cu, safe_gate=True, lower_bound=-5.0,
        use_gate_in_kernel=True, A_log=a_log, dt_bias=dt_bias,
        use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True,
        use_exp2=True, disable_recompute=False,
    )
    torch.npu.synchronize()

for _ in range(5):
    step()

os.makedirs(out_dir, exist_ok=True)
with profiler.profile(
    activities=[profiler.ProfilerActivity.NPU],
    schedule=profiler.schedule(wait=0, warmup=0, active=10, repeat=1),
    on_trace_ready=profiler.tensorboard_trace_handler(out_dir),
) as prof:
    for _ in range(10):
        step()
        prof.step()
'''

def parse_kernels(out_dir):
    csvs = glob.glob(os.path.join(out_dir, "**", "kernel_details.csv"), recursive=True)
    assert csvs, f"No kernel_details.csv under {out_dir}"
    by_name = {}
    with open(csvs[0]) as f:
        for row in csv.DictReader(f):
            name = row.get("Name") or row.get("Op Name") or "unknown"
            dur = float(row.get("Duration(us)") or row.get("Task Duration(us)") or 0.0)
            by_name.setdefault(name, []).append(dur)
    return by_name

for layout in ("NTD", "TND"):
    print(f"\n===== Case E ({layout}, T=65536, H=32, K=V=128) | {env_var} =====")
    summary = {}
    for tag, val in [("A1", "0"), ("B", "1"), ("A2", "0")]:
        out_dir = f"/tmp/prof_caseE_{layout}_{env_var}_{tag}"
        shutil.rmtree(out_dir, ignore_errors=True)
        env = os.environ.copy()
        env[env_var] = val
        subprocess.run([sys.executable, "-c", worker, out_dir, layout], env=env, check=True)
        kd = parse_kernels(out_dir)
        prep_mean = 0.0
        total_mean = 0.0
        print(f"  [{tag} {env_var}={val}]")
        for name, durs in sorted(kd.items()):
            m = statistics.mean(durs)
            sd = statistics.stdev(durs) if len(durs) > 1 else 0.0
            total_mean += m
            if "Prepare" in name or "prepare" in name:
                prep_mean += m
            print(f"    {name:48s} n={len(durs):2d} mean={m:9.2f} us  std={sd:6.2f} us")
        assert prep_mean > 0, "未命中 ChunkKdaFwdPrepare，请核对 V2 路由条件！"
        summary[tag] = (prep_mean, total_mean)
    a_prep = 0.5 * (summary["A1"][0] + summary["A2"][0])
    b_prep = summary["B"][0]
    drift = abs(summary["A1"][0] - summary["A2"][0]) / a_prep * 100
    print(f"  => Prepare: Base={a_prep:.2f} us, Opt={b_prep:.2f} us, Speedup={a_prep/b_prep:.4f}x (drift={drift:.2f}%)")
    a_tot = 0.5 * (summary["A1"][1] + summary["A2"][1])
    b_tot = summary["B"][1]
    print(f"  => Total  : Base={a_tot:.2f} us, Opt={b_tot:.2f} us, Speedup={a_tot/b_tot:.4f}x")
PY
```

---

## 5. `recurrent_kda` 两个分支验证步骤（分支 4 / 5）

适用分支与环境变量对应关系：

| 分支 | `ENV_VAR` | 精度要求 |
| --- | --- | --- |
| `perf/rkda-kfirst-zero-copy-transpose` | `RKDA_KFIRST_ZERO_COPY` | 逐位一致（`max_abs_err == 0`） |
| `perf/rkda-batch-l2norm-fma` | `RKDA_BATCH_L2NORM_FMA` | **非逐位**：先过本节精度脚本 + ATK 全量 `mixed_tolerance_bm` |

> **关键提醒**：仓库内默认的 `tests/atk/recurrent_kda/atk_recurrent_kda_perf.json` 目前只有 `B=2, T=2, HV=4, state_v_first=true` 一条用例，**不会覆盖 K-first（`state_v_first=False`）的 Case A/B/C/D**。因此测分支 4/5 务必跑下面提供的全 Case 脚本。

### 5.1 第 1 步：同二进制精度 / 逐位一致快检（覆盖 Case A/B/C/D + V256 + 全零边界）

```bash
export ENV_VAR=RKDA_KFIRST_ZERO_COPY   # 分支 5 改为 RKDA_BATCH_L2NORM_FMA
export EXPECT_BIT_EXACT=1              # 分支 5 改为 0

python3 - <<'PY'
import os, subprocess, sys, torch

env_var = os.environ["ENV_VAR"]
expect_exact = os.environ.get("EXPECT_BIT_EXACT", "1") == "1"

worker = r'''
import sys, torch, torch_npu
from fla_npu.ops.ascendc import npu_recurrent_kda

torch.npu.set_device("npu:0")
dev = torch.device("npu:0")

cases = [
    # name, B, T, Hk, Hv, K, V, state_dtype, state_v_first, zero_qk
    ("CaseA_FP32_Kfirst",    1, 8, 8, 96, 128, 128, torch.float32,  False, False),
    ("CaseB_FP32_Kfirst",    2, 2, 2, 4,  128, 128, torch.float32,  False, False),
    ("CaseC_BF16_Kfirst",    1, 8, 2, 6,  128, 128, torch.bfloat16, False, False),
    ("CaseD_FP32_Kfirst",    1, 8, 1, 2,  128, 128, torch.float32,  False, False),
    ("CaseV256_FP32_Kfirst", 1, 8, 2, 6,  128, 256, torch.float32,  False, False),
    ("CaseA_FP32_Vfirst",    1, 8, 8, 96, 128, 128, torch.float32,  True,  False),
    ("Edge_T1_ZeroQK",       1, 1, 2, 4,  128, 128, torch.float32,  False, True),
]

out_map = {}
for name, B, T, Hk, Hv, K, V, sd, vfirst, zero_qk in cases:
    gen = torch.Generator(device="cpu").manual_seed(20261206)
    q = torch.zeros(B, T, Hk, K) if zero_qk else torch.randn(B, T, Hk, K, generator=gen)
    k = torch.zeros(B, T, Hk, K) if zero_qk else torch.randn(B, T, Hk, K, generator=gen)
    v = torch.randn(B, T, Hv, V, generator=gen) * 0.5
    g = torch.randn(B, T, Hv, K, generator=gen)
    beta = torch.randn(B, T, Hv, generator=gen)
    s_shape = (B, Hv, V, K) if vfirst else (B, Hv, K, V)
    state = (torch.randn(*s_shape, generator=gen) * 0.1).to(sd).to(dev)
    a_log = torch.empty(Hv, dtype=torch.float32).uniform_(0.0, 0.6, generator=gen).to(dev)
    dt_bias = torch.empty(Hv * K, dtype=torch.float32).uniform_(-3.0, 0.0, generator=gen).to(dev)

    o, final_s = npu_recurrent_kda(
        q.to(torch.bfloat16).to(dev),
        k.to(torch.bfloat16).to(dev),
        v.to(torch.bfloat16).to(dev),
        g.to(torch.float32).to(dev),
        beta.to(torch.float32).to(dev),
        initial_state=state,
        A_log=a_log, dt_bias=dt_bias,
        layout="BSND", scale=K ** -0.5,
        output_final_state=True, inplace_final_state=True,
        use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True, allow_neg_eigval=False,
        safe_gate=True, lower_bound=-5.0, state_v_first=vfirst,
    )
    torch.npu.synchronize()
    out_map[name] = (o.cpu(), final_s.cpu())

torch.save(out_map, sys.argv[1])
'''

def run_with(val, path):
    env = os.environ.copy()
    env[env_var] = str(val)
    subprocess.run([sys.executable, "-c", worker, path], env=env, check=True)

run_with(0, "/tmp/rkda_base.pt")
run_with(1, "/tmp/rkda_opt.pt")
base = torch.load("/tmp/rkda_base.pt")
opt = torch.load("/tmp/rkda_opt.pt")

for name in base:
    bo, bs = base[name]
    oo, os_ = opt[name]
    assert torch.isfinite(oo).all() and torch.isfinite(os_).all(), f"[NaN/Inf] {name}"
    if expect_exact:
        assert torch.equal(bo, oo), f"[OUT MISMATCH] {name} max={(bo.float()-oo.float()).abs().max().item()}"
        assert torch.equal(bs, os_), f"[STATE MISMATCH] {name} max={(bs.float()-os_.float()).abs().max().item()}"
        print(f"[BIT-EXACT PASS] {name}")
    else:
        o_abs = (bo.float() - oo.float()).abs().max().item()
        s_abs = (bs.float() - os_.float()).abs().max().item()
        o_cos = torch.nn.functional.cosine_similarity(bo.float().flatten(), oo.float().flatten(), dim=0).item() if bo.abs().sum() > 0 else 1.0
        s_cos = torch.nn.functional.cosine_similarity(bs.float().flatten(), os_.float().flatten(), dim=0).item() if bs.abs().sum() > 0 else 1.0
        print(f"[FMA CHECK] {name:22s} out_max_abs={o_abs:.3e} (cos={o_cos:.7f}) | state_max_abs={s_abs:.3e} (cos={s_cos:.7f})")
PY
```

### 5.2 第 2 步：ATK 官方精度与确定性回归

```bash
# 全量精度回归（分支 5 务必确认 0 失败）
bash tests/atk/run_test_cpu.sh -op=recurrent_kda -soc=ascend950 -npu_device_id=0 -scope=accuracy

# 确定性回归（分支 4/5 均须通过）
bash tests/atk/run_test_cpu.sh -op=recurrent_kda -soc=ascend950 -npu_device_id=0 -scope=determinism
```

### 5.3 第 3 步：同二进制 A/B/A 性能采集（Case A/B/C/D + V256）

```bash
export ENV_VAR=RKDA_KFIRST_ZERO_COPY   # 分支 5 改为 RKDA_BATCH_L2NORM_FMA

python3 - <<'PY'
import csv, glob, os, shutil, statistics, subprocess, sys

env_var = os.environ["ENV_VAR"]
cases = [
    ("CaseA_FP32_Kfirst",    1, 8, 8, 96, 128, 128, "fp32", 0),
    ("CaseB_FP32_Kfirst",    2, 2, 2, 4,  128, 128, "fp32", 0),
    ("CaseC_BF16_Kfirst",    1, 8, 2, 6,  128, 128, "bf16", 0),
    ("CaseD_FP32_Kfirst",    1, 8, 1, 2,  128, 128, "fp32", 0),
    ("CaseV256_FP32_Kfirst", 1, 8, 2, 6,  128, 256, "fp32", 0),
    ("CaseA_FP32_Vfirst",    1, 8, 8, 96, 128, 128, "fp32", 1),
]

worker = r'''
import os, sys, torch, torch_npu
from torch_npu import profiler
from fla_npu.ops.ascendc import npu_recurrent_kda

out_dir = sys.argv[1]
B, T, Hk, Hv, K, V = map(int, sys.argv[2:8])
sd = torch.float32 if sys.argv[8] == "fp32" else torch.bfloat16
vfirst = bool(int(sys.argv[9]))

torch.npu.set_device("npu:0")
dev = torch.device("npu:0")
gen = torch.Generator(device="cpu").manual_seed(20261206)
q = torch.randn(B, T, Hk, K, generator=gen).to(torch.bfloat16).to(dev)
k = torch.randn(B, T, Hk, K, generator=gen).to(torch.bfloat16).to(dev)
v = (torch.randn(B, T, Hv, V, generator=gen) * 0.5).to(torch.bfloat16).to(dev)
g = torch.randn(B, T, Hv, K, generator=gen).to(torch.float32).to(dev)
beta = torch.randn(B, T, Hv, generator=gen).to(torch.float32).to(dev)
s_shape = (B, Hv, V, K) if vfirst else (B, Hv, K, V)
state = (torch.randn(*s_shape, generator=gen) * 0.1).to(sd).to(dev)
a_log = torch.empty(Hv, dtype=torch.float32).uniform_(0.0, 0.6, generator=gen).to(dev)
dt_bias = torch.empty(Hv * K, dtype=torch.float32).uniform_(-3.0, 0.0, generator=gen).to(dev)

def step():
    npu_recurrent_kda(
        q, k, v, g, beta, initial_state=state,
        A_log=a_log, dt_bias=dt_bias,
        layout="BSND", scale=K ** -0.5,
        output_final_state=False, inplace_final_state=True,
        use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True, allow_neg_eigval=False,
        safe_gate=True, lower_bound=-5.0, state_v_first=vfirst,
    )
    torch.npu.synchronize()

for _ in range(5):
    step()

os.makedirs(out_dir, exist_ok=True)
with profiler.profile(
    activities=[profiler.ProfilerActivity.NPU],
    schedule=profiler.schedule(wait=0, warmup=0, active=10, repeat=1),
    on_trace_ready=profiler.tensorboard_trace_handler(out_dir),
) as prof:
    for _ in range(10):
        step()
        prof.step()
'''

def read_rkda_dur(out_dir):
    csvs = glob.glob(os.path.join(out_dir, "**", "kernel_details.csv"), recursive=True)
    assert csvs, f"No kernel_details.csv under {out_dir}"
    durs = []
    with open(csvs[0]) as f:
        for row in csv.DictReader(f):
            name = row.get("Name") or row.get("Op Name") or ""
            if "RecurrentKda" in name or "recurrent_kda" in name:
                durs.append(float(row.get("Duration(us)") or row.get("Task Duration(us)") or 0.0))
    assert durs, f"RecurrentKda kernel not found in {csvs[0]}"
    return statistics.mean(durs), (statistics.stdev(durs) if len(durs) > 1 else 0.0)

print(f"\n===== Decode A/B/A Benchmark | {env_var} =====")
for name, B, T, Hk, Hv, K, V, sd, vf in cases:
    vals = {}
    for tag, flag in [("A1", "0"), ("B", "1"), ("A2", "0")]:
        out_dir = f"/tmp/prof_rkda_{name}_{env_var}_{tag}"
        shutil.rmtree(out_dir, ignore_errors=True)
        env = os.environ.copy()
        env[env_var] = flag
        subprocess.run(
            [sys.executable, "-c", worker, out_dir, str(B), str(T), str(Hk), str(Hv), str(K), str(V), sd, str(vf)],
            env=env, check=True,
        )
        vals[tag] = read_rkda_dur(out_dir)
    base_m = 0.5 * (vals["A1"][0] + vals["A2"][0])
    opt_m = vals["B"][0]
    drift = abs(vals["A1"][0] - vals["A2"][0]) / base_m * 100
    print(f"  {name:22s}: Base={base_m:7.2f} us (A1={vals['A1'][0]:.2f}, A2={vals['A2'][0]:.2f}, drift={drift:.1f}%) | "
          f"Opt={opt_m:7.2f} us (std={vals['B'][1]:.2f}) | Speedup={base_m/opt_m:.4f}x")
PY
```

### 5.4 可选：`msopprof` 采集 `PipeUtilization`（定位瓶颈与检查寄存器 spill）

若某个分支收益不及预期或出现回退，立刻用 `msopprof` 采 `PipeUtilization` 对比 `aiv_vec_ratio`、`aiv_scalar_ratio`、`aiv_mte2_ratio`、`aiv_mte3_ratio`：

```bash
msopprof \
  --application="env RKDA_BATCH_L2NORM_FMA=1 python3 /tmp/run_one_case.py" \
  --output=/tmp/msopprof_rkda_opt \
  --aic-metrics=PipeUtilization \
  --launch-count=10 \
  --warm-up=5 \
  --kill=off
```

---

## 6. 常见踩坑与核验点

1. **改完发现 `ENV=1` 和 `ENV=0` 耗时与输出毫无区别**：
   - 先检查 `echo $ASCEND_CUSTOM_OPP_PATH` 是否指向本分支刚安装的 `$OPP_DIR/vendors/fla_npu_transformer`。
   - 对 `recurrent_kda`，可临时开启 host 日志 `ASCEND_SLOG_PRINT_TO_STDOUT=1 ASCEND_GLOBAL_LOG_LEVEL=0` 跑一次单步，搜索 `kfirstZeroCopyTranspose` / `batchL2NormFma` / `vStep` 确认 tiling 开关已读到。
2. **Prepare 分支采数时没看到 `ChunkKdaFwdPrepare` kernel**：
   - `chunk_kda_fwd` 仅在 `BF16 + K=V=128 + chunk_size=64` 且（`HV * chunks >= 4096` 或开启了 `use_qk_l2norm_in_kernel` / `use_beta_sigmoid_in_kernel`）时路由到 V2 三算子；否则走 V1 融合算子。上述 Case E 脚本已显式命中 V2。
3. **分支 4（`perf/rkda-kfirst-zero-copy-transpose`）在 `state_v_first=True` 上无收益**：
   - 属预期行为：分支 4 专攻默认 K-first 布局（`state_v_first=False`），`state_v_first=True` 原本就无转置与 `SyncMte3ToV` 停等。
4. **单次实验无效条件**：
   - A1 与 A2 基线漂移超过候选改善幅度；
   - ATK 单条超时（> 60s）或出现任何 precision/NaN 失败。

---

## 7. 实测记录与后续合入模板

每测完一个分支，将结果填入下表（所有正收益且精度通过的分支彼此正交，可直接叠加合入 `kernel_perf_improve`）：

| # | 分支名 | 精度 / 逐位状态 | 主攻 Case | Base A1/A2 (us) | Opt B (us) | 加速比 | 是否保留合入 | 备注（`PipeUtilization` / spill） |
| :-: | --- | --- | --- | ---: | ---: | ---: | :-: | --- |
| 1 | `perf/prepare-v3-4row-solve` | 待测 | Case E / ATK-7,8 | | | | | |
| 2 | `perf/prepare-v1-row-reuse` | 待测 | Case E / ATK-7,8 | | | | | |
| 3 | `perf/prepare-v0-vecbeta-regref` | 待测 | Case E / ATK-7,8 | | | | | |
| 4 | `perf/rkda-kfirst-zero-copy-transpose` | 待测 | Case A/B/C/D/V256 | | | | | |
| 5 | `perf/rkda-batch-l2norm-fma` | 待测（非逐位） | Case A/B/C/D | | | | | |

> **叠加合入说明**：
> - 分支 1 / 2 / 3 分别改动 Prepare 的 **V3 / V1 / V0** 三个完全独立的阶段，互不冲突，可无痛叠加（合并时将 `pipelineVariant` 分配为 bit 0/1/2 或统一启用）。
> - 分支 4 / 5 分别改动 `recurrent_kda` 的 **K-first 状态搬运/转置流水** 与 **L2Norm + 递推算术内核**，逻辑正交，可叠加测试联合收益。
