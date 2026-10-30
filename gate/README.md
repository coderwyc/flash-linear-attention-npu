# gate/ — GLM-5.3-Flash KDA 算子门槛测试

面向 `opt/kda-glm53`（基线 a4a7958，wheel `26.9.1+deva4a7958`）的精度门槛与性能
采集脚手架。覆盖 4 个算子：`recurrent_kda`、`causal_conv1d_update`、
`chunk_kda_fwd`、`causal_conv1d_fn`（Python API 均在 `fla_npu.ops.ascendc`）。

- 固定种子 **20260817**，全程不得更换；
- 默认只用 **2 号卡**（`--device` 可改）；
- 所有输入构造集中在 `gate/common/inputs.py`（单一事实来源），精度/性能/指纹三处复用；
- 精度门槛容差为仓内 `mixed_tolerance_bm` 口径，**禁止放宽**。

## 目录

```
gate/
├── common/
│   ├── inputs.py        # 4 算子固定种子输入构造 + inputs_spec 内容
│   ├── fingerprint.py   # 输出指纹（shape/dtype/mean/std/max/min + 抽样32值）存/比对 npz
│   ├── tolerance.py     # mixed_tolerance_bm 本地复刻（判定+阈值，禁止改）
│   └── bench_driver.py  # bench 脚本公共 argparse/驱动
├── glm_accuracy/        # CPU FP64 golden 对比，退出码非零即失败
├── glm_determinism/     # §5.3 自建 binary-equal 确定性门槛（100 轮逐位比对）
└── glm_perf/            # 附录B骨架 bench 脚本 + cases.json + msopprof run_all.sh
```

## 运行前准备（容器内）

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/python3.12.13/lib/python3.12/site-packages/fla_npu/opp/vendors/fla_npu_transformer/bin/set_env.bash
```

## 精度门槛

```bash
bash gate/glm_accuracy/run_all.sh [DEVICE_ID]   # 默认 2
```

| 脚本 | 覆盖 |
| --- | --- |
| `test_recurrent_kda.py` | decode N∈{1,128} T=1；MTP N=8 T=4 全收/部分收；比对 out(BF16) 与被 inplace 写回的 state pool(FP32) |
| `test_causal_conv1d.py` | fn：T∈{1024,16384}×has_initial_state{T,F}；update：N∈{1,128} T=1 + MTP N=8 T=4 部分收；通道 24576；比对 y 与 conv_state |
| `test_chunk_kda_fwd.py` | T=512（融合路径，work_items=512<4096）与 T=32768（V2 三算子组合，work_items=32768≥4096）；比对 attn_out(BF16) 与 final_state(FP32) |

路径判据：`work_items = HV * ceil(T/64)`，阈值 4096（已安装包
`fla_npu/ops/ascendc/_aclnn_ctypes.py` 的 `_CHUNK_KDA_FWD_V2_MIN_WORK_ITEMS`；
GLM 契约下 `force_v2=False`，纯按工作量门控）。

## 性能采集（需卡独占时再做）

```bash
bash gate/glm_perf/run_all.sh <输出目录> [DEVICE_ID]
```

逐 case 调手册附录 A 模板（`--warm-up 10 --launch-count 20 --kill=off
--aic-metrics=BasicInfo`），原始输出保留在 `<out>/<case_id>/<kernel>/OPPROF_*`，
汇总 `<out>/summary.csv`（case,kernel_name,samples,min,median,max_us）。
V2 case 的三 kernel（ChunkKdaFwdPrepare/ChunkFwdH/ChunkKdaFwdFinalize）分别采集，
对比时需自行求和。

**kernel 名匹配**：msopprof `--kernel-name` 匹配的是落盘的编译 kernel 全名
（如 `RecurrentKda_<hash>_0`、`CausalConv1d_<hash>_1_mix_aiv`、
`ChunkKdaFwd_<hash>_2_mix_aic`、`ChunkKdaFwdPrepare_*`/`ChunkFwdH_*`/
`ChunkKdaFwdFinalize_*`，hash 随构建变化），手册口径的逻辑名匹配不到数据。
cases.json 的 `kernel_patterns` 记录对应通配模式（`RecurrentKda*` 等），
run_all.sh 一律用通配采集；`kernel_names` 只作目录名与汇总列。
采集成功判据是 OPPROF 目录下出现 csv（无匹配时 msopprof 也会建空目录）。
csv 结构 `<kernel>/<launch_idx>/OpBasicInfo_*.csv`，每行一次 launch 的
`Task Duration(us)`。

## 确定性门槛（手册 §5.3 自建部分）

```bash
python3 gate/glm_determinism/determinism_check.py --case <id> --loops 100 --device 2
```

输出与第 0 轮逐位比对（NaN 掩码不一致判负，语义同 ATK `compare_torch_data`），
轮数和比较范围不因输入复用而改变。`bench_chunk_kda_fwd` 固定 `initial_state=None`，
输入只读，默认仅对它复用设备输入，并在循环结束后逐位检查设备输入仍等于 CPU 主副本；
其余算子因原地改写 state，仍每轮重新拷贝，不能用 `--input-mode=reuse` 绕过重建。
可用 `--input-mode=recopy` 执行原行为，用 `--save-baseline PATH` 保存第 0 轮完整输出做跨模式 A/B。
同一设备上的输出先按原 NaN 掩码和全元素等值规则判等，不抽样、不省略输出；发现分歧仍回传完整张量并走原 CPU 诊断。
chunk_kda_fwd 另走 ATK `-scope=determinism`（`DC_LOOP_NUMS=100`），其余算子用本脚本。

## 单 case 手动跑

```bash
python3 gate/glm_perf/bench_<op>.py --case <id> --repeats 30 --device 2 \
    [--dump-fingerprint output_fingerprint.npz] [--dump-spec inputs_spec.json]
```

`cases.json` 共 **56** case：recurrent_kda 21（decode 5 + MTP 16）、
causal_conv1d_update 22（同矩阵 21 + N=32 T=1 通道3072 "线上TP8等效" 1）、
chunk_kda_fwd 7（T=512/1024/2048 融合，T=4096/8192/16384/32768 V2）、
causal_conv1d_fn 6（T∈{1024,4096,16384}×has_initial_state{T,F}）。

## 容差数值及出处

仓内 ATK 用例（`tests/atk/*/atk_*.json`）的 `standard.acc=mixed_tolerance_bm`
是 ATK 内置精度标准的注册名；数值定义在 ATK 源码（本机 `/home/wht/ATK`，
26.9.8）：

- `atk/configs/mixed_tolerance_benchmark_config.py` `MixedToleranceBenchmarkConfig`（V1，
  即 `mixed_tolerance_bm` 注册类，见
  `atk/tasks/post_process/mixed_tolerance_benchmark_compare.py` 的
  `@ACCURACY_REGISTRY.register("mixed_tolerance_bm")`）：

| 输出 dtype | rtol | atol | matched_ratio | max_abs_error_limit | ULP 倍数 |
| --- | --- | --- | --- | --- | --- |
| bf16 | 1.56e-2 | 1.56e-2 | ≥0.99 | 1e0 | 32 |
| fp16 | 1.95e-3 | 1.95e-3 | ≥0.99 | 1e-1 | 32 |
| fp32 | 9.77e-4 | 1.53e-5 | ≥0.99 | 1e-2 | 32 |

判定（`compute_mixed_tolerance_real_path`）：`mean(isclose(dut, golden)) >= 0.99`
**且** 每个元素 `abs_error <= max_abs_error_limit` 或 `<= 32*ULP(golden)`（ULP 取
golden 在输出 dtype 上向 +inf 的 nextafter 间距）。`gate/common/tolerance.py`
逐条复刻该判定；fp64 golden 先降到 fp32 再比较（与 ATK 的 golden fp32 化一致）。

## 与生产调用（vllm-ascend 0.30.0rc2）核对结论

核对对象：`/vllm-workspace/vllm-ascend` 内
`vllm_ascend/ops/kda.py`（run_recurrent_kda/run_chunk_kda）、
`vllm_ascend/models/glm5next/ops/kda.py`、`.../ops/causal_conv1d.py`。

- **recurrent_kda**：与手册 §3.1 逐字一致（含 use_qk_l2norm_in_kernel /
  use_gate_in_kernel / use_beta_sigmoid_in_kernel / safe_gate / lower_bound=-5.0 /
  state_v_first=True / inplace_final_state=True）。生产 GLM 路径
  `beta_is_preprocessed=False`，即 decode 传 raw beta 由 kernel 内 sigmoid，与手册一致。
- **chunk_kda_fwd**：与手册 §3.3 一致；生产 q/k 先过框架侧 `l2norm_fwd`、beta
  预 sigmoid（`raw_beta.float().sigmoid()`）——`inputs.py` 用 torch 复现该预处理。
  生产另传 initial_state/chunk_indices（varlen prefill），bench 按手册用
  `initial_state=None, cu_seqlens=[0,T], chunk_indices=None`。
- **causal_conv1d_fn / _update**：与手册 §3.2/§3.4 一致（weight `(W,D)`=(4,24576)、
  无 bias、activation="silu"、cache/conv_state_indices、query_start_loc）。

### 发现的差异（以手册为准，记录备查）

1. **生产多传 pad_slot_id/null_block_id**：vllm-ascend 调 fn 时传
   `pad_slot_id=PAD_SLOT_ID, null_block_id=<int>`，update 传 `null_block_id`；
   手册契约省略（即默认 pad_slot_id=-1、null_block_id=0）。gate 按手册。
2. **max_query_len**：手册 §3.2 的 update 调用未传 `max_query_len`，但已安装高层
   包装在 varlen update（带 query_start_loc）时要求非负 max_query_len
   （`_aclnn_ctypes.py` 校验 "max_query_len must be provided and non-negative for
   varlen update"）。gate 显式传 `max_query_len=T`（语义即"最大分段长度上界"，
   文档说明与 vLLM 的 max_query_len 对齐）。
3. **MTP 的 conv_state 行宽**：手册 §3.2 写 `conv_state [capacity, 3, C]
   （state_len = W-1 = 3）`，但带 `num_accepted_tokens` 的 speculative update 要求
   `state_len >= (W-2)+T`（kernel WriteBackStateSpec，否则 aclnn 561002）；生产分配
   亦含 num_spec 余量。gate 的 MTP case 用 `state_len = 3 + T`（T=4→7, T=6→9），
   decode 仍用 3。手册的 3 行宽只适用于 decode 档。
4. **手册 §0.1 V2 kernel 名是 OpDef 类名**（ChunkKdaFwdPrepare/ChunkFwdH/
   ChunkKdaFwdFinalize），op_kernel 内 `__global__` 符号实为
   `chunk_kda_fwd_prepare`/`chunk_gated_delta_rule_fwd_h`/`chunk_kda_fwd_finalize`。
   而 msopprof 落盘的编译全名另带 hash 与后缀（如
   `ChunkKdaFwdPrepare_<hash>_32513566_mix_aic`）——采集统一用 cases.json 的
   `kernel_patterns` 通配（见上文"性能采集"），kernel_names/kernel_symbols
   仅作逻辑标识。
5. **手册 §5.1 所指 `tests/reference/recurrent_kda_reference.py` 在仓内不存在**；
   recurrent_kda 的 CPU golden 实际在
   `tests/atk/recurrent_kda/executor_recurrent_kda.py` 的 `recurrent_kda_reference`，
   gate 的 FP64 golden 由它逐语句复刻（原实现内部按 fp32 计算，gate 提升为 fp64）。
6. **手册标题/目标平台写 A3(ascend910_93)，本机为 910B4**；cases.json 记录
   `soc=ascend910b`。V2 门控阈值 4096 的取值注释（"A2 实测"）与本机一致。
7. **conv cache 第 0 行是保留 null 块**：高层接口默认 `null_block_id=0`，
   指向行 0 的序列被 kernel 整段跳过（文档："nullBlockId 非负时跳过保留 null
   状态块"）。gate 的 conv 用例 capacity=N+1、cache/conv_state_indices=1..N，
   精度比对同时验证第 0 行不被改写。

## 注意

- `inplace_final_state=True`（recurrent_kda）与 FN/UPDATE 的 conv_state 都会原地
  改写 state；精度与指纹路径每次重建输入（手册附录 B 警告）。
- bench 性能循环体只做算子调用：循环前一次 sync、循环中不 sync 不打印、循环尾
  一次 sync。
- 指纹比对（`common/fingerprint.py::compare_fingerprint`）：shape/dtype/布局必须
  逐位一致，统计量与抽样 32 值允许容差内（BF16 档）波动。
