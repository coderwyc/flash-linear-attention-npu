#!/usr/bin/env bash
# 逐 case 调手册附录 A 的 msopprof 模板采集 device 侧耗时，汇总 summary.csv。
#
# 用法：bash gate/glm_perf/run_all.sh <输出目录> [DEVICE_ID]   （默认 2 号卡）
#   - 每 case 每 kernel：--warm-up 10 --launch-count 20 --kill=off --aic-metrics=BasicInfo
#   - chunk_kda_fwd 的 V2 case 对 ChunkKdaFwdPrepare/ChunkFwdH/ChunkKdaFwdFinalize
#     三 kernel 分别采集（cases.json kernel_names），解析后还需人工求和对比；
#   - 原始 msopprof 输出保留在 <out>/<case_id>/<kernel>/OPPROF_*，不删除；
#   - 若手册口径 kernel 名匹配不到数据，自动用 cases.json 的 kernel_symbols 重试一次。
#
# 汇总：<out>/summary.csv，列：case,kernel_name,samples,min,median,max_us
# 任一 case 采集或解析失败 → 脚本退出码非零。
set -u

OUT="${1:?usage: run_all.sh <output_dir> [device_id]}"
DEVICE="${2:-2}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/python3.12.13/lib/python3.12/site-packages/fla_npu/opp/vendors/fla_npu_transformer/bin/set_env.bash

mkdir -p "${OUT}"

mapfile -t LINES < <(python3 - "${SCRIPT_DIR}/cases.json" <<'EOF'
import json, sys
doc = json.load(open(sys.argv[1]))
for case in doc["cases"]:
    kernels = "|".join(case["kernel_names"])
    # msopprof --kernel-name 匹配的是落盘的编译 kernel 全名（如
    # RecurrentKda_<hash>_0 / ChunkKdaFwd_<hash>_2_mix_aic），必须用
    # cases.json 的 kernel_patterns 通配；逻辑名只作目录名与汇总列
    patterns = "|".join(case.get("kernel_patterns") or [k + "*" for k in case["kernel_names"]])
    print(f'{case["id"]}\t{case["bench_script"]}\t{kernels}\t{patterns}')
EOF
)

# 采集是否成功的判据：OPPROF 目录下解析出 csv（msopprof 在“无匹配 kernel”时
# 也会建空 OPPROF 目录，不能只看目录存在）
has_samples() {
    find "$1" -name "*.csv" -type f 2>/dev/null | grep -q .
}

fail=0
for line in "${LINES[@]}"; do
    IFS=$'\t' read -r case_id script kernels patterns <<< "${line}"
    IFS='|' read -ra kernel_arr <<< "${kernels}"
    IFS='|' read -ra pattern_arr <<< "${patterns}"
    for i in "${!kernel_arr[@]}"; do
        kernel="${kernel_arr[$i]}"
        pattern="${pattern_arr[$i]:-${kernel}*}"
        dest="${OUT}/${case_id}/${kernel}"
        mkdir -p "${dest}"
        echo "===== ${case_id} kernel=${kernel} pattern=${pattern} ====="
        msopprof \
            --application="python3 ${SCRIPT_DIR}/${script} --case ${case_id} --repeats 30 --device ${DEVICE}" \
            --output="${dest}" \
            --aic-metrics=BasicInfo \
            --kernel-name="${pattern}" \
            --launch-count=20 \
            --warm-up=10 \
            --kill=off || fail=1
        # 通配未采到数据时，去掉尾部通配符用精确前缀兜底重采一次
        if ! has_samples "${dest}"; then
            exact="${pattern%\*}"
            if [ "${exact}" != "${pattern}" ]; then
                echo "----- ${pattern} 无数据，用前缀 ${exact} 重试 -----"
                msopprof \
                    --application="python3 ${SCRIPT_DIR}/${script} --case ${case_id} --repeats 30 --device ${DEVICE}" \
                    --output="${dest}" \
                    --aic-metrics=BasicInfo \
                    --kernel-name="${exact}" \
                    --launch-count=20 \
                    --warm-up=10 \
                    --kill=off || fail=1
            fi
        fi
        has_samples "${dest}" || { echo "[ERROR] ${case_id}/${kernel} 两次采集均无数据"; fail=1; }
    done
done

python3 - "${OUT}" <<'EOF'
"""解析 msopprof 输出，汇总 <out>/summary.csv。

在 <out>/<case_id>/<kernel>/OPPROF_*/ 下递归找 *.csv，按表头嗅探
kernel 名列与 Duration(us) 列，收集该 case 全部 launch 的 device 耗时。
"""
import csv
import glob
import os
import statistics
import sys

out_root = sys.argv[1]
rows = []
failures = []

for case_id in sorted(os.listdir(out_root)):
    case_dir = os.path.join(out_root, case_id)
    if not os.path.isdir(case_dir):
        continue
    for kernel in sorted(os.listdir(case_dir)):
        kernel_dir = os.path.join(case_dir, kernel)
        if not os.path.isdir(kernel_dir):
            continue
        samples = []
        for csv_path in glob.glob(os.path.join(kernel_dir, "**", "*.csv"), recursive=True):
            try:
                with open(csv_path, newline="") as fh:
                    reader = csv.reader(fh)
                    header = next(reader, None)
                    if not header:
                        continue
                    lowered = [h.strip().lower() for h in header]
                    dur_idx = next((i for i, h in enumerate(lowered)
                                    if "duration" in h and "us" in h), None)
                    if dur_idx is None:
                        dur_idx = next((i for i, h in enumerate(lowered)
                                        if "duration" in h or "time" in h), None)
                    if dur_idx is None:
                        continue
                    name_idx = next((i for i, h in enumerate(lowered)
                                     if "kernel" in h and "name" in h), None)
                    for record in reader:
                        if len(record) <= dur_idx:
                            continue
                        if name_idx is not None and len(record) > name_idx:
                            pass  # kernel 名已在采集侧过滤，这里不再二次过滤
                        try:
                            samples.append(float(record[dur_idx]))
                        except ValueError:
                            continue
            except OSError:
                continue
        if samples:
            rows.append((case_id, kernel, len(samples),
                         f"{min(samples):.3f}", f"{statistics.median(samples):.3f}",
                         f"{max(samples):.3f}"))
        else:
            failures.append((case_id, kernel))

summary = os.path.join(out_root, "summary.csv")
with open(summary, "w", newline="") as fh:
    writer = csv.writer(fh)
    writer.writerow(["case", "kernel_name", "samples", "min", "median", "max_us"])
    writer.writerows(rows)
print(f"summary written: {summary} ({len(rows)} rows)")
for case_id, kernel in failures:
    print(f"[WARN] no samples parsed: {case_id} {kernel}")
sys.exit(1 if failures else 0)
EOF
parse_rc=$?

if [ "${fail}" -ne 0 ] || [ "${parse_rc}" -ne 0 ]; then
    echo "GLM perf collection: FAILED"
    exit 1
fi
echo "GLM perf collection: ALL DONE -> ${OUT}/summary.csv"
