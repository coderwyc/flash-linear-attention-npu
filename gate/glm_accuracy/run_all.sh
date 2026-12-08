#!/usr/bin/env bash
# 串跑全部自建 GLM 精度用例，输出汇总 PASS/FAIL，退出码非零即失败。
# 用法：bash gate/glm_accuracy/run_all.sh [DEVICE_ID]   （默认 2 号卡）
set -u

DEVICE="${1:-2}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/python3.12.13/lib/python3.12/site-packages/fla_npu/opp/vendors/fla_npu_transformer/bin/set_env.bash

TESTS=(test_recurrent_kda.py test_causal_conv1d.py test_chunk_kda_fwd.py)
fail=0
for t in "${TESTS[@]}"; do
    echo "===== $t (device ${DEVICE}) ====="
    if python3 "${SCRIPT_DIR}/${t}" --device "${DEVICE}"; then
        echo "===== $t: PASS ====="
    else
        echo "===== $t: FAIL ====="
        fail=1
    fi
done

if [ "${fail}" -eq 0 ]; then
    echo "GLM accuracy gate: ALL PASS"
else
    echo "GLM accuracy gate: FAILED"
fi
exit "${fail}"
