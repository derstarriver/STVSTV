#!/usr/bin/env bash
set -u
set -o pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

mkdir -p outputs/amp_mechanism/logs
LOG_DIR="outputs/amp_mechanism/logs"
STAMP="$(date +%Y%m%d_%H%M%S)"
FAILED=0

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

SST_CONFIG="experiments/amp_mechanism/configs/archive_cooling_gate_stoploss/amp_proxy_oracle_speed_cum_stress_vector_cooling_gate_day1_5_noamp_2001.yaml"
SST_OUT="outputs/amp_mechanism/amp_proxy_oracle_speed_cum_stress_vector_cooling_gate_day1_5_noamp_2001"
SST_CKPT="${SST_OUT}/best.pt"

C_PROXY_CONFIG="experiments/amp_mechanism/configs/future_proxy_predictor_c_day1_5_2001.yaml"
C_PROXY_CKPT="outputs/amp_mechanism/future_proxy_predictor_c_day1_5_2001/best.pt"

RISK_PRED_CONFIG="experiments/amp_mechanism/configs/archive_cooling_gate_stoploss/cooling_risk_predicted_c_proxy_2001.yaml"
RISK_PRED_CKPT="outputs/amp_mechanism/cooling_risk_predicted_c_proxy_2001/best.pt"

RISK_TRUE_CONFIG="experiments/amp_mechanism/configs/archive_cooling_gate_stoploss/cooling_risk_true_c_proxy_oracle_2001.yaml"
RISK_TRUE_CKPT="outputs/amp_mechanism/cooling_risk_true_c_proxy_oracle_2001/best.pt"

run_step() {
  local name="$1"
  shift
  echo
  echo "========== ${name} =========="
  echo "$*"
  "$@" 2>&1 | tee "${LOG_DIR}/${STAMP}_${name}.log"
  local code=${PIPESTATUS[0]}
  if [[ ${code} -ne 0 ]]; then
    echo "STEP_FAILED ${name} code=${code}" | tee -a "${LOG_DIR}/${STAMP}_summary.log"
    FAILED=1
  else
    echo "STEP_OK ${name}" | tee -a "${LOG_DIR}/${STAMP}_summary.log"
  fi
  return ${code}
}

for required in "${SST_CKPT}" "${C_PROXY_CKPT}" "${RISK_PRED_CKPT}"; do
  if [[ ! -f "${required}" ]]; then
    echo "Missing required checkpoint: ${required}" | tee -a "${LOG_DIR}/${STAMP}_summary.log"
    exit 1
  fi
done

run_step "warming_protection_predicted_c_risk_ablation" \
  python scripts/evaluate_sst_with_risk_gate.py \
    --sst-config "${SST_CONFIG}" \
    --sst-checkpoint "${SST_CKPT}" \
    --proxy-config "${C_PROXY_CONFIG}" \
    --proxy-checkpoint "${C_PROXY_CKPT}" \
    --risk-config "${RISK_PRED_CONFIG}" \
    --risk-checkpoint "${RISK_PRED_CKPT}" \
    --split test \
    --threshold 0.5 \
    --batch-size 1 \
    --amp \
    --warming-suppression 1.0 \
    --modes \
      zero_proxy \
      predicted_proxy \
      predicted_proxy_cooling_mul \
      predicted_proxy_warming_soft_0.3 \
      predicted_proxy_warming_soft_0.5 \
      predicted_proxy_warming_soft_0.7 \
      predicted_proxy_warming_soft_1.0 \
      predicted_proxy_warming_hard_0.5_0.5 \
      predicted_proxy_warming_hard_0.5_0.2 \
      true_proxy \
    --output "${SST_OUT}/warming_protection_predicted_c_risk_ablation"

if [[ -f "${RISK_TRUE_CKPT}" ]]; then
  run_step "warming_protection_true_c_risk_oracle_ablation" \
    python scripts/evaluate_sst_with_risk_gate.py \
      --sst-config "${SST_CONFIG}" \
      --sst-checkpoint "${SST_CKPT}" \
      --proxy-config "${C_PROXY_CONFIG}" \
      --proxy-checkpoint "${C_PROXY_CKPT}" \
      --risk-config "${RISK_TRUE_CONFIG}" \
      --risk-checkpoint "${RISK_TRUE_CKPT}" \
      --split test \
      --threshold 0.5 \
      --batch-size 1 \
      --amp \
      --warming-suppression 1.0 \
      --modes \
        zero_proxy \
        true_proxy \
        true_proxy_cooling_mul \
        true_proxy_warming_soft_0.3 \
        true_proxy_warming_soft_0.5 \
        true_proxy_warming_soft_0.7 \
        true_proxy_warming_soft_1.0 \
        true_proxy_warming_hard_0.5_0.5 \
        true_proxy_warming_hard_0.5_0.2 \
        predicted_proxy \
    --output "${SST_OUT}/warming_protection_true_c_risk_oracle_ablation"
else
  echo "Skipping oracle-risk ablation; missing ${RISK_TRUE_CKPT}" | tee -a "${LOG_DIR}/${STAMP}_summary.log"
fi

echo
if [[ "${FAILED}" -ne 0 ]]; then
  echo "========== WARMING-PROTECTION ABLATION FAILED =========="
else
  echo "========== WARMING-PROTECTION ABLATION FINISHED =========="
fi
echo "GPU: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "summary: ${LOG_DIR}/${STAMP}_summary.log"
exit "${FAILED}"
