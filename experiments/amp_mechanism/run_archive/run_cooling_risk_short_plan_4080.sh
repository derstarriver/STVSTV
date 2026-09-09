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
C_PROXY_OUT="outputs/amp_mechanism/future_proxy_predictor_c_day1_5_2001"
C_PROXY_CKPT="${C_PROXY_OUT}/best.pt"

RISK_HISTORY_CONFIG="experiments/amp_mechanism/configs/archive_cooling_gate_stoploss/cooling_risk_history_only_2001.yaml"
RISK_HISTORY_OUT="outputs/amp_mechanism/cooling_risk_history_only_2001"
RISK_HISTORY_CKPT="${RISK_HISTORY_OUT}/best.pt"

RISK_PRED_CONFIG="experiments/amp_mechanism/configs/archive_cooling_gate_stoploss/cooling_risk_predicted_c_proxy_2001.yaml"
RISK_PRED_OUT="outputs/amp_mechanism/cooling_risk_predicted_c_proxy_2001"
RISK_PRED_CKPT="${RISK_PRED_OUT}/best.pt"

RISK_TRUE_CONFIG="experiments/amp_mechanism/configs/archive_cooling_gate_stoploss/cooling_risk_true_c_proxy_oracle_2001.yaml"
RISK_TRUE_OUT="outputs/amp_mechanism/cooling_risk_true_c_proxy_oracle_2001"
RISK_TRUE_CKPT="${RISK_TRUE_OUT}/best.pt"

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

risk_train_args() {
  local out_dir="$1"
  if [[ -f "${out_dir}/last.pt" ]]; then
    echo "--resume" "${out_dir}/last.pt"
  fi
}

if [[ ! -f "/home/gmm/zjj/gxy/DATA/Wind_cropped.nc" || ! -f "/home/gmm/zjj/gxy/DATA/SST_cropped_celsius.nc" ]]; then
  echo "Missing 2001-2025 SST/Wind files; please check data paths in configs." | tee -a "${LOG_DIR}/${STAMP}_summary.log"
  exit 1
fi
if [[ ! -f "${SST_CKPT}" ]]; then
  echo "Missing cooling-gate SST checkpoint: ${SST_CKPT}" | tee -a "${LOG_DIR}/${STAMP}_summary.log"
  exit 1
fi
if [[ ! -f "${C_PROXY_CKPT}" ]]; then
  echo "Missing C proxy predictor checkpoint: ${C_PROXY_CKPT}" | tee -a "${LOG_DIR}/${STAMP}_summary.log"
  exit 1
fi

history_resume=($(risk_train_args "${RISK_HISTORY_OUT}"))
run_step "cooling_risk_history_only_train_eval" \
  python experiments/amp_mechanism/train_cooling_risk_predictor.py \
    --config "${RISK_HISTORY_CONFIG}" \
    "${history_resume[@]}"

pred_resume=($(risk_train_args "${RISK_PRED_OUT}"))
run_step "cooling_risk_predicted_c_proxy_train_eval" \
  python experiments/amp_mechanism/train_cooling_risk_predictor.py \
    --config "${RISK_PRED_CONFIG}" \
    --proxy-config "${C_PROXY_CONFIG}" \
    --proxy-checkpoint "${C_PROXY_CKPT}" \
    "${pred_resume[@]}"

true_resume=($(risk_train_args "${RISK_TRUE_OUT}"))
run_step "cooling_risk_true_c_proxy_oracle_train_eval" \
  python experiments/amp_mechanism/train_cooling_risk_predictor.py \
    --config "${RISK_TRUE_CONFIG}" \
    --proxy-config "${C_PROXY_CONFIG}" \
    --proxy-checkpoint "${C_PROXY_CKPT}" \
    "${true_resume[@]}"

if [[ -f "${RISK_HISTORY_CKPT}" ]]; then
  run_step "sst_eval_with_history_only_risk_gate" \
    python scripts/evaluate_sst_with_risk_gate.py \
      --sst-config "${SST_CONFIG}" \
      --sst-checkpoint "${SST_CKPT}" \
      --proxy-config "${C_PROXY_CONFIG}" \
      --proxy-checkpoint "${C_PROXY_CKPT}" \
      --risk-config "${RISK_HISTORY_CONFIG}" \
      --risk-checkpoint "${RISK_HISTORY_CKPT}" \
      --split test \
      --threshold 0.5 \
      --batch-size 1 \
      --amp \
      --warming-suppression 1.0 \
      --output "${SST_OUT}/risk_gate_history_only_sst_eval"
else
  echo "Skipping history-only risk SST eval; missing ${RISK_HISTORY_CKPT}" | tee -a "${LOG_DIR}/${STAMP}_summary.log"
fi

if [[ -f "${RISK_PRED_CKPT}" ]]; then
  run_step "sst_eval_with_predicted_c_risk_gate" \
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
      --output "${SST_OUT}/risk_gate_predicted_c_sst_eval"
else
  echo "Skipping predicted-C risk SST eval; missing ${RISK_PRED_CKPT}" | tee -a "${LOG_DIR}/${STAMP}_summary.log"
fi

if [[ -f "${RISK_TRUE_CKPT}" ]]; then
  run_step "sst_eval_with_true_c_oracle_risk_gate" \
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
      --output "${SST_OUT}/risk_gate_true_c_oracle_sst_eval"
else
  echo "Skipping true-C oracle risk SST eval; missing ${RISK_TRUE_CKPT}" | tee -a "${LOG_DIR}/${STAMP}_summary.log"
fi

echo
if [[ "${FAILED}" -ne 0 ]]; then
  echo "========== COOLING-RISK SHORT PLAN FAILED =========="
else
  echo "========== COOLING-RISK SHORT PLAN FINISHED =========="
fi
echo "GPU: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "summary: ${LOG_DIR}/${STAMP}_summary.log"
exit "${FAILED}"
