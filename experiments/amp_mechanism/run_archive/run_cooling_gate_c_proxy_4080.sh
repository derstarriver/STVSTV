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

COOL_CONFIG="experiments/amp_mechanism/configs/archive_cooling_gate_stoploss/amp_proxy_oracle_speed_cum_stress_vector_cooling_gate_day1_5_noamp_2001.yaml"
COOL_OUT="outputs/amp_mechanism/amp_proxy_oracle_speed_cum_stress_vector_cooling_gate_day1_5_noamp_2001"
COOL_CKPT="${COOL_OUT}/best.pt"
C_PROXY_CONFIG="experiments/amp_mechanism/configs/future_proxy_predictor_c_day1_5_2001.yaml"
C_PROXY_CKPT="outputs/amp_mechanism/future_proxy_predictor_c_day1_5_2001/best.pt"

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

if [[ ! -f "/home/gmm/zjj/gxy/DATA/Wind_cropped.nc" || ! -f "/home/gmm/zjj/gxy/DATA/SST_cropped_celsius.nc" ]]; then
  echo "Missing 2001-2025 SST/Wind files; please check data paths in configs." | tee -a "${LOG_DIR}/${STAMP}_summary.log"
  exit 1
fi

resume_args=()
if [[ -f "${COOL_OUT}/last.pt" ]]; then
  resume_args=(--resume "${COOL_OUT}/last.pt")
fi

run_step "cooling_gate_c_oracle_train" \
  python scripts/train.py \
    --config "${COOL_CONFIG}" \
    "${resume_args[@]}"

if [[ ! -f "${COOL_CKPT}" ]]; then
  echo "Missing cooling-gate C checkpoint after training: ${COOL_CKPT}" | tee -a "${LOG_DIR}/${STAMP}_summary.log"
  FAILED=1
else
  run_step "cooling_gate_c_oracle_test" \
    python scripts/test.py \
      --config "${COOL_CONFIG}" \
      --checkpoint "${COOL_CKPT}"

  run_step "cooling_gate_c_oracle_diagnose" \
    python scripts/diagnose.py \
      --config "${COOL_CONFIG}" \
      --checkpoint "${COOL_CKPT}" \
      --output "${COOL_OUT}/diagnosis"

  run_step "cooling_gate_c_oracle_temporal_profile" \
    python scripts/diagnose_temporal_error_profile.py \
      --config "${COOL_CONFIG}" \
      --checkpoint "${COOL_CKPT}" \
      --split test \
      --threshold 0.5 \
      --output "${COOL_OUT}/temporal_error_profile"

  run_step "cooling_gate_c_oracle_amp_by_lead" \
    python scripts/diagnose_amp_by_lead.py \
      --config "${COOL_CONFIG}" \
      --checkpoint "${COOL_CKPT}" \
      --split test \
      --threshold 0.5 \
      --output "${COOL_OUT}/amp_by_lead"

  if [[ -f "${C_PROXY_CKPT}" ]]; then
    run_step "cooling_gate_predicted_c_proxy_sst_eval" \
      python scripts/evaluate_sst_with_predicted_proxy.py \
        --sst-config "${COOL_CONFIG}" \
        --sst-checkpoint "${COOL_CKPT}" \
        --proxy-config "${C_PROXY_CONFIG}" \
        --proxy-checkpoint "${C_PROXY_CKPT}" \
        --split test \
        --threshold 0.5 \
        --batch-size 1 \
        --amp \
        --output "${COOL_OUT}/predicted_c_proxy_sst_eval"

    run_step "cooling_gate_diagnosis_true_pred_zero" \
      python scripts/diagnose_cooling_gate.py \
        --config "${COOL_CONFIG}" \
        --checkpoint "${COOL_CKPT}" \
        --proxy-config "${C_PROXY_CONFIG}" \
        --proxy-checkpoint "${C_PROXY_CKPT}" \
        --split test \
        --threshold 0.5 \
        --batch-size 1 \
        --amp \
        --output "${COOL_OUT}/cooling_gate_diagnosis"
  else
    echo "SKIP predicted C proxy eval; missing ${C_PROXY_CKPT}" | tee -a "${LOG_DIR}/${STAMP}_summary.log"
    run_step "cooling_gate_diagnosis_true_zero" \
      python scripts/diagnose_cooling_gate.py \
        --config "${COOL_CONFIG}" \
        --checkpoint "${COOL_CKPT}" \
        --split test \
        --threshold 0.5 \
        --batch-size 1 \
        --amp \
        --output "${COOL_OUT}/cooling_gate_diagnosis"
  fi
fi

echo
if [[ "${FAILED}" -ne 0 ]]; then
  echo "========== COOLING-GATE C PROXY EXPERIMENT FAILED =========="
else
  echo "========== COOLING-GATE C PROXY EXPERIMENT FINISHED =========="
fi
echo "GPU: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "summary: ${LOG_DIR}/${STAMP}_summary.log"
exit "${FAILED}"
