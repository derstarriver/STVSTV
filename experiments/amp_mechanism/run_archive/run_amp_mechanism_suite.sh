#!/usr/bin/env bash
set -u
set -o pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

mkdir -p outputs/amp_mechanism/logs
LOG_DIR="outputs/amp_mechanism/logs"
STAMP="$(date +%Y%m%d_%H%M%S)"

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
  else
    echo "STEP_OK ${name}" | tee -a "${LOG_DIR}/${STAMP}_summary.log"
  fi
  return ${code}
}

run_eval_suite() {
  local tag="$1"
  local config="$2"
  local checkpoint="$3"
  local outdir="$4"

  run_step "${tag}_test" \
    python scripts/test.py \
      --config "${config}" \
      --checkpoint "${checkpoint}"

  run_step "${tag}_diagnose" \
    python scripts/diagnose.py \
      --config "${config}" \
      --checkpoint "${checkpoint}" \
      --output "${outdir}/diagnosis"

  run_step "${tag}_amp_by_lead" \
    python scripts/diagnose_amp_by_lead.py \
      --config "${config}" \
      --checkpoint "${checkpoint}" \
      --split test \
      --threshold 0.5 \
      --output "${outdir}/amp_by_lead"

  run_step "${tag}_temporal_profile" \
    python scripts/diagnose_temporal_error_profile.py \
      --config "${config}" \
      --checkpoint "${checkpoint}" \
      --split test \
      --threshold 0.5 \
      --output "${outdir}/temporal_error_profile"

  run_step "${tag}_strong_event_profile" \
    python scripts/diagnose_strong_event_error_profile.py \
      --config "${config}" \
      --checkpoint "${checkpoint}" \
      --split test \
      --threshold 0.5 \
      --diameter-bins-km 0 50 100 200 500 1000 inf \
      --large-event-km 1000 \
      --lat-bin-size 5 \
      --lon-bin-size 5 \
      --output "${outdir}/strong_event_error_profile"
}

BASE_CONFIG="experiments/lead_specialist_baseline/configs/lead_specialist_unet_sst_stride5_1985.yaml"
BASE_CKPT="outputs/lead_specialist_baseline/lead_specialist_unet_sst_stride5_1985/best.pt"
if [[ -f "${BASE_CKPT}" ]]; then
  run_step "baseline_lead_specialist_amp_by_lead" \
    python scripts/diagnose_amp_by_lead.py \
      --config "${BASE_CONFIG}" \
      --checkpoint "${BASE_CKPT}" \
      --split test \
      --threshold 0.5 \
      --output outputs/lead_specialist_baseline/lead_specialist_unet_sst_stride5_1985/amp_by_lead
else
  echo "SKIP baseline_lead_specialist_amp_by_lead missing ${BASE_CKPT}" | tee -a "${LOG_DIR}/${STAMP}_summary.log"
fi

AMP_CONFIG="experiments/amp_mechanism/configs/amp_lead_head_sst_stride5_1985.yaml"
AMP_OUT="outputs/amp_mechanism/amp_lead_head_sst_stride5_1985"
AMP_RESUME_ARGS=()
if [[ -f "${AMP_OUT}/last.pt" ]]; then
  AMP_RESUME_ARGS=(--resume "${AMP_OUT}/last.pt")
fi
run_step "amp_lead_head_train" \
  env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python scripts/train.py \
    --config "${AMP_CONFIG}" \
    "${AMP_RESUME_ARGS[@]}"

if [[ -f "${AMP_OUT}/best.pt" ]]; then
  run_eval_suite "amp_lead_head" "${AMP_CONFIG}" "${AMP_OUT}/best.pt" "${AMP_OUT}"
else
  echo "SKIP amp_lead_head_eval missing ${AMP_OUT}/best.pt" | tee -a "${LOG_DIR}/${STAMP}_summary.log"
fi

ORACLE_CONFIG="experiments/amp_mechanism/configs/archive_future_wind_masking/amp_lead_head_sst_future_wind_oracle_2001.yaml"
ORACLE_OUT="outputs/amp_mechanism/amp_lead_head_sst_future_wind_oracle_2001"
if [[ -f "/home/gmm/zjj/gxy/DATA/Wind_cropped.nc" && -f "/home/gmm/zjj/gxy/DATA/SST_cropped_celsius.nc" ]]; then
  ORACLE_RESUME_ARGS=()
  if [[ -f "${ORACLE_OUT}/last.pt" ]]; then
    ORACLE_RESUME_ARGS=(--resume "${ORACLE_OUT}/last.pt")
  fi
  run_step "future_wind_oracle_train" \
    env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    python scripts/train.py \
      --config "${ORACLE_CONFIG}" \
      "${ORACLE_RESUME_ARGS[@]}"

  if [[ -f "${ORACLE_OUT}/best.pt" ]]; then
    run_eval_suite "future_wind_oracle" "${ORACLE_CONFIG}" "${ORACLE_OUT}/best.pt" "${ORACLE_OUT}"
  else
    echo "SKIP future_wind_oracle_eval missing ${ORACLE_OUT}/best.pt" | tee -a "${LOG_DIR}/${STAMP}_summary.log"
  fi
else
  echo "SKIP future_wind_oracle missing wind/SST 2001-2025 files" | tee -a "${LOG_DIR}/${STAMP}_summary.log"
fi

echo
echo "========== SUITE FINISHED =========="
echo "summary: ${LOG_DIR}/${STAMP}_summary.log"
