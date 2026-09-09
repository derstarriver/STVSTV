#!/usr/bin/env bash
set -u
set -o pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

python scripts/diagnose_wind_improvement_attribution.py \
  --base-config experiments/amp_mechanism/configs/amp_step2_future_wind_full_noamp_2001.yaml \
  --base-checkpoint outputs/amp_mechanism/amp_step2_future_wind_full_noamp_2001/best.pt \
  --base-mask none \
  --proxy-config experiments/amp_mechanism/configs/archive_proxy_ablation/amp_proxy_oracle_speed_cum_stress_day1_5_noamp_2001.yaml \
  --proxy-checkpoint outputs/amp_mechanism/amp_proxy_oracle_speed_cum_stress_day1_5_noamp_2001/best.pt \
  --proxy-mask full \
  --full-config experiments/amp_mechanism/configs/amp_step2_future_wind_full_noamp_2001.yaml \
  --full-checkpoint outputs/amp_mechanism/amp_step2_future_wind_full_noamp_2001/best.pt \
  --full-mask full \
  --split test \
  --threshold 0.5 \
  --output outputs/amp_mechanism/wind_improvement_attribution_none_proxy_full
