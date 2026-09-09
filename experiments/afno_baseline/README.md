# SST-AFNO Baseline

This experiment is a FourCastNet-inspired SST-only baseline. It tests whether
global Fourier token mixing can improve large-scale strong-tendency forecasts.

## Motivation

Current diagnostics show that most error comes from strong SST changes, and
most strong-event SSE comes from large events rather than small patches. The
model usually predicts the correct warming/cooling direction, but the predicted
tendency amplitude is much smaller than the true tendency. AFNO is useful to
test whether a global spectral operator can represent large-scale anomaly
evolution better than local convolution or latent recurrent baselines.

## Model

`sst_afno_stride5_1985.yaml` uses:

- pure SST input
- SSTA targets with the 1985-2018 daily climatology
- residual prediction from the last observed SST anomaly
- patch size 4, yielding about a 41x61 token grid for 161x241 input
- 8 AFNO blocks with embed dim 192
- parallel 7-day residual output
- no wind, SLA, heat flux, ODAM, or event branch

This first version is intentionally parallel multi-step. If it improves strong
events or amplitude ratio, the next version should add FourCastNet-style
one-step pretraining and two-step/autoregressive fine-tuning.

## Run

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/train.py \
  --config experiments/afno_baseline/configs/sst_afno_stride5_1985.yaml
```

```bash
python scripts/test.py \
  --config experiments/afno_baseline/configs/sst_afno_stride5_1985.yaml \
  --checkpoint outputs/afno_baseline/sst_afno_stride5_1985/best.pt
```

```bash
python scripts/diagnose.py \
  --config experiments/afno_baseline/configs/sst_afno_stride5_1985.yaml \
  --checkpoint outputs/afno_baseline/sst_afno_stride5_1985/best.pt \
  --output outputs/afno_baseline/sst_afno_stride5_1985/diagnosis
```

```bash
python scripts/diagnose_strong_event_error_profile.py \
  --config experiments/afno_baseline/configs/sst_afno_stride5_1985.yaml \
  --checkpoint outputs/afno_baseline/sst_afno_stride5_1985/best.pt \
  --split test \
  --threshold 0.5 \
  --diameter-bins-km 0 50 100 200 500 1000 inf \
  --large-event-km 1000 \
  --lat-bin-size 5 \
  --lon-bin-size 5 \
  --output outputs/afno_baseline/sst_afno_stride5_1985/strong_event_error_profile
```

Key metrics:

- day5-day7 RMSE
- strong_abs RMSE
- strong_warming and strong_cooling RMSE
- pred_true_abs_tendency_ratio
- under_amp_given_same_sign
- >=1000km event SSE fraction
