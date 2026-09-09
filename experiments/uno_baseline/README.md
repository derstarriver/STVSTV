# U-NO-lite SST Baseline

This folder keeps the pure SST U-shaped neural-operator baseline isolated from
the previous U-Net, AFNO, latent recurrent, SLA, wind, and ODAM experiments.

The first version is intentionally small:

- Input: 30 days of SSTA, SST only.
- Step operator: U-shaped Fourier neural operator with full, half, and quarter
  spatial domains plus skip connections.
- Rollout: explicit one-day residual update repeated for 7 lead days.
- Loss: the same MSE + MAE + mild tendency-aware weighting used by the current
  SST baselines.

Run:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/train.py \
  --config experiments/uno_baseline/configs/uno_lite_sst_stride5_1985.yaml

python scripts/test.py \
  --config experiments/uno_baseline/configs/uno_lite_sst_stride5_1985.yaml \
  --checkpoint outputs/uno_baseline/uno_lite_sst_stride5_1985/best.pt

python scripts/diagnose.py \
  --config experiments/uno_baseline/configs/uno_lite_sst_stride5_1985.yaml \
  --checkpoint outputs/uno_baseline/uno_lite_sst_stride5_1985/best.pt \
  --output outputs/uno_baseline/uno_lite_sst_stride5_1985/diagnosis
```

Use the strong-event profile if the basic metrics are competitive:

```bash
python scripts/diagnose_strong_event_error_profile.py \
  --config experiments/uno_baseline/configs/uno_lite_sst_stride5_1985.yaml \
  --checkpoint outputs/uno_baseline/uno_lite_sst_stride5_1985/best.pt \
  --split test \
  --threshold 0.5 \
  --diameter-bins-km 0 50 100 200 500 1000 inf \
  --large-event-km 1000 \
  --lat-bin-size 5 \
  --lon-bin-size 5 \
  --output outputs/uno_baseline/uno_lite_sst_stride5_1985/strong_event_error_profile
```
