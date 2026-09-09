# SimVP Baseline Experiments

2026-09-07 归档状态：该目录是已完成 baseline 对照，不是当前主线。`simvp_incepu_ssta.yaml` 和 `simvp_gsta_residual_ssta.yaml` 已在 `configs/archive/`；根目录保留 `simvp_incepu_residual_ssta.yaml` 作为代表性残差 SimVP 配置。

This folder contains clean SimVP-style SST anomaly baselines. The goal is to
test whether a stronger spatiotemporal backbone can improve long-lead and
strong-tendency prediction before adding SLA, wind, or ODAM modules back.

## Design

```text
past 30 days SSTA
  -> shared spatial CNN encoder
  -> latent temporal translator, 30 states -> 7 states
  -> shared spatial CNN decoder
  -> future 7 days SSTA
```

Implemented translators:

```text
IncepU:
  multi-scale convolutional latent translator.

gSTA:
  time-to-channel projection + large-kernel gated spatial mixing + channel MLP.
  This variant is intended to test whether stronger latent dynamics improve
  day5-day7 and strong warming/cooling events.
```

Two output modes are available:

```text
direct:
  pred_ssta = SimVP(past_ssta)

residual:
  pred_ssta = last_ssta + SimVP(past_ssta)
```

The first direct baseline is useful as a clean architecture check, but SST has
very strong persistence. The residual baseline should be the main SimVP baseline
because it preserves the last observed SSTA and lets SimVP focus on future
tendency.

The first baseline intentionally uses only `sst` as input:

```yaml
model:
  backbone_type: simvp_sst
  input_channels: [sst]
```

This keeps the baseline attribution clean. If it does not outperform the current
Temporal U-Net anomaly baseline, adding ODAM/SLA/wind on top is unlikely to be
the best next step.

## Run

Build climatology first if it has not already been generated:

```bash
python scripts/build_sst_climatology.py \
  --config experiments/simvp_baseline/configs/archive/simvp_incepu_ssta.yaml
```

Train the direct baseline:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/train.py \
  --config experiments/simvp_baseline/configs/archive/simvp_incepu_ssta.yaml
```

Train the residual baseline:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/train.py \
  --config experiments/simvp_baseline/configs/simvp_incepu_residual_ssta.yaml
```

Train the gSTA residual baseline:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/train.py \
  --config experiments/simvp_baseline/configs/archive/simvp_gsta_residual_ssta.yaml
```

Test the gSTA residual baseline:

```bash
python scripts/test.py \
  --config experiments/simvp_baseline/configs/archive/simvp_gsta_residual_ssta.yaml \
  --checkpoint outputs/simvp_baseline/simvp_gsta_residual_ssta/best.pt
```

Diagnose the gSTA residual baseline:

```bash
python scripts/diagnose.py \
  --config experiments/simvp_baseline/configs/archive/simvp_gsta_residual_ssta.yaml \
  --checkpoint outputs/simvp_baseline/simvp_gsta_residual_ssta/best.pt \
  --output outputs/simvp_baseline/simvp_gsta_residual_ssta/diagnosis
```

## Success Criteria

Compare against the current strongest SLA-Film line:

```text
test RMSE approximately 0.439
diagnose RMSE approximately 0.450
day7 RMSE approximately 0.561
strong_abs_ge_0.5C RMSE approximately 0.803
```

The SimVP baseline is worth extending if it improves day5-day7 and strong
tendency bins, not only weak-change regions.

For gSTA specifically, treat tiny overall gains as inconclusive. It is only
worth extending if it also improves the error structure:

```text
test RMSE clearly below the current best line, preferably <= 0.435
diagnose RMSE preferably <= 0.445
day7 RMSE < 0.560
strong_abs_ge_0.5C RMSE < 0.790
strong_warming_ge_0.5C RMSE < 0.820
```
