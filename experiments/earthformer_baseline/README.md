# EarthFormer Baseline Experiments

2026-09-07 归档状态：该目录是已完成 baseline 对照，不是当前主线。`earthformer_stv_ssta_stride3.yaml` 已移动到 `configs/archive/`，`earthformer_light_ssta_stride3.yaml` 暂留根目录作为 light 版结构参考。

This folder contains SST-only EarthFormer-style baselines. They test whether
cuboid-style space-time attention can improve long-lead and strong-tendency SST
anomaly forecasting after SimVP failed to beat the current Temporal U-Net line.

## Baselines

### EarthFormer-Light

The light version is a small diagnostic model:

```text
past 30 days SSTA
  -> CNN patch embedding
  -> local cuboid attention blocks
  -> temporal cross-attention lead decoder
  -> spatial delta decoder
  -> delta_ssta
  -> last_ssta + delta_ssta
```

The first experiment is deliberately clean:

```text
input: sst only
target: future SSTA
mode: residual
train_stride: 3
no SLA
no wind
no ODAM
no tendency-aware loss
```

This keeps the attribution focused on the EarthFormer-light backbone.

It underperformed the best stride-3 U-Net line in the first run, so it should
not be the main path.

### EarthFormer-STV

The STV version is closer to the official EarthFormer structure while staying
inside this repository's training API:

```text
past 30 days SSTA
  -> InitialEncoder: Conv2D + spatial patch embedding
  -> multi-scale encoder stages
  -> encoder memory at each spatial scale
  -> future latent initial_z from final memory
  -> top-down decoder stages
       self cuboid attention
       temporal cross-attention to matching encoder memory
       spatial upsampling to finer scale
  -> final spatial decoder
  -> delta_ssta
  -> last_ssta + delta_ssta
```

The first STV experiment is also deliberately clean:

```text
input: sst only
target: future SSTA
mode: residual
train_stride: 3
no SLA
no wind
no ODAM
no tendency-aware loss
```

## Run EarthFormer-STV

Train:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/train.py \
  --config experiments/earthformer_baseline/configs/archive/earthformer_stv_ssta_stride3.yaml
```

Test:

```bash
python scripts/test.py \
  --config experiments/earthformer_baseline/configs/archive/earthformer_stv_ssta_stride3.yaml \
  --checkpoint outputs/earthformer_baseline/earthformer_stv_ssta_stride3/best.pt
```

Diagnose:

```bash
python scripts/diagnose.py \
  --config experiments/earthformer_baseline/configs/archive/earthformer_stv_ssta_stride3.yaml \
  --checkpoint outputs/earthformer_baseline/earthformer_stv_ssta_stride3/best.pt \
  --output outputs/earthformer_baseline/earthformer_stv_ssta_stride3/diagnosis
```

## Run EarthFormer-Light

Train:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/train.py \
  --config experiments/earthformer_baseline/configs/earthformer_light_ssta_stride3.yaml
```

Test:

```bash
python scripts/test.py \
  --config experiments/earthformer_baseline/configs/earthformer_light_ssta_stride3.yaml \
  --checkpoint outputs/earthformer_baseline/earthformer_light_ssta_stride3/best.pt
```

Diagnose:

```bash
python scripts/diagnose.py \
  --config experiments/earthformer_baseline/configs/earthformer_light_ssta_stride3.yaml \
  --checkpoint outputs/earthformer_baseline/earthformer_light_ssta_stride3/best.pt \
  --output outputs/earthformer_baseline/earthformer_light_ssta_stride3/diagnosis
```

## Decision Rules

Compare against the current best stride-3 U-Net line:

```text
test RMSE: 0.4366
diagnose RMSE: 0.4476
day7 RMSE: 0.5568
strong_abs_ge_0.5C RMSE: 0.7872
strong_warming_ge_0.5C RMSE: 0.7917
```

EarthFormer-STV is worth extending only if it improves the error structure,
especially day5-day7 and strong tendency bins. Tiny overall RMSE changes without
strong-change improvement should be treated as inconclusive. If it is close to
the U-Net line but better on day5-day7 or strong tendency, the next step is to
add SLA/wind conditioning to this backbone.
