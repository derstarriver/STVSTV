# Latent Recurrent Baseline

2026-09-07 归档后，根 `configs/` 只保留代表性 ConvGRU 配置。高分辨率 ConvGRU 和 ST-LSTM/PredRNN-lite 配置已移动到 `configs/archive/`，用于历史复查而不是当前主线。

This folder isolates a pure-SST recurrent backbone test.

## Motivation

The current best U-Net family improves the overall score, but strong-change regions and lead days 5-7 remain the main error source. This baseline tests a specific hypothesis: the parallel decoder may not propagate future states explicitly enough. The model therefore encodes the 30-day SST anomaly sequence into a low-resolution latent grid, rolls that latent state forward for 7 steps with ConvGRU, and decodes each future latent state as an SST anomaly residual.

## Model

- input: 30 days of SST anomaly only
- spatial encoder: shared CNN encoder, downsampled to about one quarter resolution
- temporal core: 2-layer ConvGRU in latent space
- rollout: autoregressive latent rollout for 7 future steps
- decoder: shared CNN decoder with last-observed-frame skips
- output: 7 residual frames added to the last observed SST anomaly

No SLA, wind, ODAM, or heat-budget branch is used in the first version. This keeps the experiment focused on backbone capacity for long-lead dynamics.

## Run

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python experiments/backbone_diagnosis/train_capacity_probe.py \
  --config experiments/latent_recurrent_baseline/configs/latent_convgru_sst_stride5_1985.yaml
```

```bash
python scripts/test.py \
  --config experiments/latent_recurrent_baseline/configs/latent_convgru_sst_stride5_1985.yaml \
  --checkpoint outputs/latent_recurrent_baseline/latent_convgru_sst_stride5_1985/best.pt
```

```bash
python scripts/diagnose.py \
  --config experiments/latent_recurrent_baseline/configs/latent_convgru_sst_stride5_1985.yaml \
  --checkpoint outputs/latent_recurrent_baseline/latent_convgru_sst_stride5_1985/best.pt \
  --output outputs/latent_recurrent_baseline/latent_convgru_sst_stride5_1985/diagnosis
```

## What To Compare

Primary comparison should be against the pure-SST extended-data U-Net:

- `outputs/backbone_diagnosis/temporal_unet_sst_only_signed_odam_anomaly_stride5_1985`
- diagnose RMSE: about 0.4682 C
- day7 RMSE: about 0.5888 C
- strong-change RMSE: about 0.8479 C

If this baseline lowers day5-day7 or strong-change RMSE without hurting weak-change RMSE badly, it supports continuing toward a PredRNN-style ST-LSTM or memory-decoupled latent recurrent model.

## Step 1B: Higher-Resolution ConvGRU

The event-scale diagnosis showed that many strong SST tendency patches are smaller than one 21x31 or 41x61 latent cell. These two configs keep the pure-SST ConvGRU baseline but raise the recurrent latent grid to about 81x121.

4080-oriented light probe:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python experiments/backbone_diagnosis/train_capacity_probe.py \
  --config experiments/latent_recurrent_baseline/configs/archive/latent_convgru_sst_stride5_1985_81x121_light.yaml
```

A6000-oriented stronger probe:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python experiments/backbone_diagnosis/train_capacity_probe.py \
  --config experiments/latent_recurrent_baseline/configs/archive/latent_convgru_sst_stride5_1985_81x121_strong.yaml
```

Test either run by replacing `<name>` with `latent_convgru_sst_stride5_1985_81x121_light` or `latent_convgru_sst_stride5_1985_81x121_strong`:

```bash
python scripts/test.py \
  --config experiments/latent_recurrent_baseline/configs/archive/<name>.yaml \
  --checkpoint outputs/latent_recurrent_baseline/<name>/best.pt
```

```bash
python scripts/diagnose.py \
  --config experiments/latent_recurrent_baseline/configs/archive/<name>.yaml \
  --checkpoint outputs/latent_recurrent_baseline/<name>/best.pt \
  --output outputs/latent_recurrent_baseline/<name>/diagnosis
```

## Step 2: PredRNN-Lite

`latent_stlstm_sst_stride5_1985.yaml` keeps the same pure-SST/SSTA setup but replaces ConvGRU with a lightweight ST-LSTM core:

- lower latent grid: 3 downsampling stages, about 21x31 for 161x241 input
- temporal memory C: per recurrent layer
- spatiotemporal memory M: shared memory flowing through layers and time
- no memory-decoupling loss yet
- no reverse scheduled sampling yet

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python experiments/backbone_diagnosis/train_capacity_probe.py \
  --config experiments/latent_recurrent_baseline/configs/archive/latent_stlstm_sst_stride5_1985.yaml
```

```bash
python scripts/test.py \
  --config experiments/latent_recurrent_baseline/configs/archive/latent_stlstm_sst_stride5_1985.yaml \
  --checkpoint outputs/latent_recurrent_baseline/latent_stlstm_sst_stride5_1985/best.pt
```

```bash
python scripts/diagnose.py \
  --config experiments/latent_recurrent_baseline/configs/archive/latent_stlstm_sst_stride5_1985.yaml \
  --checkpoint outputs/latent_recurrent_baseline/latent_stlstm_sst_stride5_1985/best.pt \
  --output outputs/latent_recurrent_baseline/latent_stlstm_sst_stride5_1985/diagnosis
```
