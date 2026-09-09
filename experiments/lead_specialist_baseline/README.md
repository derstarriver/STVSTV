# Lead-Range Specialist Baseline

This baseline tests whether the main difficulty is caused by treating all lead
days with one shared decoder.

The model is pure SST/SSTA and splits the forecast horizon into independent
specialist subnetworks:

- stage 1: day1-day2
- stage 2: day3-day4
- stage 3: day5-day7

Each stage owns a separate Temporal U-Net backbone. Predictions from earlier
stages are normalized and appended back to the 30-day input window before the
next specialist runs. The final stage has a larger base width by default because
our diagnostics show the day5-day7 range is the hardest part.

Run:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/train.py \
  --config experiments/lead_specialist_baseline/configs/lead_specialist_unet_sst_stride5_1985.yaml
```
