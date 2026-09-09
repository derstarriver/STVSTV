# SSTFormer-Inspired Baseline

This folder contains a pure-SST baseline inspired by SSTFormer, adapted to the
regional 7-day STV setup.

The first version deliberately keeps external variables disabled. It tests
whether a lead-stage cascade with shifted-window spatial modeling improves the
known failure modes before adding wind, SLA, or current-like physical inputs.

Key ideas:

- Forecast days are split into stages `[1-2], [3-4], [5-7]`.
- Each stage re-encodes the current 30-day window after appending prior
  predictions, approximating SSTFormer's sequential ensemble idea.
- Shifted-window attention gives local and neighboring spatial interaction.
- The decoder fuses latent features, predicted daily delta, the current SST
  state, and the last observed SST state before each residual update.

Run:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/train.py \
  --config experiments/sstformer_baseline/configs/sstformer_cascade_sst_stride5_1985.yaml
```
