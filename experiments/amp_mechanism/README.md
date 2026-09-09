# Amplitude Mechanism Experiments

2026-09-07 软归档后，本目录根部只保留当前可能还会直接运行的脚本。历史批处理脚本已经移动到 `run_archive/`，历史配置已经移动到 `configs/archive_*`。

This folder focuses on the diagnosed failure mode:

```text
strong SST tendency direction is often correct, but forecast amplitude decays with lead time
```

The main pure-SST experiment uses:

- shared Temporal U-Net encoder
- short/mid/long lead-range heads
- lead/month/day-of-year conditioning
- latitude/longitude coordinate conditioning
- residual amplitude calibration: `delta_corrected = delta_base * (1 + max_scale * gate)`
- strong-tendency magnitude loss plus weak-tendency suppression

The optional oracle experiment adds future true wind as a diagnostic input. It is
not intended as a deployable model; it tests whether pure SST history has an
information ceiling for summer strong-warming events.

## Follow-up wind mechanism experiments

The first wind mechanism suites are completed and archived. Their main conclusions are:

1. Future wind oracle is strongly useful, especially for strong cooling and long leads.
2. Day1-day5 future wind is close to full future wind, while day1-day3 alone is insufficient.
3. Predicted C proxy recovers part of the oracle gain but remains much weaker than true proxy.

Currently retained root configs:

```text
configs/amp_lead_head_sst_stride5_1985.yaml
configs/amp_lead_head_sst_history_wind_stride5_1985.yaml
configs/amp_step2_future_wind_full_noamp_2001.yaml
configs/amp_step2_future_wind_day1_5_noamp_2001.yaml
configs/amp_proxy_oracle_speed_cum_stress_vector_day1_5_noamp_2001.yaml
configs/future_proxy_predictor_c_day1_5_2001.yaml
```

Current rerunnable C proxy check:

```bash
CUDA_VISIBLE_DEVICES=0 bash experiments/amp_mechanism/run_c_proxy_prediction_and_sst_eval_4080.sh
```
