# amp_mechanism Config Index

当前目录已经完成一次软归档。根目录只保留还可能直接用于判断路线的关键配置；已完成的 oracle、proxy、masking、gate/risk 试探放入 `archive_*` 子目录。

## 当前主线

| 配置 | 用途 |
|---|---|
| `amp_lead_head_sst_stride5_1985.yaml` | 纯 SST amp lead-head baseline，用作机制对照 |
| `amp_lead_head_sst_history_wind_stride5_1985.yaml` | 历史 wind 非 oracle 对照 |
| `amp_proxy_oracle_speed_cum_stress_vector_day1_5_noamp_2001.yaml` | C proxy oracle SST 上限，对应 predicted C proxy 评估时的 SST 模型 |
| `amp_step2_future_wind_full_noamp_2001.yaml` | full future wind oracle/noamp，总体上限 |
| `amp_step2_future_wind_day1_5_noamp_2001.yaml` | day1-day5 future wind oracle/noamp，判断可预测 forcing 主要窗口 |
| `future_proxy_predictor_c_day1_5_2001.yaml` | C proxy predictor，作为 predicted proxy 路线的代表性结果 |

## 已归档配置

这些配置已经完成主要结论，暂时不建议删除，但不再放在根目录。

| 路径 | 内容 |
|---|---|
| `archive_proxy_ablation/` | A/B/C/D/ABC proxy oracle 与 ABC predictor |
| `archive_future_wind_masking/` | Step1/Step2 future wind oracle 与 lead masking 非主线配置 |
| `archive_cooling_gate_stoploss/` | cooling gate、targeted proxy、cooling-risk/sign-aware 止损实验 |

## 当前推荐命令

重新运行 C proxy predictor 并评估 predicted C proxy 对 SST 的实际帮助：

```bash
cd ~/zjj/gxy/STV
CUDA_VISIBLE_DEVICES=0 bash experiments/amp_mechanism/run_c_proxy_prediction_and_sst_eval_4080.sh
```

其他已完成批处理脚本已移动到 `experiments/amp_mechanism/run_archive/`。如需复跑归档实验，优先查看 `docs/实验归档索引_2026-09-07.md` 中记录的新配置路径。
