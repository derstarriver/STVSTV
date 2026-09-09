# Future Wind Step 1/2 结论简要总结

## 背景

前期 future wind oracle 实验证明，未来风场对 SST 预测有明显帮助，尤其体现在 long lead、strong event 和 strong cooling 上。当前问题已经从“wind 是否有用”转为：

```text
future wind 哪些 lead 有用？
future wind 为什么有用？
如何把 oracle wind 转化为真实可用的 future forcing proxy？
```

## Step 1: Eval-time future wind lead masking

Step 1 使用已经训练好的 full future wind oracle/noamp 模型，在测试时遮蔽不同 lead 的 future wind。它的优点是快，不需要重新训练；缺点是存在 eval-time 分布偏移。

| Mask | Keep leads | Overall RMSE | Day7 RMSE | Strong RMSE | Warming RMSE | Cooling RMSE |
|---|---|---:|---:|---:|---:|---:|
| full | 1-7 | 0.4033 | 0.4925 | 0.6867 | 0.7482 | 0.6171 |
| none | none | 0.5590 | 0.7291 | 0.9248 | 0.6277 | 1.1535 |
| prefix3 | 1-3 | 0.4417 | 0.5908 | 0.7524 | 0.6957 | 0.8066 |
| prefix5 | 1-5 | 0.4097 | 0.5209 | 0.6983 | 0.7292 | 0.6649 |
| suffix3 | 5-7 | 0.4977 | 0.5613 | 0.8360 | 0.6218 | 1.0103 |

### Step 1 结论

- Full future wind 明显优于 none，说明 SST 历史输入确实缺少未来大气强迫信息。
- `prefix5` 已经接近 `full`，说明主要有效信息来自 day1-day5。
- `prefix3` 明显弱于 `prefix5`，说明 day4-day5 是关键过渡窗口。
- `suffix3` 不够，说明 long lead 的改善不是只依赖目标 lead 附近风场，而是依赖前中期风场对 SST 演化路径的累积影响。
- Wind 对 cooling 的帮助非常显著；warming 的 eval-time 结果受分布偏移影响较大，不能单独据此判断 wind 对 warming 无用。

## Step 2: Train-time future wind lead masking

Step 2 在训练和测试时都固定相同的 future wind lead mask，用于验证 Step 1 的结论，避免 eval-time 分布偏移。

| 实验 | Keep leads | Overall RMSE | Day7 RMSE | Strong RMSE | Warming RMSE | Cooling RMSE |
|---|---|---:|---:|---:|---:|---:|
| full | 1-7 | 0.4030 | 0.4918 | 0.6868 | 0.7443 | 0.6221 |
| day1-5 only | 1-5 | 0.4113 | 0.5169 | 0.6991 | 0.7596 | 0.6307 |
| day1-3 only | 1-3 | 0.4280 | 0.5467 | 0.7382 | 0.8061 | 0.6609 |
| day5-7 only | 5-7 | 0.4395 | 0.5197 | 0.7632 | 0.8060 | 0.7164 |
| day4-5 only | 4-5 | 0.4362 | 0.5375 | 0.7570 | 0.8162 | 0.6908 |

### Step 2 结论

- Train-time 结果正式确认：day1-day5 future wind 已经接近 full future wind。
- day1-day3 不够，day4-day5 对 strong event 和 long lead 有明显补充价值。
- day5-day7 only 对 day7 有一定帮助，但整体和 strong event 不如 day1-day5，说明前中期风场过程更关键。
- day4-day5 only 单独有信息，但缺少 day1-day3 时仍明显弱于 day1-day5。
- 即使在 full future wind 下，strong event 仍存在幅度低估：strong_abs amp_ratio 约 0.587，under_amp 约 0.836，说明 wind 改善了预测但没有完全解决保守幅度问题。

## 当前判断

Step 1/2 共同说明：

```text
future wind 的主要有效窗口是 day1-day5；
day4-day5 是关键过渡窗口；
day5-day7 不是最优先的 proxy 目标；
wind 对 cooling 的解释力强于 warming；
未来模块不应盲目预测完整 u10/v10，而应先分析 wind 的有效物理 proxy。
```

## 对 Step 3 的启示

下一步不应直接设计复杂 wind 分支，而应先做 future wind 机制诊断，判断 oracle wind 的收益到底来自哪些 proxy：

```text
wind_speed
wind_speed anomaly
cumulative wind_speed
wind_speed tendency
strong-wind event probability
curl / divergence
wind direction / projected wind
cooling-forcing score
```

如果机制诊断显示 day1-day5 或 day4-day5 的某类 proxy 与 error reduction 高度相关，则 Step 3 应优先设计：

```text
history SST/wind -> future day1-day5 forcing proxy -> SST forecast
```

而不是优先预测完整 future wind day1-day7。
