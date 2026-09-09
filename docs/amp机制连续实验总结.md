# Amp 机制连续实验总结

## 1. 背景与目的

当前一系列诊断已经把主要问题收敛到一个核心矛盾：

> 模型在强变化区域的方向判断并非完全失败，但预测幅度系统性偏保守；这种问题在强升温、夏季、长 lead day 以及黑潮延伸体附近更明显。

因此本轮连续实验不再继续横向更换 backbone，而是围绕两个问题展开：

1. 纯 SST 输入下，能否通过 lead 分段预测头、季节/lead 条件、幅度校准和强变化幅度损失改善强变化预测。
2. 如果加入未来真实 wind 作为 oracle 信息，强变化和长 lead 是否显著改善，从而判断纯 SST 是否存在信息上限。

需要注意：本轮日志中包含很多命令步骤，包括 train、test、diagnose、amp_by_lead、temporal_profile、strong_event_profile。为了便于整理，本文按六个实验/诊断单元总结。

## 2. 实验一：旧 lead-specialist 模型的 amp-by-lead 诊断

### 目的

该实验没有训练新模型，而是对已有的 `lead_specialist_unet_sst_stride5_1985` 做幅度随 lead day 的诊断。

主要想回答：

- 旧模型在 day1-day7 上到底是方向错，还是幅度偏小。
- 强升温和强降温是否存在不对称问题。
- 后续 amp 机制是否真的有针对性。

### 关键结果

`all` 区域：

| lead | amp_ratio | under_amp |
|---|---:|---:|
| day1 | 0.308 | 0.814 |
| day2 | 0.390 | 0.778 |
| day3 | 0.527 | 0.713 |
| day4 | 0.609 | 0.671 |
| day5 | 0.656 | 0.654 |
| day6 | 0.688 | 0.644 |
| day7 | 0.712 | 0.637 |

`strong_abs` 区域：

| lead | amp_ratio | under_amp |
|---|---:|---:|
| day1 | 0.130 | 1.000 |
| day4 | 0.400 | 0.929 |
| day7 | 0.547 | 0.835 |

`strong_warming` 区域：

| lead | amp_ratio | under_amp |
|---|---:|---:|
| day1 | 0.129 | 1.000 |
| day4 | 0.359 | 0.956 |
| day7 | 0.467 | 0.897 |

`strong_cooling` 区域：

| lead | amp_ratio | under_amp |
|---|---:|---:|
| day1 | 0.130 | 1.000 |
| day4 | 0.449 | 0.901 |
| day7 | 0.636 | 0.778 |

### 分析

这个结果说明旧模型确实存在非常明确的幅度低估：

- 强变化区 day1 几乎全部低估，`under_amp` 接近 1。
- strong warming 比 strong cooling 更保守，day7 的 amp_ratio 只有 `0.467`，而 cooling 是 `0.636`。
- amp_ratio 随 lead day 上升，但这不代表长 lead 更好，因为长 lead 的真实累计变化幅度更大，绝对误差仍然会积累。

因此，当前问题更准确地说不是“幅度比例随 lead 衰减”，而是：

> 所有 lead 的强变化幅度都偏保守；长 lead 的真实变化更大，所以长 lead 的绝对误差更严重。

### 结论

旧模型提供了清晰基准：后续机制如果有效，应至少提高 strong_warming / strong_abs 的 amp_ratio，并降低 under_amp，同时不能明显伤害 weak 区域。

## 3. 实验二：纯 SST amp-lead-head 模型训练过程

### 目的

该实验训练新的纯 SST 机制模型：

```text
历史 SST/SSTA
-> shared Temporal U-Net backbone
-> short/mid/long lead-range heads
-> lead/month/day-of-year/coordinate conditioning
-> amplitude calibration
-> residual rollout output
```

对应配置：

```text
experiments/amp_mechanism/configs/amp_lead_head_sst_stride5_1985.yaml
```

设计目的：

- 用 short/mid/long heads 减少单一输出头对不同 lead 的平均化。
- 用 lead/month/day-of-year 条件让模型知道预测时效和季节。
- 用 amplitude calibration 显式放大 residual。
- 用 strong amplitude loss 针对强变化幅度低估。
- 用 weak suppression 限制弱变化区误放大。

### 训练结果

数据规模：

```text
Train samples: 2477
Val samples: 1090
```

训练过程：

| epoch | train_rmse_C | val_rmse_C | val_loss |
|---|---:|---:|---:|
| 1 | 0.4510 | 0.4810 | 0.4249 |
| 5 | 0.3622 | 0.4605 | 0.3984 |
| 9 | 0.3376 | 0.4519 | 0.3916 |
| 13 | 0.3254 | 0.4506 | 0.3884 |
| 15 | 0.3194 | 0.4463 | 0.3871 |
| 17 | 0.3161 | 0.4481 | 0.3868 |
| 24 | 0.2980 | 0.4548 | 0.3915 |

最终早停：

```text
Early stopping triggered at epoch 24
```

### 分析

训练集 RMSE 从 `0.4510` 降到 `0.2980`，但验证 RMSE 主要停留在 `0.446-0.46` 左右。这说明：

- 模型容量足够拟合训练集。
- 过拟合仍然明显。
- amplitude loss 使训练目标更复杂，但没有自然提升泛化。
- 纯 SST 输入下，模型可能缺少决定强变化发生位置和幅度的外部信息。

### 结论

纯 SST amp-head 训练是成功完成的，但训练曲线显示它不是一个自然更强的 baseline。它更像是一个机制验证模型：可以尝试修正幅度，但泛化不足。

## 4. 实验三：纯 SST amp-lead-head 整体测试与常规误差诊断

### 目的

该实验评估纯 SST amp-head 模型的最终预测精度，并与之前主线结果比较。

### 关键结果

`scripts/test.py`：

```text
mse: 0.2315
rmse: 0.4698
mae: 0.3162
loss: 0.4110
```

`scripts/diagnose.py`：

```text
overall RMSE: 0.4811 C
MAE: 0.3162 C
Persistence RMSE: 0.5723 C
RMSE improvement vs persistence: 15.93%
mean pred / target SST: 22.0514 / 22.1061 C
best lead day: day1, 0.2722 C
worst lead day: day7, 0.6106 C
gradient bias: -0.039512
weak RMSE: 0.2457 C
strong RMSE: 0.8298 C
```

### 分析

与当前更强的主线模型相比，这个结果偏弱：

- 整体 RMSE 没有提升。
- day7 RMSE 达到 `0.6106`，长 lead 仍然较差。
- weak 区域 RMSE `0.2457`，比此前一些模型明显更差，说明幅度机制伤害了弱变化区。
- strong RMSE `0.8298`，强变化仍未解决。
- gradient bias `-0.039512`，说明空间梯度仍偏弱，且比部分旧模型更严重。

### 结论

纯 SST amp-head 没有成为更好的整体模型。它的价值在于证明：

> 只靠幅度校准和强变化 loss 可以改变预测幅度，但如果没有足够的动力信息，模型会出现误放大和弱区损伤。

## 5. 实验四：纯 SST amp-lead-head 的幅度、时间和强事件诊断

### 目的

该实验进一步观察纯 SST amp-head 是否真的改变了强变化幅度低估问题。

使用诊断：

- `diagnose_amp_by_lead.py`
- `diagnose_temporal_error_profile.py`
- `diagnose_strong_event_error_profile.py`

### 幅度随 lead 结果

`strong_abs`：

| lead | amp_ratio | under_amp |
|---|---:|---:|
| day1 | 0.197 | 0.999 |
| day4 | 0.457 | 0.888 |
| day7 | 0.597 | 0.787 |

`strong_warming`：

| lead | amp_ratio | under_amp |
|---|---:|---:|
| day1 | 0.203 | 0.999 |
| day4 | 0.436 | 0.892 |
| day7 | 0.524 | 0.836 |

`strong_cooling`：

| lead | amp_ratio | under_amp |
|---|---:|---:|
| day1 | 0.190 | 1.000 |
| day4 | 0.483 | 0.885 |
| day7 | 0.678 | 0.745 |

### 时间/事件诊断结果

```text
overall RMSE: 0.4811 C
all amp_ratio: 0.707
all same_sign: 0.681
all under_amp: 0.629

strong_abs RMSE: 0.8298 C
strong_abs SSE_frac: 0.706
strong_abs amp_ratio: 0.496
strong_abs same_sign: 0.818
strong_abs under_amp: 0.858

strong_warming RMSE: 0.9164 C
strong_warming SSE_frac: 0.437
strong_warming amp_ratio: 0.453
strong_warming same_sign: 0.773
strong_warming under_amp: 0.883

strong_cooling RMSE: 0.7299 C
strong_cooling SSE_frac: 0.269
strong_cooling amp_ratio: 0.546
strong_cooling same_sign: 0.865
strong_cooling under_amp: 0.836
```

高误差月份与区域：

```text
strong_warming top months: 7, 6, 8
strong_cooling top months: 8, 10, 9
top regions: 35-40N,145-155E; 40-45N,150-160E
```

### 分析

这个实验给出了非常关键的机制判断：

1. 幅度机制确实起作用。
   相比旧 lead-specialist，strong_abs / strong_warming / strong_cooling 的 amp_ratio 都有所提高。

2. 但整体误差没有下降。
   说明“幅度变大”不是充分条件。只有在方向、位置、时机都基本正确时，幅度放大才会降低误差。

3. strong warming 仍然最困难。
   strong_warming 的 `same_sign=0.773`，低于 cooling 的 `0.865`；同时 `under_amp=0.883`，说明升温既更容易方向/位置不准，也更容易幅度不足。

4. cooling 相对更容易被改善。
   strong_cooling RMSE `0.7299`，比 warming 好很多，说明模型对降温事件的时空结构或动力线索更容易从 SST 历史中推断。

### 结论

纯 SST 幅度机制验证了问题方向，但没有解决最终指标。原因不是 amp 机制完全无效，而是纯 SST 缺少可靠判断强变化触发条件的信息。

## 6. 实验五：future wind oracle 训练、测试与整体诊断

### 目的

该实验是诊断性 oracle，不是最终可部署模型。

它向模型提供未来真实 wind，目的是回答：

> 如果模型知道未来风场，强变化和长 lead 是否会明显改善？

如果改善明显，说明纯 SST 历史输入存在信息上限，后续必须重视外源动力/热通量变量。

对应配置：

```text
experiments/amp_mechanism/configs/amp_lead_head_sst_future_wind_oracle_2001.yaml
```

### 训练结果

数据规模：

```text
Train samples: 1308
Val samples: 1090
```

训练过程：

| epoch | train_rmse_C | val_rmse_C | val_loss |
|---|---:|---:|---:|
| 1 | 0.4464 | 0.4245 | 0.3457 |
| 4 | 0.3923 | 0.4076 | 0.3186 |
| 8 | 0.3756 | 0.3907 | 0.3047 |
| 13 | 0.3631 | 0.3879 | 0.2963 |
| 16 | 0.3561 | 0.3825 | 0.2907 |
| 19 | 0.3497 | 0.3809 | 0.2928 |
| 23 | 0.3422 | 0.3952 | 0.2995 |

最终早停：

```text
Early stopping triggered at epoch 23
```

### 测试与诊断结果

`scripts/test.py`：

```text
mse: 0.1650
rmse: 0.4006
mae: 0.2670
loss: 0.3107
```

`scripts/diagnose.py`：

```text
overall RMSE: 0.4062 C
MAE: 0.2670 C
Persistence RMSE: 0.5723 C
RMSE improvement vs persistence: 29.02%
mean pred / target SST: 22.0652 / 22.1061 C
best lead day: day1, 0.2612 C
worst lead day: day7, 0.4932 C
gradient bias: -0.034116
weak RMSE: 0.2331 C
strong RMSE: 0.6755 C
```

### 分析

这个结果非常重要：

- future wind oracle 的整体 RMSE 从纯 SST amp-head 的 `0.4811` 降到 `0.4062`。
- day7 从 `0.6106` 降到 `0.4932`。
- strong RMSE 从 `0.8298` 降到 `0.6755`。
- 即使训练样本更少，效果仍然明显更好。

这说明 wind 提供的信息不是微弱补充，而是对强变化和长 lead 有实质帮助。

### 结论

future wind oracle 基本证明：

> 当前强变化与长 lead 的瓶颈，不只是 backbone 表达能力不足，而是纯 SST 历史输入本身缺少关键未来动力信息。

## 7. 实验六：future wind oracle 的幅度、时间和强事件诊断

### 目的

该实验进一步分析 future wind oracle 为什么变好：

- 是幅度变大了吗？
- 是方向更准了吗？
- strong warming 是否也改善？
- 高误差月份和区域是否发生变化？

### 幅度随 lead 结果

`strong_abs`：

| lead | amp_ratio | under_amp |
|---|---:|---:|
| day1 | 0.323 | 0.980 |
| day4 | 0.625 | 0.795 |
| day7 | 0.701 | 0.745 |

`strong_warming`：

| lead | amp_ratio | under_amp |
|---|---:|---:|
| day1 | 0.302 | 0.996 |
| day4 | 0.606 | 0.805 |
| day7 | 0.663 | 0.775 |

`strong_cooling`：

| lead | amp_ratio | under_amp |
|---|---:|---:|
| day1 | 0.350 | 0.958 |
| day4 | 0.648 | 0.785 |
| day7 | 0.744 | 0.719 |

### 时间/事件诊断结果

```text
overall RMSE: 0.4062 C
all amp_ratio: 0.820
all same_sign: 0.735
all under_amp: 0.580

strong_abs RMSE: 0.6755 C
strong_abs SSE_frac: 0.656
strong_abs amp_ratio: 0.632
strong_abs same_sign: 0.895
strong_abs under_amp: 0.795

strong_warming RMSE: 0.7327 C
strong_warming SSE_frac: 0.392
strong_warming amp_ratio: 0.604
strong_warming same_sign: 0.877
strong_warming under_amp: 0.814

strong_cooling RMSE: 0.6109 C
strong_cooling SSE_frac: 0.264
strong_cooling amp_ratio: 0.665
strong_cooling same_sign: 0.915
strong_cooling under_amp: 0.775
```

高误差月份与区域：

```text
strong_warming top months: 7, 6, 8
strong_cooling top months: 8, 9, 10
top regions: 35-40N,140-155E; 40-45N,150-160E
```

### 分析

future wind oracle 的提升来自两个方面：

1. 幅度更接近真实变化。
   strong_abs amp_ratio 从纯 SST amp-head 的 `0.496` 提高到 `0.632`。

2. 方向一致率明显提升。
   strong_abs same_sign 从 `0.818` 提高到 `0.895`。

这说明 wind 不是简单让模型“放大”，而是同时帮助模型判断：

- 哪里会发生强变化；
- 强变化朝升温还是降温；
- 长 lead 的累计变化该维持多大幅度。

但 oracle 仍然没有完全解决问题：

- strong_warming RMSE 仍有 `0.7327`。
- strong_warming under_amp 仍有 `0.814`。
- gradient bias 仍为负，说明锋面/细节仍偏平滑。
- 高误差月份和区域没有根本变化，说明这些区域本身确实是任务难点。

### 结论

future wind oracle 是目前最强的证据：外源动力信息对当前任务非常关键。它没有完全解决强变化，但已经把整体和 strong event 指标显著推低。

## 8. 横向对比

| 实验对象 | overall RMSE | day7 RMSE | strong RMSE | strong warming RMSE | strong cooling RMSE | 主要结论 |
|---|---:|---:|---:|---:|---:|---|
| lead-specialist 旧模型 | 0.4666 | 未在本轮常规输出 | 0.8275 | 0.9060 | 0.7381 | cooling 较好，warming 仍差，幅度低估严重 |
| pure SST amp-head | 0.4811 | 0.6106 | 0.8298 | 0.9164 | 0.7299 | 幅度被放大，但整体变差，弱区受损 |
| future wind oracle | 0.4062 | 0.4932 | 0.6755 | 0.7327 | 0.6109 | 大幅改善，证明 wind/外源动力信息关键 |

## 9. 总体结论

本轮六个实验/诊断单元给出的结论比较清楚：

1. 当前主要问题仍是强变化幅度低估。
   旧模型、纯 SST amp-head 和 oracle 都显示 strong event 的 under_amp 仍然偏高。

2. 纯 SST 下显式放大 residual 不足以提高最终指标。
   amp-head 的 amp_ratio 提高了，但 RMSE 变差，说明模型缺少判断强变化位置、方向和触发条件的信息。

3. strong warming 是最困难部分。
   多数模型对 cooling 的改善更明显，而 warming 的 RMSE 和 under_amp 更高。

4. future wind oracle 的改善非常大。
   这说明风场信息对强变化和长 lead 有实质贡献，也说明继续只在纯 SST backbone 上横向搜索，收益可能有限。

5. 当前不是完全停止 backbone 探索，而是应该改变搜索方式。
   后续 baseline 应该围绕“强变化幅度维持”和“外源动力条件建模”设计，而不是单纯换一个普通时空网络。

## 10. 下一步建议

建议下一阶段按以下优先级推进。

### 10.1 future wind oracle 消融

保留未来 wind 输入，关闭 amplitude loss 和 amplitude calibration：

```text
future wind + no amplitude calibration + no amplitude loss
```

目的：

- 判断 `0.4062` 的提升主要来自 wind，还是来自 amp-head 机制。
- 如果关闭 amp 后仍接近 `0.406`，说明 wind 是主因。
- 如果退回 `0.46-0.48`，说明 amp-head 和 wind 有强耦合。

### 10.2 历史 wind 非 oracle 实验

使用真实可获得的历史 wind，而不是未来 wind：

```text
历史 30 天 SST + 历史 30 天 u10/v10
```

可逐步加入：

```text
wind_speed
7/14 天 wind tendency
curl/divergence
lead-conditioned wind branch
```

目的：

- 判断历史 wind 是否足够预测强变化。
- 如果有效，可以正式走多变量路线。
- 如果无效而 future wind oracle 很强，说明未来大气强迫是关键瓶颈。

### 10.3 强变化事件专门建模

如果历史 wind 只能小幅提升，可以考虑：

- strong-event detector；
- event mask auxiliary loss；
- strong warming/cooling 分支；
- 大范围强变化区域的幅度校准；
- 按季节和区域的专家头。

但这些应建立在 wind 消融结果之后，避免继续盲目堆模块。

## 11. 最终判断

本轮最重要的阶段结论是：

> 纯 SST 输入下，模型已经能学到一部分趋势，但对强变化的触发机制、方向和幅度仍然信息不足。future wind oracle 的显著提升表明，下一阶段应从“继续寻找普通纯 SST backbone”转向“验证可用外源动力信息，并设计能利用这些信息的强变化预测机制”。

