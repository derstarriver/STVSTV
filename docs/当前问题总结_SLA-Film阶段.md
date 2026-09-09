# 当前问题总结: SLA-Film 阶段

本文档用于记录当前 SST 预测模型在 `Temporal U-Net + SLA-Film + Signed ODAM + SST anomaly` 阶段暴露出的主要问题，并复核此前提出的 5 个判断是否成立。文档目的是为后续模型修改提供依据，避免在已经不是主要瓶颈的方向上继续做低收益微调。

## 1. 当前参考模型

当前参考配置:

```text
experiments/backbone_diagnosis/configs/temporal_unet_sla_film_signed_odam_anomaly.yaml
```

当前参考输出目录:

```text
outputs/backbone_diagnosis/temporal_unet_sla_film_signed_odam_anomaly
```

模型主线:

```text
SST anomaly residual prediction
+ Temporal U-Net 主干
+ SLA 多尺度 Film/Feature Modulation 分支
+ Signed ODAM 动力修正
```

测试与诊断结果:

```text
test.py:
  mse  = 0.2026
  rmse = 0.4390
  mae  = 0.2934

diagnose.py:
  global RMSE = 0.4501 deg C
  MAE         = 0.2934 deg C
  day1 RMSE  = 0.2653 deg C
  day7 RMSE  = 0.5609 deg C
  weak RMSE  = 0.1988 deg C
  medium RMSE = 0.3212 deg C
  strong RMSE = 0.8028 deg C
  strong warming RMSE = 0.8243 deg C
  strong cooling RMSE = 0.7801 deg C
  gradient bias = -0.01945
```

说明: `test.py` 与 `diagnose.py` 的 RMSE 计算口径略有差异。横向分析误差来源时，优先使用 `diagnose.py` 的分箱和逐 lead day 结果。

## 2. 结论总览

此前提出的 5 个问题整体成立，但需要更精确地表述:

```text
1. 强变化区域误差主导整体 RMSE: 成立，是当前最主要瓶颈。
2. 长 lead day 误差累积明显: 成立，是第二个核心瓶颈。
3. strong cooling 没被 SLA 分支解决: 成立，但不是当前绝对误差最高项；问题在于相对旧主线退化。
4. 空间锋面/沿岸细节仍偏平滑: 基本成立，当前诊断有梯度证据，区域定位还需要结合误差图。
5. 背景态/弱变化区已经不是主要瓶颈: 成立，弱变化区贡献的总平方误差很小。
```

因此，后续如果想获得更明显的整体精度提升，不应继续主要优化背景态建模，而应转向:

```text
强变化事件建模
长 lead day 稳定性
strong cooling 修正
锋面/沿岸局地细节恢复
```

## 3. 问题一: 强变化区域误差主导整体 RMSE

### 判断

成立。

当前诊断按真实变化幅度分为:

```text
weak:   |target - last_sst| < 0.2 deg C
medium: 0.2 <= |target - last_sst| < 0.5 deg C
strong: |target - last_sst| >= 0.5 deg C
```

当前结果:

| 区域 | count | RMSE deg C | MSE |
|---|---:|---:|---:|
| weak | 161,612,522 | 0.1988 | 0.0395 |
| medium | 107,988,196 | 0.3212 | 0.1032 |
| strong | 83,922,690 | 0.8028 | 0.6445 |

按 `count * MSE` 粗略分解整体平方误差贡献:

```text
weak   约 8.9%
medium 约 15.6%
strong 约 75.5%
```

这说明强变化区虽然只占约 23.7% 的有效点，却贡献了约 3/4 的总平方误差。

### 合理性

合理。RMSE 对大误差非常敏感，强变化区 RMSE 约为弱变化区的 4 倍，因此强变化区自然主导整体 RMSE。

### 对后续修改的含义

继续改善 weak/medium 区域仍然有价值，但整体 RMSE 的主要下降空间在 strong 区域。后续模块应重点关注:

```text
强升温
强降温
锋面移动
沿岸突变
风驱混合或上升流相关降温
```

当前模型在突变时仍偏保守，容易把真实的大幅变化预测成较平滑的中等变化。

## 4. 问题二: 长 lead day 误差累积明显

### 判断

成立。

逐 lead day 结果:

| lead day | RMSE deg C | MSE |
|---:|---:|---:|
| 1 | 0.2653 | 0.0704 |
| 2 | 0.3507 | 0.1230 |
| 3 | 0.4110 | 0.1690 |
| 4 | 0.4589 | 0.2106 |
| 5 | 0.4984 | 0.2484 |
| 6 | 0.5313 | 0.2822 |
| 7 | 0.5609 | 0.3146 |

误差随 lead day 增加基本单调上升。day7 RMSE 约为 day1 的 2.1 倍。

按逐 lead day 的 MSE 估算:

```text
day5-day7 贡献约 59.6% 的 lead 维度平方误差
day6-day7 贡献约 42.1%
```

### 合理性

合理。7 天预测中，前 1-3 天更多受 persistence 和短期连续性控制，模型较容易学习；5-7 天则更依赖中期动力过程、锋面位置演变、外部强迫以及误差传播。

### 对后续修改的含义

后续改动需要明确考虑 lead day:

```text
强变化事件在 day5-day7 是否被提前识别
ODAM/event 分支是否对长 lead day 有更强修正
loss 是否需要对长 lead day 轻微加权
```

但不建议只加简单 lead embedding。此前简单 lead conditioning 收益有限，说明问题不是缺少 day 编号，而是缺少对中后期演化过程的有效建模。

## 5. 问题三: strong cooling 没被 SLA 分支解决

### 判断

成立，但需要精确表述。

当前 SLA-Film 结果:

```text
strong warming RMSE = 0.8243 deg C
strong cooling RMSE = 0.7801 deg C
```

从绝对值看，strong cooling 并不是比 strong warming 更差；但是从实验演化看，SLA 分支主要改善 strong warming，对 strong cooling 出现退化。

对比此前主线:

```text
anomaly baseline strong cooling: 约 0.7286 deg C
SLA-state strong cooling:        约 0.7560 deg C
SLA-Film strong cooling:         约 0.7801 deg C
```

同时 strong warming 有改善:

```text
anomaly baseline strong warming: 约 0.8672 deg C
SLA-state strong warming:        约 0.8367 deg C
SLA-Film strong warming:         约 0.8243 deg C
```

### 合理性

合理。此前数据关系诊断显示 SLA 与 SSTA 状态结构相关性更强，而与 SSTA tendency 的直接线性关系较弱。SLA 作为背景态变量，能够帮助模型理解海洋状态和长时效背景，但它不一定能解释短期强降温过程。

强降温更可能与以下过程有关:

```text
强风混合
风应力旋度
沿岸上升流
冷水入侵
锋面移动
云量或热通量变化
```

这些过程单靠 SLA 状态背景不足以完整刻画。

### 对后续修改的含义

不建议继续单纯增强 SLA 分支。SLA-Film 已经是有效背景态模块，但它不是 strong cooling 的主要解法。

后续更合理的方向是:

```text
wind-event branch
strong cooling aware correction
warm/cool balance diagnostics
event-gated ODAM
```

wind 分支应重点服务强变化事件，尤其是 strong cooling，而不是像 SLA 一样进入背景态主干。

## 6. 问题四: 空间锋面/沿岸细节仍偏平滑

### 判断

基本成立。

当前梯度诊断:

```text
gradient bias = -0.01945
gradient RMSE = 0.1588
```

`gradient bias < 0` 表示预测 SST 场的空间梯度整体弱于真实 SST 场，说明模型仍有平滑锋面和局部细节的倾向。

同时，历史误差图观察显示，误差较大的区域经常出现在:

```text
沿岸地区
日本岛周边
锋面或强梯度区域
复杂海陆边界附近
```

### 合理性

合理，但需要保留一个限定: 当前这次 `diagnose.py` 输出主要提供了梯度统计和变化幅度分箱，没有直接给出沿岸/锋面/日本周边的数值分区表。因此“空间位置”判断需要结合误差图、gradient map 或专门的 coastal/front diagnostic。

### 对后续修改的含义

后续需要避免进一步平滑输出。可考虑:

```text
front-aware loss
gradient-aware loss
coastal/front diagnostic
局部高梯度区域修正分支
event branch 只在高风险区域开启
```

但应谨慎使用过强的梯度 loss，因为它可能增加噪声，损害 weak/medium 区域的稳定性。

## 7. 问题五: 背景态/弱变化区已经不是主要瓶颈

### 判断

成立。

当前 weak 区域:

```text
count 占比约 45.7%
RMSE = 0.1988 deg C
MSE  = 0.0395
总平方误差贡献约 8.9%
```

当前 medium 区域:

```text
count 占比约 30.5%
RMSE = 0.3212 deg C
总平方误差贡献约 15.6%
```

也就是说，weak 和 medium 合计占比约 76.2%，但只贡献约 24.5% 的总平方误差。

### 合理性

合理。SST anomaly、Temporal U-Net、SLA-Film 对背景态和普通变化区已经有明显帮助。继续优化背景态可能还能降低 MAE，但对整体 RMSE 的提升空间有限。

### 对后续修改的含义

如果目标是进一步降低整体 RMSE，主要方向不应是继续让背景态更平滑、更稳定，而应让模型在突变时更敢修正。

后续模块设计需要避免:

```text
只提升 weak/medium，却让 strong 变差
整体 MAE 降低，但 strong_abs RMSE 上升
SLA 背景态继续增强，但 strong cooling 继续退化
```

## 8. 为什么最近改动整体提升只有 0.00x

这是合理现象，不完全说明改动无效。

原因是:

```text
1. weak/medium 区域已经较好，进一步改善对整体 RMSE 贡献有限。
2. SLA-Film 主要改善 weak/medium 和 long lead，但 strong_abs 没有下降。
3. strong_abs 贡献约 75.5% 的平方误差，只要 strong_abs 不明显下降，整体 RMSE 就很难大幅下降。
4. 当前模型在强变化时仍偏保守，突变幅度跟不上真实变化。
```

因此，后续如果某个模块只带来 weak/medium 改善，整体 RMSE 大概率仍只会下降 0.00x。要获得更明显提升，需要让 strong_abs RMSE 明显下降。

## 9. 当前最重要的问题排序

按对整体 RMSE 的影响排序:

```text
第一优先级: 强变化区域预测不足
第二优先级: 长 lead day 误差累积
第三优先级: strong cooling 退化
第四优先级: 锋面/沿岸细节平滑
第五优先级: 背景态和弱变化区微调
```

其中第一和第二高度相关。很多强变化事件在 day5-day7 中表现更明显，因此后续最好设计一个同时关注强变化和 lead day 的模块。

## 10. 后续修改建议

### 10.1 保留当前有效主线

建议保留:

```text
SST anomaly
Temporal U-Net
SLA-Film
Signed ODAM
residual prediction
ocean mask
```

SLA-Film 已经证明是当前最强背景态建模方式，不建议回退。

### 10.2 下一阶段重点: wind-event branch

建议新增一个专门面向突变过程的 wind-event 分支:

```text
wind/u10/v10
+ wind_speed
+ wind curl/divergence
+ recent wind tendency
-> event encoder
-> event_gate
-> event_delta
-> pred = base_pred + ODAM + event_gate * event_delta
```

设计目标:

```text
只在强变化风险区域显著修正
重点服务 strong cooling 和 day5-day7
避免影响 weak/medium 区域
```

### 10.3 Loss 方向

可以考虑温和 tendency-aware loss，但不建议一开始权重太大:

```yaml
tendency_loss_weight: 0.2 或 0.3
tendency_loss_threshold: 0.5
```

目的不是让全图更激进，而是降低模型在强变化区过度保守的倾向。

### 10.4 诊断方向

下一步每次实验必须比较:

```text
overall RMSE
day5-day7 RMSE
strong_abs RMSE
strong_warming RMSE
strong_cooling RMSE
weak/medium 是否明显退化
gradient bias 是否接近 0
```

如果新增模块提升 overall 但 strong_abs 不降，需要谨慎判断，因为它可能只是在优化弱变化区。

## 11. 当前阶段核心判断

当前模型的主要矛盾已经不是“背景态不会预测”，而是:

```text
模型在温度快速变化过程中仍偏保守，
尤其对长 lead day、强降温、锋面/沿岸局地过程的捕捉不足。
```

因此，后续改动应从“提高背景态表达”转向“提高突变事件识别和修正能力”。
