# Wind 改善强降温实验总结

本文档总结此前围绕 `wind` 改善 SST 强降温预测所做的一系列实验。重点不是重新罗列所有日志，而是沉淀当前最可靠的判断：wind 为什么值得研究、它主要改善了什么、proxy 路线遇到了什么瓶颈，以及后续应该如何利用这些结论。

## 1. 背景问题

前期误差诊断已经基本确认，当前 SST 预测的主要瓶颈不是弱变化背景态，而是强变化区域，尤其是长 lead day 下的强升温和强降温过程。

代表性现象包括：

- `strong_abs` 区域 RMSE 远高于整体 RMSE。
- day5-day7 误差明显累积。
- 模型常常能判断一部分变化方向，但预测幅度偏保守。
- `amp_ratio` 偏低，`under_amp` 偏高，说明真实变化可能是 `1.0 C`，模型只预测到 `0.4-0.6 C`。
- 强变化误差主要来自大范围事件，不只是小尺度锋面或沿岸边界分辨率问题。

因此，wind 实验的核心问题是：

```text
未来风场是否提供了纯 SST 历史中缺失的外部强迫信息？
如果提供了，这种信息是否主要用于修正强降温？
如果真实未来 wind 不能使用，能否用可预测 proxy 近似它？
```

## 2. 早期 wind/SLA/ODAM 阶段

最早的 wind 使用方式主要体现在 ODAM 和 wind-event branch 中。

早期结论是：

- 简单把 `u10/v10/sla` 拼接进主干，收益有限。
- ODAM 把 wind/SLA 转成结构化动力 proxy，比直接拼接更合理。
- Signed ODAM 将升温修正和降温修正拆开，比单分支 gated ODAM 更稳定。
- 但这些改动大多只带来 `0.00x` 量级改善，没有从根本上解决 strong event 和 long lead 的幅度低估。

这一阶段给出的启发是：wind 不是完全无效，但普通拼接或轻量门控不足以充分利用它。后续需要更强的 oracle/消融实验来判断 wind 的真实上限。

## 3. Future Wind Oracle 实验

Future wind oracle 是整个 wind 路线中最关键的证据。它在 SST 预测时额外输入未来真实 `u10/v10`，因此不是可部署模型，而是上限诊断。

它回答的问题是：

```text
如果模型知道未来 7 天真实 wind，SST 强变化预测会不会明显变好？
```

结果显示：会明显变好，尤其是 strong cooling 和 long lead。

代表性 noamp oracle 结果：

| 模式 | overall RMSE | day7 RMSE | strong RMSE | warming RMSE | cooling RMSE |
|---|---:|---:|---:|---:|---:|
| none future wind | 0.5590 | 0.7291 | 0.9248 | 0.6277 | 1.1535 |
| full future wind | 0.4033 | 0.4925 | 0.6867 | 0.7482 | 0.6171 |

核心解释：

- full future wind 让整体 RMSE 大幅下降。
- day7 从约 `0.7291` 降到约 `0.4925`，说明未来大气强迫对长 lead 很关键。
- strong cooling 从约 `1.1535` 降到约 `0.6171`，是最明确的改善。
- strong warming 在部分口径下反而变差，说明 wind 的作用不是简单“全局增强幅度”，而是更偏向降温相关过程。

这一步证明：纯 SST 历史输入确实缺少一部分未来大气强迫信息，wind 对强降温具有明显解释力。

## 4. Future Wind Lead Masking

为了弄清楚未来 wind 哪些时效最关键，做了两类 masking：

- Step 1: eval-time masking。训练 full future wind，测试时遮蔽不同 lead。
- Step 2: train-time masking。训练和测试都只给指定 lead 的 future wind。

Step 1 的主要结果：

| mask | keep lead | overall RMSE | day7 RMSE | strong RMSE | warming RMSE | cooling RMSE |
|---|---|---:|---:|---:|---:|---:|
| full | 1-7 | 0.4033 | 0.4925 | 0.6867 | 0.7482 | 0.6171 |
| none | none | 0.5590 | 0.7291 | 0.9248 | 0.6277 | 1.1535 |
| prefix3 | 1-3 | 0.4417 | 0.5908 | 0.7524 | 0.6957 | 0.8066 |
| prefix5 | 1-5 | 0.4097 | 0.5209 | 0.6983 | 0.7292 | 0.6649 |
| suffix3 | 5-7 | 0.4977 | 0.5613 | 0.8360 | 0.6218 | 1.0103 |

结论：

- day1-day5 future wind 已经接近 full future wind。
- day1-day3 不够，说明 day4-day5 是关键过渡窗口。
- day5-day7 only 对 day7 有一定帮助，但整体和 strong cooling 远不如 day1-day5。
- wind 对 cooling 的贡献比 warming 更稳定。

这一步把后续 proxy 目标从“预测完整未来 7 天 wind”缩小为更现实的问题：

```text
优先建模 day1-day5 的 wind forcing proxy，而不是完整 day1-day7 u10/v10。
```

## 5. Future Wind Mechanism 诊断

为了理解 full wind 为什么有效，进一步比较了 `none -> full` 和 `none -> day1-day5` 的 error reduction。

`none -> full` 结果：

| event | base RMSE | oracle RMSE | relative reduction | improved ratio | base amp | oracle amp |
|---|---:|---:|---:|---:|---:|---:|
| all | 0.5578 | 0.4030 | 0.478 | 0.629 | 0.782 | 0.761 |
| strong_abs | 0.9264 | 0.6868 | 0.450 | 0.681 | 0.543 | 0.587 |
| strong_warming | 0.6321 | 0.7443 | -0.387 | 0.414 | 0.751 | 0.556 |
| strong_cooling | 1.1536 | 0.6221 | 0.709 | 0.955 | 0.301 | 0.623 |

`none -> day1-day5` 结果：

| event | base RMSE | oracle RMSE | relative reduction | improved ratio | base amp | oracle amp |
|---|---:|---:|---:|---:|---:|---:|
| all | 0.5578 | 0.4098 | 0.460 | 0.630 | 0.782 | 0.747 |
| strong_abs | 0.9264 | 0.6996 | 0.430 | 0.684 | 0.543 | 0.571 |
| strong_warming | 0.6321 | 0.7275 | -0.325 | 0.416 | 0.751 | 0.571 |
| strong_cooling | 1.1536 | 0.6696 | 0.663 | 0.959 | 0.301 | 0.570 |

机制判断：

- wind 的主要收益来自 strong cooling。
- full wind 和 day1-day5 wind 的改善模式高度相似。
- 对 cooling，oracle wind 同时提高了方向一致性和幅度表达。
- 对 warming，wind/proxy 可能带来误伤，需要后续 sign-aware 或 cooling-aware 使用。

高贡献 proxy bins 多集中在：

- cumulative speed
- cumulative stress
- cumulative stress u/v
- curl/divergence 低到中等区间下的大范围 cooling event
- lead5-lead7 的强降温误差修正

因此，wind 不是简单作为一个普通输入通道生效，而更像是在告诉模型未来是否存在持续风强迫、风应力累积和可能的降温触发条件。

## 6. Proxy Oracle 实验

由于真实预测不能输入未来真实 wind，后续尝试将 future wind 压缩成更可解释的 proxy。

尝试过的 proxy 组合包括：

| 组合 | 内容 | 目的 |
|---|---|---|
| A | speed + cumulative_stress | 检验风速和累计风应力是否足够 |
| B | speed + cumulative_stress + direction_u/v | 检验风向信息是否提供额外收益 |
| C | speed + cumulative_stress + cumulative_stress_u/v | 检验风应力方向向量是否更合适 |
| D | speed + cumulative_stress + wind-gradient alignment/projection | 检验 wind 与 SST 梯度/投影关系 |
| ABC | A+B+C 组合 | 检验显式 proxy 的综合上限 |

其中 C proxy 被保留下来，主要因为它在 oracle 情况下效果接近更复杂组合，同时更容易解释：

```text
speed
cumulative_stress
cumulative_stress_u
cumulative_stress_v
```

代表性 C proxy oracle 评估：

| 模式 | overall RMSE | day7 RMSE | strong RMSE | warming RMSE | cooling RMSE | strong amp | strong same |
|---|---:|---:|---:|---:|---:|---:|---:|
| true_proxy | 0.4132 | 0.5198 | 0.7099 | 0.7693 | 0.6430 | 0.563 | 0.891 |
| zero_proxy | 0.5306 | 0.6529 | 0.8796 | 0.6373 | 1.0734 | 0.538 | 0.754 |

结论：

- true C proxy 能保留 future wind 的大部分 cooling 信息。
- 但 true C proxy 仍不如 full future wind，说明完整 wind 中还有额外结构信息没有被 proxy 覆盖。
- proxy 对 warming 仍有误伤风险。

## 7. Predicted Proxy 实验

下一步尝试从历史 SST/wind 预测未来 C proxy，再把 predicted proxy 输入到已训练 SST 模型中。

C proxy predictor 结果：

| 范围 | speed corr | cumulative_stress corr | cumulative_stress_u corr | cumulative_stress_v corr | angle error |
|---|---:|---:|---:|---:|---:|
| all | 0.544 | 0.714 | 0.777 | 0.628 | 35.17 deg |
| strong_abs | 0.481 | 0.686 | 0.648 | 0.604 | 47.38 deg |
| strong_warming | 0.531 | 0.723 | 0.598 | 0.587 | 47.16 deg |
| strong_cooling | 0.424 | 0.675 | 0.686 | 0.618 | 47.61 deg |

SST 评估结果：

| 模式 | overall RMSE | day7 RMSE | strong RMSE | warming RMSE | cooling RMSE | strong amp | strong same |
|---|---:|---:|---:|---:|---:|---:|---:|
| true_proxy | 0.4132 | 0.5198 | 0.7099 | 0.7693 | 0.6430 | 0.563 | 0.891 |
| predicted_proxy | 0.4589 | 0.5750 | 0.8067 | 0.8804 | 0.7230 | 0.471 | 0.844 |
| zero_proxy | 0.5306 | 0.6529 | 0.8796 | 0.6373 | 1.0734 | 0.538 | 0.754 |

结论：

- predicted proxy 明显优于 zero proxy，说明历史信息中确实存在一部分可学习的 future forcing 信号。
- predicted proxy 明显弱于 true proxy，说明 proxy 预测误差会大幅吞掉 oracle 收益。
- predicted proxy 对 cooling 仍有帮助，但会明显误伤 warming。
- strong event 区域的方向角误差接近 `47 deg`，这是影响 cooling correction 的关键瓶颈。

## 8. Cooling Gate 实验

为了解决 proxy 误伤 warming 的问题，设计了 cooling-aware gate。

其基本形式是：

```text
cooling_correction = -(gate * magnitude)
final_delta = pre_cooling_delta + cooling_correction
```

gate 根据 SST 状态、lead/time 编码、proxy、基础预测 delta 等信息，学习是否需要开启降温修正。它不是人工规则，而是带监督信号的可学习模块。

Gate 诊断结果：

| 输入模式 | strong_gate | warming_gate | cooling_gate | warming_corr | cooling_corr | warming RMSE | cooling RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| true_proxy | 0.522 | 0.305 | 0.746 | 0.0313 | 0.0876 | 0.7615 | 0.6446 |
| predicted_proxy | 0.539 | 0.393 | 0.690 | 0.0380 | 0.0563 | 0.7982 | 0.7784 |
| zero_proxy | 0.373 | 0.279 | 0.469 | 0.0023 | 0.0042 | 0.6276 | 1.0728 |

解释：

- true_proxy 下，gate 能明显区分 warming/cooling，说明机制本身有效。
- predicted_proxy 下，warming_gate 偏高，cooling_corr 偏弱，说明 proxy 噪声会导致误开和修正不足。
- zero_proxy 下，gate 几乎不能凭空修正 cooling，说明真正的信息来自 future wind/proxy。

因此，cooling gate 的瓶颈不是结构完全无效，而是训练时看到 true proxy、测试时看到 predicted proxy，两者存在分布差异。

## 9. History-Future Branching 诊断

为了判断 predicted proxy 为什么难以接近 true proxy，做了 history-future branching 诊断。

该诊断比较历史 SST/wind 相似的样本，其未来 proxy/tendency 是否也相似。

全量结果：

| 范围 | same_event | opp_event | entropy | tendency_disp | query_vs_nn_tendency |
|---|---:|---:|---:|---:|---:|
| all | 0.514 | 0.485 | 0.603 | 0.0898 C | 0.0748 C |
| strong_warming | 0.516 | 0.483 | 0.601 | 0.0943 C | 0.0773 C |
| strong_cooling | 0.513 | 0.486 | 0.603 | 0.0928 C | 0.0757 C |

结论：

- 历史相似样本对应的未来 forcing 不是单一路径。
- 同样相似的历史 SST/wind，未来可能出现强风降温，也可能不出现。
- 在 MSE/MAE 训练下，模型倾向预测平均状态，因此 predicted proxy 和 SST 预测都会偏保守。

这解释了为什么 predicted proxy 不应无限死磕：问题不只是模型容量不足，也可能存在输入信息不足和未来演化分叉。

## 10. 总体结论

围绕 wind 改善强降温的实验可以归纳为五个结论。

第一，future wind 明确有效。

它对 strong cooling 和 long lead 的改善是目前最强证据之一，说明 SST 强降温过程确实受未来大气强迫影响，纯 SST 历史输入存在信息缺口。

第二，wind 的主要收益集中在 cooling。

full future wind 可以把 strong cooling RMSE 从约 `1.15` 降到约 `0.62`，但 strong warming 没有同等改善，甚至可能被误伤。因此后续使用 wind 或 proxy 时需要 sign-aware/cooling-aware 机制。

第三，day1-day5 是最关键的 future wind 窗口。

prefix5 接近 full，说明 day6-day7 future wind 不是最优先目标。对 7 天 SST 预测而言，前中期 wind forcing 的累积作用更关键。

第四，显式 proxy 有价值，但 predicted proxy 是瓶颈。

true C proxy 可以接近 full wind 的一部分收益，但 predicted C proxy 退化明显，尤其在 strong event 区域存在方向角误差和 warming/cooling 混淆。

第五，当前 predicted proxy 路线不适合作为近期主线继续重度投入。

它不是完全失败，因为 predicted proxy 仍优于 zero proxy；但收益和稳定性不足，难以支撑继续大量调参。后续如果引入更多大气变量、外部天气预报、概率建模或更强 forcing latent，再重新考虑更复杂的 proxy 路线更合理。

## 11. 对后续工作的启发

短期不建议继续在 predicted proxy 上做大量细节调参。更推荐把 wind 实验的结论转化为两条更清晰的路线。

路线一：论文复现与多变量输入。

选择像 AtmosOceanNet 这类明确使用 SST 变化预测、wind、t2m/AT、多模态融合的论文作为深度复现目标。它与我们当前结论高度一致：SST 预测不能只看背景态，必须关注 `SST 怎么变`，并引入外部大气强迫。

路线二：变量筛选和机制验证。

在扩展数据上系统检查 `t2m/msl/z500/u850/v850/heat flux/radiation` 等变量与 strong warming/cooling 的关系，先确定哪些变量真的携带强变化信号，再设计多分支或条件融合模块。

保留原则：

- wind 是重要外源变量，但单独历史 wind 不足以复现 future wind oracle 收益。
- future wind oracle 可以作为上限和诊断，不应作为最终可部署模型。
- proxy 思想可以保留，但近期不应无限死磕 predicted proxy。
- 后续多变量模型应重点验证 strong cooling、strong warming、day5-day7、amp_ratio 和 under_amp，而不只看 overall RMSE。

