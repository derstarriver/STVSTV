# 当前误差来源与 Baseline 筛选原则

本文档记录当前 SST 预测实验中已经比较稳定的误差结论，并整理后续寻找 baseline 时应重点关注的模型能力。

## 1. 当前任务与主线设定

当前任务是基于历史 30 天 SST 或多源海洋气象变量，预测未来 7 天 SST。近期主线已经从早期简化 Transformer 转向更强的 U-Net、latent recurrent、AFNO、U-NO 等 baseline 探索，并将训练数据扩展到 1985-2025 年 SST。

目前最重要的诊断结论不是“模型完全不会预测”，而是：

```text
模型通常能判断一部分变化方向，但对强变化幅度预测明显偏保守。
```

因此，后续 baseline 不能只追求更大的空间感受野或更复杂的主干，而应重点验证是否能提升：

- 长 lead day 的变化幅度保持能力；
- 夏季强升温与夏末秋初强降温的预测能力；
- 大范围强变化事件的幅度校准能力；
- 动态区，尤其黑潮延伸体及邻近海域的空间结构保持能力。

## 2. 已确认的误差来源

### 2.1 强变化区域主导整体误差

基于 strong tendency 诊断，强变化区域虽然不是所有像素的全部，但贡献了绝大部分平方误差。

以 latent ConvGRU 纯 SST baseline 为例：

- overall RMSE: 0.4644 C
- strong_abs RMSE: 0.8398 C
- strong_abs SSE fraction: 0.776
- strong_warming RMSE: 0.8801 C
- strong_cooling RMSE: 0.7961 C

这说明整体 RMSE 的主要来源不是弱变化区，而是强升温/强降温区。弱变化区已经相对稳定，继续只优化背景态或弱变化区，整体提升空间有限。

### 2.2 误差主要来自大范围强变化事件，而不是小斑块分辨率

强事件尺度误差分解显示，强变化误差的 SSE 主要集中在大尺度事件：

- strong_abs 中，直径 >=1000 km 的事件贡献约 65% 左右的强事件 SSE；
- 500-1000 km 与 200-500 km 事件也有贡献，但明显小于 >=1000 km；
- 81x121 latent 分辨率相较 41x61 没有带来明显收益。

因此，当前问题不是简单的“latent 分辨率太低导致小尺度锋面被压平”。更准确地说，模型在大范围强变化上也预测得过于保守。

### 2.3 时间误差集中在夏季和近年异常年份

时间误差诊断进一步显示，误差具有明显季节性和年份集中性。

latent ConvGRU 纯 SST baseline:

- all top months: 7, 8, 6
- strong_warming top months: 7, 6, 8
- strong_cooling top months: 8, 10, 9
- top years: 2023, 2024, 2025

SLA/wind 主线:

- all top months: 7, 8, 6
- strong_warming top months: 7, 6, 8
- strong_cooling top months: 8, 9, 10
- top years: 2025, 2023, 2024

这说明误差并非随机分布，而是集中在：

- 夏季快速升温期；
- 夏末到秋季转换期；
- 2023-2025 年等测试集后期异常年份；
- 黑潮延伸体及西边界流附近高变率海域。

### 2.4 方向判断优于幅度预测

强变化区域中，模型的 same sign ratio 不低，但 amplitude ratio 明显偏低。

latent ConvGRU:

- strong_abs amp_ratio: 0.395
- strong_abs same_sign: 0.838
- under_amp_given_same_sign: 0.935

SLA/wind 主线:

- strong_abs amp_ratio: 0.467
- strong_abs same_sign: 0.852
- under_amp_given_same_sign: 0.898

也就是说，模型很多时候知道应该升温或降温，但预测幅度只有真实幅度的约 40%-47%。即使加入 SLA/wind，幅度低估仍然明显。

这是当前最核心的问题。

### 2.5 长 lead day 误差累积明显

几乎所有模型都表现出随 lead day 增加而 RMSE 上升：

- day1 最好；
- day7 最差；
- day5-day7 是长期预测能力的关键检查区间。

当前很多并行解码模型或低分辨率 recurrent baseline 没能真正维持未来状态的变化幅度。普通 autoregressive rollout 也容易把早期偏保守的预测继续向后传播，导致长期变化进一步衰减。

## 3. 目前 baseline 尝试的结论

### 3.1 Temporal U-Net 系列

Temporal U-Net 是目前比较可靠的主线之一，尤其在加入 SSTA、SLA-FiLM、wind-event、tendency-aware loss 后，整体 RMSE 和 strong_warming 都有改善。

但问题仍然存在：

- 强变化区 RMSE 仍明显高；
- 幅度仍低估；
- 对 day5-day7 的长期变化保持仍不足；
- SLA/wind 是有效的，但提升幅度还不足以根本解决问题。

### 3.2 Latent ConvGRU / ST-LSTM

latent recurrent baseline 直接检验了“显式未来状态传播是否能解决长 lead 问题”。结果说明：

- ConvGRU 能达到接近 U-Net 纯 SST 的水平；
- ST-LSTM/PredRNN-lite 没有明显突破；
- 增大 latent 分辨率没有解决强变化幅度问题；
- recurrent 结构本身不足以解决幅度低估。

### 3.3 AFNO / FourCastNet-light

AFNO 的全局频域混合速度快，但结果没有明显改善：

- overall RMSE 偏高；
- strong_abs 和 strong_warming 没有改善；
- 仍存在过平滑和幅度低估。

这说明单纯全局空间混合不是当前主要瓶颈。

### 3.4 U-NO-lite

U-NO-lite 提供了 U-shaped Fourier operator + autoregressive rollout，但结果仍然偏弱：

- diagnose RMSE: 0.4764 C
- strong_abs RMSE: 0.8521 C
- day7 RMSE: 0.5951 C

这说明“U-shaped Fourier 主干 + 逐日 rollout”并没有自动解决强变化幅度问题。它的理论方向有启发，但当前轻量实现不适合作为主线继续深挖。

## 4. SSTFormer 论文带来的启发

论文 `Physics-guided deep learning for global sea surface temperature forecasting: Balancing accuracy and stability across timescales` 提出的 SSTFormer 与当前问题高度相关。

其关键思想包括：

### 4.1 不使用单模型长程递推，而是分阶段 sequential ensemble

SSTFormer 针对 1-15 天预测，不是用一个模型不断滚动到第 15 天，而是使用多个针对不同 lead range 的子模型级联。

这对当前任务的启发是：

```text
day1-day3、day4-day5、day6-day7 可能不应强行由同一个解码头承担。
```

可以考虑：

- 短 lead 模型负责快速局地调整；
- 长 lead 模型负责大范围异常维持；
- 不同 lead range 使用不同参数或不同 head；
- 训练目标针对各 lead range 单独优化。

### 4.2 外源动力信息短期有效，但长期可能导致漂移

论文中的 ocean current information 在 day1-day6 有明显帮助，但如果一直用于 day1-day15，长期会出现 cold drift。最佳策略是前 6 天使用 ocean current，之后关闭该输入。

这对当前任务很重要。我们已经看到 SLA/wind 主线确实改善 strong_warming，但幅度有限。后续可考虑：

- 外源变量不是“全 lead 固定使用”；
- wind/SLA/current/heat flux 应该按 lead 动态门控；
- 短期更依赖动力平流；
- 长期更依赖 SST 自身记忆、季节背景和大尺度异常维持。

### 4.3 SSTFormer 强调西边界流与黑潮区域

论文中特别分析了 Gulf Stream 和 Kuroshio 区域，认为这些区域中 ocean current 对 SST 预测贡献高，并且基线模型容易过平滑锋面和涡旋。

这与我们当前误差热点高度一致：

- 35-40N, 145-155E；
- 40-45N, 155-160E；
- 黑潮延伸体及西北太平洋高变率区。

因此，后续 baseline 或模块应重点检查这些区域，而不是只看全域平均 RMSE。

### 4.4 融合块比简单拼接更重要

SSTFormer 的 Fusion Block 融合 SST backbone 特征、最终 SST slice 和 ocean current 分支特征，用于保留空间连续性和细节结构。

这启发我们：后续多源输入不应只是把 wind/SLA 拼进主干输入，而应设计更明确的融合方式，例如：

- final SST slice skip；
- external forcing branch；
- lead-dependent fusion gate；
- residual correction head；
- 强变化区域专门 amplitude calibration。

## 5. 后续寻找 baseline 的原则

目前找 baseline 的目标应该非常明确：

```text
寻找能应对长期预测衰减和强变化幅度不足的架构。
```

不应再单纯追求“更复杂的空间主干”。合适 baseline 应具备至少部分能力：

### 5.1 Lead-range aware

模型应认识到 day1-day3 和 day5-day7 的动力机制不同。可以是：

- cascade model；
- lead-specific heads；
- staged decoder；
- short/medium/long horizon 专门模块。

### 5.2 Event/amplitude aware

模型应显式处理强变化幅度低估，例如：

- residual correction；
- amplitude calibration；
- strong-event weighted loss；
- warm/cool asymmetric head；
- 大范围事件一致性约束。

### 5.3 Physics-guided but not blindly fused

外源变量可能必要，但应控制使用方式：

- wind/current/heat flux 对短期强变化可能更重要；
- SLA/current 对西边界流区域更重要；
- heat flux/radiation 可能对夏季强升温更重要；
- 外源变量应按 lead、季节、区域动态加权。

### 5.4 Season/region conditioned

当前误差高度集中在夏季和 Kuroshio 附近，因此 baseline 应具备：

- month/day-of-year embedding；
- lead embedding；
- region/coordinate embedding；
- seasonal dynamics conditioning。

### 5.5 保持空间连续性

模型仍需避免锋面/梯度被平滑：

- U-Net skip；
- final SST slice skip；
- multi-scale decoder；
- shifted window 或 cross-window communication；
- gradient-aware diagnostics。

## 6. 当前下一步建议

短期建议：

1. 暂停继续深挖 AFNO/U-NO-lite。
2. 继续寻找或实现更贴近 SSTFormer 思路的 baseline。
3. 优先尝试纯 SST 的 lead-range aware baseline，验证分阶段预测是否改善 day5-day7。
4. 如果纯 SST 分阶段 baseline 仍无法提升 amp_ratio，再引入 wind/SLA/current/heat flux 的 lead-dependent fusion。

更具体的下一版 baseline 可以是：

```text
Pure SST/SSTA
+ Temporal U-Net 或 Swin/U-Net backbone
+ lead range 分阶段 head
+ final SST slice skip
+ month/lead embedding
+ residual amplitude calibration
```

如果该 baseline 能改善 day5-day7 与 strong_warming amp_ratio，再考虑引入外源变量：

```text
短 lead: wind/current/SLA branch
长 lead: SST memory + seasonal background
动态 gate: 根据 lead/month/region 控制外源贡献
```

## 7. 总结

当前最核心的问题已经比较清楚：

```text
误差主要来自夏季和近年异常年份的大范围强变化事件；
模型方向判断尚可，但强变化幅度明显低估；
空间分辨率和普通主干替换不是主要矛盾；
后续 baseline 应直接围绕长期预测稳定性和强事件幅度保持设计。
```

因此，找 baseline 的理念应从“找更强模型”转变为“找能解决具体误差机制的模型”。

