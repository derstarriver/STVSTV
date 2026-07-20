# ODAM 模块说明

本文档记录当前项目中 ODAM 的设计动机、代码实现、数据流、诊断结果、已尝试改动以及后续改进方向。这里的 ODAM 指当前项目里的动力学辅助变量建模模块，不是论文原始热通量模块的严格复现，而是基于论文 Auxiliary Variable Modeling 思想，用 wind/SLA 构建的动力学辅助模块。

## 1. 设计动机

论文 STVFormer 的关键思想可以理解为：

```text
不要只把辅助变量简单拼接到输入里，
而是让辅助变量通过一个专门的模块学习对 SST 预测有物理意义的修正。
```

论文中使用热通量构建热力学物理模块，服务于 SST 变化预测。当前项目暂时没有完整热通量数据，因此用 wind 和 SLA 构造动力学辅助模块，目标是让模型学习：

```text
风场、海表高度异常、动力梯度等信息
如何影响未来 SST anomaly 的升温/降温变化。
```

因此，当前 ODAM 的定位不是主预测器，而是：

```text
SST/SSTA 主分支之外的动力学修正器。
```

## 2. 当前主线模型中的 ODAM 位置

当前最有效主线是：

```text
Temporal U-Net + Signed ODAM + SST anomaly
```

完整预测流程为：

```text
原始 SST
-> 减去训练集日气候态
-> 得到 SSTA

输入过去 30 天:
SSTA + u10 + v10 + SLA

SSTA 主分支:
Temporal U-Net 编码历史 SSTA
-> base_delta

ODAM 动力学分支:
根据 SSTA、wind、SLA 构造动力学 proxy
-> Temporal U-Net 编码动力信息
-> warm/cool 动力学修正

最终:
pred_ssta = last_ssta + base_delta + odam_contribution
pred_sst  = pred_ssta + future_climatology
```

公式为：

```text
pred_ssta = last_ssta + base_delta + warm_contribution - cool_contribution
```

其中：

```text
base_delta:
  SST/SSTA 主分支预测的基础未来变化。

warm_contribution:
  ODAM 预测的升温修正。

cool_contribution:
  ODAM 预测的降温修正。

odam_contribution:
  warm_contribution - cool_contribution。
```

## 3. 代码位置

当前 ODAM 相关代码主要在：

```text
src/stv/model.py
  Transformer 主干版本的 ODAM。

src/stv/unet_model.py
  Temporal U-Net 主干版本的 ODAM，目前主线使用该版本。

src/stv/engine.py
  ODAM 相关 loss 和 warm/cool balance 正则。

scripts/diagnose_odam_internal.py
  ODAM 内部诊断脚本。
```

当前通过模型工厂创建模型：

```text
src/stv/model_factory.py
```

配置中使用：

```yaml
model:
  backbone_type: temporal_unet
  prediction_mode: signed_gated_residual
  use_dynamics: true
```

即可启用当前主线的 Temporal U-Net + Signed ODAM。

## 4. ODAM 的输入

当前模型输入通道为：

```text
sst: 当前主线中实际为 SSTA
u10: 10m zonal wind
v10: 10m meridional wind
sla: sea level anomaly
```

需要注意：

```text
SST anomaly 只作用于 SST 通道；
wind 和 SLA 当前仍保持原始标准化输入逻辑。
```

在 `src/stv/unet_model.py` 中，ODAM 不只是直接使用 u10/v10/sla，而是构造一组动力学 proxy。

## 5. 动力学 proxy

当前 Temporal U-Net ODAM 分支构造 10 个动力学 proxy：

```text
u10
v10
sla
wind_speed
wind_curl
wind_div
sla_grad
u_geo
v_geo
adv_proxy
```

含义如下：

```text
wind_speed:
  sqrt(u10^2 + v10^2)
  表示风速强度。

wind_curl:
  dv/dx - du/dy
  表示风场旋度 proxy。

wind_div:
  du/dx + dv/dy
  表示风场辐散/辐合 proxy。

sla_grad:
  sqrt((dSLA/dx)^2 + (dSLA/dy)^2)
  表示海表高度异常梯度强度。

u_geo, v_geo:
  根据 SLA 梯度构造的地转流 proxy。

adv_proxy:
  -(u_geo * dSSTA/dx + v_geo * dSSTA/dy)
  表示由 SLA proxy 推断的平流项。
```

这些 proxy 并不是严格物理量的完整计算，而是给神经网络提供更接近动力学过程的结构化提示，避免 wind/SLA 只是普通拼接通道。

## 6. Gated ODAM 与 Signed ODAM

项目中曾尝试两类 ODAM。

### 6.1 单分支 Gated ODAM

单分支形式：

```text
pred = last_sst + base_delta + gate * dyn_delta
```

其中：

```text
gate:
  控制 ODAM 修正强度。

dyn_delta:
  单个动力学修正量，可以为正也可以为负。
```

该版本结果显示有一定收益，但存在方向偏差，尤其对强降温过程不稳定。

### 6.2 Signed ODAM

当前主线使用 Signed ODAM：

```text
warm_gate = sigmoid(warm_gate_head([sst_feat, dyn_feat]))
cool_gate = sigmoid(cool_gate_head([sst_feat, dyn_feat]))

warm_amp = softplus(warm_amp_head(dyn_feat)) * dyn_delta_scale
cool_amp = softplus(cool_amp_head(dyn_feat)) * dyn_delta_scale

warm_contribution = warm_gate * warm_amp
cool_contribution = cool_gate * cool_amp

odam_contribution = warm_contribution - cool_contribution
```

设计目的：

```text
把升温修正和降温修正拆开，
避免一个单分支 dyn_delta 同时承担升温/降温两种方向。
```

最终：

```text
pred = last_ssta + base_delta + warm_contribution - cool_contribution
```

## 7. 当前 ODAM 的实际作用量级

以当前最强 anomaly baseline 为例：

```text
test RMSE:      0.443419 °C
diagnose RMSE:  0.454913 °C
```

ODAM 内部诊断显示：

```text
整体 gate 均值: 0.2230
整体 |ODAM contribution| 均值: 0.0900 °C
整体 contribution 与真实 tendency 相关: 0.2571
整体方向一致率: 0.5591
```

说明：

```text
ODAM 不是大幅改写预测结果，
而是在 base_delta 基础上做约 0.09°C 量级的动力修正。
```

强变化区 ODAM 更活跃：

```text
弱变化区 gate: 0.1965
强变化区 gate: 0.2880

弱变化区 |contribution|: 0.0675 °C
强变化区 |contribution|: 0.1482 °C
```

这说明 ODAM 学到了一定的区域选择性：强变化区更需要动力学修正。

## 8. 当前 ODAM 的主要问题

当前最大问题不是 ODAM 完全无效，而是：

```text
warm/cool 分支会互相抵消。
```

在强升温区，anomaly baseline 的诊断为：

```text
warm contribution: 0.1447 °C
cool contribution: 0.0771 °C
```

其中：

```text
warm contribution 是正确升温修正；
cool contribution 是错误降温修正。
```

有效修正约为：

```text
0.1447 - 0.0771 = 0.0676 °C
```

这会导致强升温预测偏保守。

在强降温区：

```text
cool contribution: 0.1398 °C
warm contribution: 0.0782 °C
```

其中：

```text
cool contribution 是正确降温修正；
warm contribution 是错误升温修正。
```

有效修正约为：

```text
-0.1398 + 0.0782 = -0.0616 °C
```

因此当前 ODAM 的问题可以总结为：

```text
1. 能识别强变化区；
2. 有一定正确动力修正；
3. 但 warm/cool 分支同时打开，互相抵消；
4. 最终对整体 RMSE 的贡献有限。
```

## 9. 已尝试的 warm/cool balance reg

为了减少 warm/cool 分支互相抵消，尝试过：

```yaml
training:
  signed_odam_reg_weight: 0.02
  weak_contribution_weight: 0.01
  signed_odam_threshold: 0.5
  weak_tendency_threshold: 0.2
```

对应配置：

```text
experiments/backbone_diagnosis/configs/temporal_unet_signed_odam_anomaly_balance.yaml
```

它做了两件事：

```text
强升温区:
  惩罚 cool_contribution。

强降温区:
  惩罚 warm_contribution。

弱变化区:
  惩罚过大的 ODAM contribution。
```

### 9.1 balance reg 的效果

结果：

```text
anomaly baseline test RMSE: 0.443419
anomaly balance  test RMSE: 0.444241
```

整体指标没有提升。

但 ODAM 内部机制确实发生了变化：

```text
anomaly baseline:
整体 gate = 0.2230
|contribution| = 0.0900 °C
corr = 0.2571
same_sign = 0.5591

anomaly balance:
整体 gate = 0.1202
|contribution| = 0.0714 °C
corr = 0.3165
same_sign = 0.5866
```

解释：

```text
balance reg 让 ODAM 方向更准，
但也把 ODAM 整体幅度压小了。
```

强升温区错误 cool 分支被压低：

```text
cool contribution:
0.0771 -> 0.0364
```

但正确 warm 分支也被压低：

```text
warm contribution:
0.1447 -> 0.0959
```

强降温区错误 warm 分支被压低：

```text
warm contribution:
0.0782 -> 0.0275
```

但正确 cool 分支也下降：

```text
cool contribution:
0.1398 -> 0.1207
```

结论：

```text
balance reg 设计方向有效，
但当前权重偏强或约束过宽，
导致正确分支也被削弱。
```

## 10. 为什么 ODAM 对最终 RMSE 影响微弱

目前 ODAM 对最终指标影响较小，主要有三个原因。

### 10.1 ODAM 是输出端加法修正

当前结构是：

```text
pred = last_ssta + base_delta + odam_contribution
```

ODAM 只在最后一步加一个 correction map。它不会深度影响 SSTA 主分支的特征表达，因此作用天然有限。

### 10.2 ODAM contribution 量级较小

当前 anomaly baseline 中：

```text
整体 |ODAM contribution| ≈ 0.0900 °C
```

相比整体预测误差：

```text
diagnose RMSE ≈ 0.4549 °C
```

ODAM 是小幅修正，不是决定主趋势的核心模块。

### 10.3 anomaly 建模已经承担了主要提升

SST anomaly 建模带来的提升很明显：

```text
Temporal U-Net + Signed ODAM:
test RMSE = 0.4578

Temporal U-Net + Signed ODAM + anomaly:
test RMSE = 0.4434
```

这说明当前最大有效因素是：

```text
去除季节循环，让模型预测 SSTA。
```

ODAM 当前仍是第二层修正，因此单独调整 ODAM 时很难带来很大 RMSE 变化。

## 11. ODAM 诊断指标如何理解

`scripts/diagnose_odam_internal.py` 会输出 ODAM 内部指标。

### 11.1 gate_mean

```text
gate_mean 越高，表示 ODAM 越愿意在该区域启用修正。
```

期望：

```text
强变化区 gate > 弱变化区 gate
```

### 11.2 contribution_abs_mean_C

```text
ODAM 修正幅度的平均绝对值。
```

如果太小：

```text
ODAM 影响不足。
```

如果太大：

```text
ODAM 可能过度修正。
```

当前较合理目标：

```text
整体 |contribution| 维持在 0.08~0.09°C 左右；
强变化区 |contribution| 维持在 0.13~0.16°C 左右。
```

### 11.3 contribution_tendency_corr

```text
ODAM contribution 与真实 tendency 的相关性。
```

越高表示 ODAM 修正方向和真实变化越一致。

### 11.4 same_sign_ratio

```text
ODAM contribution 与真实 tendency 同号的比例。
```

该指标直接反映 ODAM 是在帮忙还是反向修正。

### 11.5 signed branch metrics

Signed ODAM 会额外输出：

```text
warm_gate
cool_gate
warm_amp
cool_amp
warm_contribution
cool_contribution
```

重点看：

```text
strong_warming 区:
  warm_contribution 应该高；
  cool_contribution 应该低。

strong_cooling 区:
  cool_contribution 应该高；
  warm_contribution 应该低。
```

## 12. 下一步 ODAM 小改方向

如果继续小范围调整 ODAM，建议使用 light balance，而不是当前 balance。

建议配置：

```yaml
training:
  signed_odam_reg_weight: 0.01
  weak_contribution_weight: 0.0
  signed_odam_threshold: 0.5
  weak_tendency_threshold: 0.2
```

目的：

```text
保留 warm/cool 互斥约束；
去掉弱变化区 ODAM 幅度惩罚；
避免 ODAM 整体被压得太弱。
```

预期目标：

```text
strong_warming:
  warm contribution 尽量保持 0.13~0.15°C；
  cool contribution 降到 < 0.05°C。

strong_cooling:
  cool contribution 尽量保持 0.13~0.15°C；
  warm contribution 降到 < 0.04°C。

overall:
  |contribution| 不要低于 0.08°C。
```

但需要注意：

```text
light balance 仍然属于小改，
最终 RMSE 提升可能有限。
```

## 13. 下一步 ODAM 大改方向

如果希望 ODAM 对最终指标产生更明显影响，需要让 ODAM 不只是输出端加法 correction，而是更深地参与主预测过程。

### 13.1 方向 A：ODAM feature modulation

这是当前最推荐的大改方向。

当前结构：

```text
sst_feat -> base_delta
dyn_feat -> warm/cool contribution
pred = last_ssta + base_delta + contribution
```

建议改成：

```text
dyn_feat -> scale, shift
sst_feat_mod = sst_feat * (1 + scale) + shift
base_delta = base_delta_head(sst_feat_mod)
```

同时保留输出端 ODAM：

```text
pred = last_ssta + base_delta + warm_contribution - cool_contribution
```

这样 ODAM 有两条作用路径：

```text
1. 特征调制:
   影响主分支 base_delta。

2. 输出修正:
   影响最终 correction。
```

优点：

```text
ODAM 不再只是最后加一个小修正；
wind/SLA 动力信息可以影响主预测分支；
更可能带来整体 RMSE 改善。
```

建议实验名：

```text
temporal_unet_signed_odam_anomaly_film.yaml
```

FiLM 可以理解为 Feature-wise Linear Modulation。

### 13.2 方向 B：ODAM 多专家结构

将当前：

```text
base_delta + warm - cool
```

改为：

```text
expert_base
expert_warm
expert_cool
expert_dynamic

weights = softmax(gate)
delta = sum(weights_i * expert_i)
```

优点：

```text
ODAM 不再只是加法修正，
而是参与选择预测模式。
```

适合解决：

```text
强升温/强降温机制不同；
warm/cool 分支互相抵消。
```

### 13.3 方向 C：ODAM 参与逐 lead day 递推

当前模型一次性输出未来 7 天：

```text
encoded history -> day1...day7
```

可以改为：

```text
hidden_0 = encoded SSTA
for lead in 1..7:
    dyn_context = ODAM(...)
    hidden_t = forecast_cell(hidden_{t-1}, dyn_context)
    pred_t = head(hidden_t)
```

优点：

```text
更适合 day4-day7 长时效预测；
让动力信息参与未来状态演化。
```

缺点：

```text
实现量较大；
训练稳定性需要重新验证。
```

## 14. 当前阶段建议

截至目前，最可靠主线仍是：

```text
Temporal U-Net + Signed ODAM + SST anomaly
```

对应配置：

```text
experiments/backbone_diagnosis/configs/temporal_unet_signed_odam_anomaly.yaml
```

当前 ODAM 结论：

```text
1. ODAM 有信息，但不是当前最大提升来源。
2. 当前最大提升来自 SST anomaly 建模。
3. Signed ODAM 比单分支 ODAM 更合理。
4. warm/cool 分支互相抵消是明确问题。
5. 强 balance reg 能压低错误分支，但也压低正确分支。
6. 如果只做小改，下一步应试 light balance。
7. 如果想让 ODAM 明显影响最终指标，应做 feature modulation。
```

推荐下一步优先级：

```text
1. 若继续小步实验:
   anomaly + light balance reg。

2. 若希望 ODAM 产生更明显作用:
   anomaly + ODAM feature modulation。

3. 若 ODAM 大改仍收益有限:
   转向更强 temporal forecast decoder 或等待热通量数据接入。
```

## 15. 常用诊断命令

普通诊断：

```bash
python scripts/diagnose.py \
  --config experiments/backbone_diagnosis/configs/temporal_unet_signed_odam_anomaly.yaml \
  --checkpoint outputs/backbone_diagnosis/temporal_unet_signed_odam_anomaly/best.pt \
  --output outputs/backbone_diagnosis/temporal_unet_signed_odam_anomaly/diagnosis
```

ODAM 内部诊断：

```bash
python scripts/diagnose_odam_internal.py \
  --config experiments/backbone_diagnosis/configs/temporal_unet_signed_odam_anomaly.yaml \
  --checkpoint outputs/backbone_diagnosis/temporal_unet_signed_odam_anomaly/best.pt \
  --output outputs/backbone_diagnosis/temporal_unet_signed_odam_anomaly/odam_internal_diagnosis
```

诊断输出重点看：

```text
odam_region_metrics.csv
odam_signed_region_metrics.csv
odam_lead_day_metrics.csv
odam_internal_summary.json
```

尤其关注：

```text
strong_warming_ge_0.5C
strong_cooling_le_-0.5C
warm contribution
cool contribution
overall |contribution|
contribution_tendency_corr
same_sign_ratio
```
