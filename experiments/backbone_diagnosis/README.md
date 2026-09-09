# 主干能力诊断实验

2026-09-07 归档后，根 `configs/` 只保留两个仍有直接对照价值的配置：

```text
configs/temporal_unet_sla_film_wind_event_tendency_anomaly_stride3.yaml
configs/temporal_unet_sst_only_signed_odam_anomaly_stride5_1985.yaml
```

其余 overfit/scale/ODAM/anomaly/SLA-FiLM/stride5/oldclim 历史配置已移动到 `configs/archive/`。下面部分旧命令保留为实验记录，如需复跑请把配置路径改到 `configs/archive/`。

本目录用于独立验证当前模型是否主要受限于主干表达能力。这里的代码和配置与主项目 `scripts/`、`configs/` 分开，避免继续增加主目录混乱。

## 实验目标

当前最强模型是：

```text
configs/ablation_signed_gated_odam_decoder.yaml
outputs/stvformer_signed_gated_odam_decoder
```

已知结果：

```text
test RMSE:        0.4688
diagnose RMSE:    0.4788
MAE:              0.3103
strong_abs RMSE:  0.8503
day7 RMSE:        0.6075
```

本目录的实验用于回答三个问题：

```text
1. 当前模型能否轻松记住很小的数据集？
2. 增大主干容量是否能降低 train/val/test 误差？
3. 如果小模块收益变小，是否应该转向更强主干？
```

## 文件说明

```text
train_capacity_probe.py
  独立训练脚本，支持小样本截断、train subset 评估、训练历史保存。

configs/overfit_64.yaml
  64 个训练样本的小数据过拟合实验。

configs/overfit_128.yaml
  128 个训练样本的小数据过拟合实验。

configs/overfit_256.yaml
  256 个训练样本的小数据过拟合实验。

configs/scale_medium.yaml
  在当前最强模型基础上扩大主干到 embed_dim=192, depth=6, heads=6。

configs/scale_large.yaml
  在当前最强模型基础上扩大主干到 embed_dim=256, depth=6, heads=8。

configs/temporal_unet_signed_odam.yaml
  新主干实验：MultiScale Temporal U-Net + Signed ODAM。

configs/temporal_unet_signed_odam_anomaly.yaml
  在 Temporal U-Net + Signed ODAM 基础上加入 SST 日气候态/异常量建模。

configs/temporal_unet_signed_odam_anomaly_regularized.yaml
  针对 anomaly 实验早期过拟合的正则化训练配置。

configs/temporal_unet_signed_odam_anomaly_balance.yaml
  基于 anomaly 主线加入 warm/cool balance reg，抑制 ODAM 升温/降温分支互相抵消。
```

## 第一组：小样本过拟合实验

运行：

```bash
python experiments/backbone_diagnosis/train_capacity_probe.py \
  --config experiments/backbone_diagnosis/configs/overfit_64.yaml

python experiments/backbone_diagnosis/train_capacity_probe.py \
  --config experiments/backbone_diagnosis/configs/overfit_128.yaml

python experiments/backbone_diagnosis/train_capacity_probe.py \
  --config experiments/backbone_diagnosis/configs/overfit_256.yaml
```

判断标准：

```text
如果 train_eval_rmse_C 能压到 0.1-0.2°C：
  说明模型能记住小数据，基础表达能力不是完全不够。

如果 train_eval_rmse_C 长期停在 0.4°C 以上：
  说明当前结构或优化存在明显瓶颈，主干能力问题嫌疑很大。

如果 train_eval 很低但 val 很差：
  说明主要问题更像泛化，而不是单纯表达能力。
```

建议先跑 `overfit_64.yaml`。如果 64 样本都压不下去，后面不用急着跑大实验。

16GB 显存上建议使用配置内默认的 `batch_size: 1`。如果仍出现显存碎片化 OOM，可使用：

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python experiments/backbone_diagnosis/train_capacity_probe.py \
  --config experiments/backbone_diagnosis/configs/overfit_64.yaml
```

## 第二组：主干 scaling 实验

运行：

```bash
python experiments/backbone_diagnosis/train_capacity_probe.py \
  --config experiments/backbone_diagnosis/configs/scale_medium.yaml

python experiments/backbone_diagnosis/train_capacity_probe.py \
  --config experiments/backbone_diagnosis/configs/scale_large.yaml
```

测试：

```bash
python scripts/test.py \
  --config experiments/backbone_diagnosis/configs/scale_medium.yaml \
  --checkpoint outputs/backbone_diagnosis/scale_medium/best.pt

python scripts/test.py \
  --config experiments/backbone_diagnosis/configs/scale_large.yaml \
  --checkpoint outputs/backbone_diagnosis/scale_large/best.pt
```

诊断：

```bash
python scripts/diagnose.py \
  --config experiments/backbone_diagnosis/configs/scale_medium.yaml \
  --checkpoint outputs/backbone_diagnosis/scale_medium/best.pt \
  --output outputs/backbone_diagnosis/scale_medium/diagnosis

python scripts/diagnose.py \
  --config experiments/backbone_diagnosis/configs/scale_large.yaml \
  --checkpoint outputs/backbone_diagnosis/scale_large/best.pt \
  --output outputs/backbone_diagnosis/scale_large/diagnosis
```

判断标准：

```text
train、val、test 都下降：
  主干容量不足，继续增强主干是合理方向。

train 下降，val/test 不下降：
  容量更大但泛化不足，需要正则、数据增强或更合理结构。

train 都不明显下降：
  不是简单加参数能解决，可能需要换时空结构。
```

## 第三组：Temporal U-Net 主干实验

该实验用于验证“更强空间归纳偏置 + 中低尺度时间聚合”是否优于当前简化 Transformer 主干。

运行：

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python experiments/backbone_diagnosis/train_capacity_probe.py \
  --config experiments/backbone_diagnosis/configs/temporal_unet_signed_odam.yaml
```

测试：

```bash
python scripts/test.py \
  --config experiments/backbone_diagnosis/configs/temporal_unet_signed_odam.yaml \
  --checkpoint outputs/backbone_diagnosis/temporal_unet_signed_odam/best.pt
```

诊断：

```bash
python scripts/diagnose.py \
  --config experiments/backbone_diagnosis/configs/temporal_unet_signed_odam.yaml \
  --checkpoint outputs/backbone_diagnosis/temporal_unet_signed_odam/best.pt \
  --output outputs/backbone_diagnosis/temporal_unet_signed_odam/diagnosis
```

ODAM 内部诊断：

```bash
python scripts/diagnose_odam_internal.py \
  --config experiments/backbone_diagnosis/configs/temporal_unet_signed_odam.yaml \
  --checkpoint outputs/backbone_diagnosis/temporal_unet_signed_odam/best.pt \
  --output outputs/backbone_diagnosis/temporal_unet_signed_odam/odam_internal_diagnosis
```

对比基准仍然是：

```text
configs/ablation_signed_gated_odam_decoder.yaml
test RMSE:        0.4688
diagnose RMSE:    0.4788
strong_abs RMSE:  0.8503
day7 RMSE:        0.6075
```

## 第四组：SST anomaly 建模实验

该实验用于验证“去除多年平均季节循环后，让模型预测 SST anomaly”是否能提升整体泛化精度。模型结构不变，变化只发生在数据表示上：

```text
输入 SST 通道: 原始 SST -> SST - daily_climatology(day_of_year)
训练目标 y:   原始未来 SST -> 未来 SST - future daily_climatology
模型输出:     未来 SST anomaly
诊断指标:     还原为真实 SST 后计算 Persistence、均值、tendency 分箱和空间图
```

第一步先生成训练期 SST 日气候态：

```bash
python scripts/build_sst_climatology.py \
  --config experiments/backbone_diagnosis/configs/temporal_unet_signed_odam_anomaly.yaml
```

默认输出：

```text
outputs/backbone_diagnosis/climatology/sst_daily_climatology.nc
outputs/backbone_diagnosis/climatology/sst_daily_climatology.json
```

然后训练 anomaly 模型：

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python experiments/backbone_diagnosis/train_capacity_probe.py \
  --config experiments/backbone_diagnosis/configs/temporal_unet_signed_odam_anomaly.yaml
```

测试：

```bash
python scripts/test.py \
  --config experiments/backbone_diagnosis/configs/temporal_unet_signed_odam_anomaly.yaml \
  --checkpoint outputs/backbone_diagnosis/temporal_unet_signed_odam_anomaly/best.pt
```

诊断：

```bash
python scripts/diagnose.py \
  --config experiments/backbone_diagnosis/configs/temporal_unet_signed_odam_anomaly.yaml \
  --checkpoint outputs/backbone_diagnosis/temporal_unet_signed_odam_anomaly/best.pt \
  --output outputs/backbone_diagnosis/temporal_unet_signed_odam_anomaly/diagnosis
```

判定标准：

```text
重点对比 temporal_unet_signed_odam.yaml。

如果 overall RMSE、day4-day7 RMSE 同时下降：
  anomaly 建模应升级为新主线。

如果 only weak/medium tendency 改善，但 strong tendency 变差：
  说明 anomaly 有益于平稳区，但还需要配合强变化约束。

如果整体不变或变差：
  表示当前 U-Net 已能较好学习季节周期，后续应转向更强时间 decoder 或热通量输入。
```

### anomaly regularized 对照实验

初版 anomaly 实验出现了明显 train/val gap：

```text
epoch 6:
  train_eval_rmse_C = 0.3560
  val_rmse_C        = 0.4233

epoch 11:
  train_eval_rmse_C = 0.3175
  val_rmse_C        = 0.4383
```

这说明 anomaly 建模有效，但模型开始过度贴合训练年份的异常细节。`temporal_unet_signed_odam_anomaly_regularized.yaml` 只调整训练正则，不改变主结构：

```text
lr:                      0.0002 -> 0.0001
weight_decay:            0.01   -> 0.03
unet.dropout:            0.10   -> 0.15
early_stopping_patience: 5      -> 4
```

运行：

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python experiments/backbone_diagnosis/train_capacity_probe.py \
  --config experiments/backbone_diagnosis/configs/temporal_unet_signed_odam_anomaly_regularized.yaml
```

测试：

```bash
python scripts/test.py \
  --config experiments/backbone_diagnosis/configs/temporal_unet_signed_odam_anomaly_regularized.yaml \
  --checkpoint outputs/backbone_diagnosis/temporal_unet_signed_odam_anomaly_regularized/best.pt
```

诊断：

```bash
python scripts/diagnose.py \
  --config experiments/backbone_diagnosis/configs/temporal_unet_signed_odam_anomaly_regularized.yaml \
  --checkpoint outputs/backbone_diagnosis/temporal_unet_signed_odam_anomaly_regularized/best.pt \
  --output outputs/backbone_diagnosis/temporal_unet_signed_odam_anomaly_regularized/diagnosis
```

判定标准：

```text
优先看 test/diagnose 是否超过初版 anomaly，而不是只看训练曲线。

理想结果：
  best val_rmse_C 低于 0.4233
  train_eval 与 val 的 gap 变小
  test RMSE 和 diagnose RMSE 同时下降

可接受结果：
  best val_rmse_C 接近 0.4233
  test 更稳定或 day4-day7 更好

负向结果：
  val/test 同时变差，说明正则过强或学习率过低
```

### anomaly + warm/cool balance reg 实验

初版 anomaly 的 ODAM 内部诊断显示，强升温/强降温区存在 warm/cool 分支互相抵消：

```text
strong_warming:
  warm contribution 有效，但 cool contribution 仍然打开，形成错误降温修正。

strong_cooling:
  cool contribution 有效，但 warm contribution 仍然打开，形成错误升温修正。
```

`temporal_unet_signed_odam_anomaly_balance.yaml` 不改模型结构，只在 loss 中启用两个约束：

```text
signed_odam_reg_weight: 0.02
  强升温区惩罚 cool_contribution
  强降温区惩罚 warm_contribution

weak_contribution_weight: 0.01
  弱 anomaly tendency 区惩罚过大的 ODAM contribution
```

注意：该配置使用 SST anomaly 建模，因此 warm/cool balance 的强变化判断基于 anomaly tendency，而不是原始 SST 的季节性升温/降温。这样可以避免把正常季节循环错误地交给 ODAM 修正。

运行：

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python experiments/backbone_diagnosis/train_capacity_probe.py \
  --config experiments/backbone_diagnosis/configs/temporal_unet_signed_odam_anomaly_balance.yaml
```

测试：

```bash
python scripts/test.py \
  --config experiments/backbone_diagnosis/configs/temporal_unet_signed_odam_anomaly_balance.yaml \
  --checkpoint outputs/backbone_diagnosis/temporal_unet_signed_odam_anomaly_balance/best.pt
```

诊断：

```bash
python scripts/diagnose.py \
  --config experiments/backbone_diagnosis/configs/temporal_unet_signed_odam_anomaly_balance.yaml \
  --checkpoint outputs/backbone_diagnosis/temporal_unet_signed_odam_anomaly_balance/best.pt \
  --output outputs/backbone_diagnosis/temporal_unet_signed_odam_anomaly_balance/diagnosis
```

ODAM 内部诊断：

```bash
python scripts/diagnose_odam_internal.py \
  --config experiments/backbone_diagnosis/configs/temporal_unet_signed_odam_anomaly_balance.yaml \
  --checkpoint outputs/backbone_diagnosis/temporal_unet_signed_odam_anomaly_balance/best.pt \
  --output outputs/backbone_diagnosis/temporal_unet_signed_odam_anomaly_balance/odam_internal_diagnosis
```

判定标准：

```text
优先对比 temporal_unet_signed_odam_anomaly.yaml。

理想结果：
  test RMSE < 0.4434
  diagnose RMSE < 0.4549
  strong_warming RMSE 下降
  strong_cooling 不明显恶化
  strong_warming 区 cool contribution 降低
  strong_cooling 区 warm contribution 降低

可接受结果：
  overall 基本持平，但 strong_warming 明显改善，且 ODAM 内部诊断显示错误分支被压低。

负向结果：
  overall 变差，strong_warming 未改善，或 ODAM contribution 被整体压得太小。
```

## 输出文件

每个实验会输出到自己的目录，例如：

```text
outputs/backbone_diagnosis/overfit_64
outputs/backbone_diagnosis/scale_medium
```

主要文件：

```text
best.pt
last.pt
history.json
history.csv
channel_stats.json
```

其中 `history.csv` 会记录每轮：

```text
train_loss
train_rmse_C
train_eval_loss
train_eval_rmse_C
val_loss
val_rmse_C
```

小样本过拟合实验重点看 `train_eval_rmse_C`，scaling 实验重点看 `val_rmse_C` 和最终 test/diagnose。
