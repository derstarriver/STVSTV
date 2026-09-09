# AtmosOceanNet SST-only 基线

该目录先验证 AtmosOceanNet 的 TS Conversion，再接入大气变量。当前两项实验共享同一个五层二维 U-Net：

- `direct`：输入 8 天绝对 SST，直接输出未来 7 天绝对 SST。
- `ts_conversion`：输入 7 幅历史日变化图，输出未来 7 幅变化图，并从最后观测 SST 累计恢复未来 SST。

所有损失和指标只统计固定海洋掩膜。训练损失在归一化空间计算；每轮显示的 MSE、RMSE 和 MAE 均来自恢复后的物理 SST（摄氏度）。

## 1. 计算训练集统计量

统计量只按训练期的唯一日期计算一次，不按重叠滑动样本重复计权：

```bash
python experiments/atmosoceannet_reproduction/compute_normalization.py \
  --config experiments/atmosoceannet_reproduction/configs/direct_sst_scs.yaml \
  --split train
```

输出同时包含绝对 SST 和日变化 SST 的均值、标准差。Direct 和 TS 共用该文件。

## 2. 单轮 smoke test

```bash
python experiments/atmosoceannet_reproduction/train_sst.py \
  --config experiments/atmosoceannet_reproduction/configs/direct_sst_scs.yaml \
  --epochs 1 \
  --max-train-batches 2 \
  --max-val-batches 2 \
  --output-dir /home/gmm/zjj/gxy/OUTPUTS/atmosoceannet_reproduction/direct_sst_scs_smoke
```

将配置换成 `ts_conversion_scs.yaml` 并更换输出目录，即可检查 TS 路线。

## 3. 小样本过拟合

```bash
python experiments/atmosoceannet_reproduction/train_sst.py \
  --config experiments/atmosoceannet_reproduction/configs/ts_conversion_scs.yaml \
  --epochs 30 \
  --overfit-samples 24 \
  --output-dir /home/gmm/zjj/gxy/OUTPUTS/atmosoceannet_reproduction/ts_conversion_scs_overfit
```

该模式把相同的 24 个训练样本用于训练和诊断验证，仅用于确认模型能拟合数据，结果不能作为正式指标。

## 4. 完整训练与恢复

```bash
python experiments/atmosoceannet_reproduction/train_sst.py \
  --config experiments/atmosoceannet_reproduction/configs/direct_sst_scs.yaml
```

```bash
python experiments/atmosoceannet_reproduction/train_sst.py \
  --config experiments/atmosoceannet_reproduction/configs/direct_sst_scs.yaml \
  --resume /home/gmm/zjj/gxy/OUTPUTS/atmosoceannet_reproduction/direct_sst_scs/last.pt
```

训练保存 `best.pt`、`last.pt`、周期权重、`history.jsonl`、归一化快照和训练总结。早停监控 `val_loss`，默认 patience 为 10。

## 5. 独立测试

```bash
python experiments/atmosoceannet_reproduction/evaluate_model.py \
  --checkpoint /home/gmm/zjj/gxy/OUTPUTS/atmosoceannet_reproduction/direct_sst_scs/best.pt \
  --split test \
  --output-dir /home/gmm/zjj/gxy/OUTPUTS/atmosoceannet_reproduction/direct_sst_scs/test
```

测试输出 pooled overall、论文表格 Average，以及 day1-day7 的 RMSE、MAE 和 Bias。

`sst_scs_paper_reference.yaml` 使用论文日期边界且没有验证集。它适合 Persistence 和最终固定超参数后的参考实验，不用于利用测试集挑选 epoch。由于当前 SST 是 NOAA OISST，而论文使用 Copernicus/CMEMS，该结果属于同区域、近似协议对比，不宣称严格数据复现。
