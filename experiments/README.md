# Experiments Index

本目录按实验主题组织。2026-09-07 已完成一次软归档：只移动历史配置和已完成批处理脚本，不移动模型源码、通用诊断脚本、`outputs/` checkpoint 或诊断结果。

## 当前主线

| 目录 | 定位 |
|---|---|
| `amp_mechanism` | wind / future forcing proxy 机制验证；当前只保留少数关键配置在 `configs/` 根目录 |

## 重要对照

| 目录 | 定位 |
|---|---|
| `backbone_diagnosis` | 只保留最优多输入 U-Net 对照和扩展数据纯 SST 对照，其余在 `configs/archive/` |
| `latent_recurrent_baseline` | 只保留代表性 latent ConvGRU 对照，其余分辨率/ST-LSTM 配置在 `configs/archive/` |

## 已完成 baseline 尝试

| 目录 | 结论定位 |
|---|---|
| `simvp_baseline` | SimVP/残差 SimVP 没有解决 strong event 幅度保守 |
| `earthformer_baseline` | EarthFormer-light 作为结构参考，当前指标不足 |
| `afno_baseline` | AFNO 训练快，但 strong event/long lead 不足 |
| `uno_baseline` | UNO-lite 过拟合较明显，指标不足 |
| `sstformer_baseline` | SSTFormer-lite 已尝试，非当前主线 |
| `lead_specialist_baseline` | lead-specialist 分头效果不足，作为机制对照 |

## 使用建议

1. 新实验优先放在独立实验目录下，不再堆到根 `configs/`。
2. 每个实验目录保留自己的 `README.md`、`configs/`、必要模型文件和批处理脚本。
3. 已完成但不再推进的配置放入对应目录的 `configs/archive*`。
4. 当前阶段不要移动 `scripts/` 下的通用诊断脚本。
5. 详细归档索引见 `docs/实验归档索引_2026-09-07.md`。
