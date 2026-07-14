# STVformer 动力学辅助 Baseline

本项目是一个基于 PyTorch 的 SST 预测 baseline，整体思路参考 STVformer 论文，但根据当前已有数据做了一个可先运行的动力学版本。

当前默认使用：

- 海表温度 `SST`
- 10 米风场 `u10`, `v10`
- 海平面异常 `SLA`

在热通量数据下载完成之前，项目先实现了一个 **ODAM（Ocean Dynamics Auxiliary Module，海洋动力学辅助模块）**，用风场和 SLA 构造动力学代理变量，仿照 STVformer 中热通量物理模块的作用，为 SST 预测提供物理辅助知识。

热通量数据准备好后，可以在配置文件中启用可选的 **Heat Budget Module**，加入 `ssr`, `str`, `slhf`, `sshf`，进一步构建热收支辅助特征。

## 项目结构

```text
F:/Code/STV
├── configs/
│   └── stvformer_dynamics.yaml   # 默认配置文件
├── scripts/
│   ├── train.py                  # 训练入口
│   ├── test.py                   # 测试入口
│   └── smoke_test.py             # 模型前向维度检查
├── src/
│   ├── __init__.py
│   └── stv/
│       ├── data.py               # NetCDF 数据集与滑窗样本
│       ├── engine.py             # 训练、验证、测试循环
│       ├── model.py              # 模型结构
│       └── utils.py              # 工具函数
├── requirements.txt
└── README.md
```

详细模型结构说明见：

```text
docs/模型结构详细说明.md
```

该文档解释了数据如何进入模型、ODAM 如何构造动力学辅助变量、当前模型层数、时空 Transformer 主干、预测头，以及它和 STVformer 原论文 encoder-decoder 结构之间的区别。

## 数据要求

默认配置假设已有以下 NetCDF 文件：

```text
SST_cropped.nc
Wind_cropped.nc
SLA_cropped.nc
```

其中变量名默认如下：

```text
SST:  sst
Wind: u10, v10
SLA:  sla
```

空间网格需要对齐，建议保持：

```text
time × lat × lon = 9131 × 161 × 241
```

时间范围对应：

```text
2001-01-01 到 2025-12-31
```

如果你的 SST 变量名实际是 `ssta`，需要在 [configs/stvformer_dynamics.yaml](F:/Code/STV/configs/stvformer_dynamics.yaml) 中修改：

```yaml
data:
  variables:
    sst: ssta
```

## 模型结构

当前模型可以概括为：

```text
SST branch
+ Ocean Dynamics Auxiliary Module
+ optional Heat Budget Module
→ feature fusion
→ factorized spatiotemporal Transformer
→ future SST prediction
```

### 1. SST 分支

SST 历史序列先经过卷积 patch embedding，得到局部空间特征。

```text
SST(t-29:t)
→ Conv2D / Patch Embedding
→ sst_feature
```

### 2. ODAM 动力学辅助模块

ODAM 使用 `SST + u10 + v10 + SLA` 构造动力学代理变量：

```text
wind_speed = sqrt(u10^2 + v10^2)
wind_curl  = dv10/dx - du10/dy
wind_div   = du10/dx + dv10/dy
sla_grad   = sqrt((dSLA/dx)^2 + (dSLA/dy)^2)
u_geo      = -dSLA/dy
v_geo      =  dSLA/dx
adv_proxy  = -(u_geo * dSST/dx + v_geo * dSST/dy)
```

这些变量用于近似风驱混合、风场旋度/辐散、SLA 梯度、地转流和平流过程。

模块输入：

```text
u10, v10, sla,
wind_speed, wind_curl, wind_div,
sla_grad, u_geo, v_geo, adv_proxy
```

输出：

```text
dynamic_feature
```

### 3. 可选 Heat Budget 模块

热通量数据下载完成后，可以加入：

```text
ssr, str, slhf, sshf
```

并构造净热通量代理：

```text
qnet = ssr + str + slhf + sshf
```

注意：ERA5 热通量变量常常自带方向符号，因此配置中默认使用加法。如果你的数据经过了额外处理，需要根据变量物理含义调整符号。

### 4. 时空 Transformer 主干

为了避免全时空注意力显存过大，当前实现采用分解式注意力：

```text
空间显著性注意力
→ 时间注意力
→ FFN
```

空间注意力支持 `top-k` 显著性过滤，对应 STVformer 论文中显著性自注意力的思想。

## 安装依赖

推荐使用你的 Anaconda Python：

```bash
C:\Users\xinghe\anaconda3\python.exe -m pip install -r requirements.txt
```

如果已经安装了 PyTorch、xarray、netCDF4 等依赖，可以跳过。

## 运行前检查

先运行模型前向检查，不读取真实数据：

```bash
C:\Users\xinghe\anaconda3\python.exe scripts\smoke_test.py
```

正常输出示例：

```text
input : (2, 30, 4, 32, 48)
output: (2, 7, 1, 32, 48)
```

也可以检查三个 NetCDF 数据集是否对齐、变量是否存在、坐标和数值范围是否可疑：

```bash
python scripts/check_datasets.py --config configs/stvformer_dynamics.yaml
```

默认只抽样部分时间片做统计，速度较快。若希望全量扫描：

```bash
python scripts/check_datasets.py --config configs/stvformer_dynamics.yaml --full-stats
```

检查报告会保存到：

```text
outputs/xxx/dataset_check/dataset_check_report.json
```

## 修改配置

主要配置文件：

```text
configs/stvformer_dynamics.yaml
```

需要重点确认数据路径：

```yaml
data:
  sst_path: F:/Code/Earthformer/datasets/SST-PREDICT/SST_cropped.nc
  wind_path: F:/Code/Earthformer/datasets/SST-PREDICT/Wind_cropped.nc
  sla_path: F:/Code/Earthformer/datasets/SST-PREDICT/SLA_cropped.nc
  heat_path: null
```

默认训练设置：

```yaml
data:
  input_len: 30
  pred_len: 7
  stats_cache: true
  preload: true
  num_workers: 2

training:
  batch_size: 2
  epochs: 30
```

其中：

- `stats_cache: true`：第一次计算完通道均值和标准差后保存到 `channel_stats.json`，后续启动直接复用，避免每次训练前重新扫描 NetCDF。
- `preload: true`：启动时将 SST、wind、SLA 等变量一次性读入内存，训练时从内存切片，避免每个 step 都访问 NetCDF。
- `num_workers: 2`：使用 2 个 DataLoader worker 预取 batch。
- `batch_size: 2`：在服务器显存允许的情况下提高 GPU 利用率。

默认模型设置：

```yaml
model:
  embed_dim: 128
  patch_size: 8
  depth: 4
  num_heads: 4
  saliency_topk: 16
```

## 训练

```bash
C:\Users\xinghe\anaconda3\python.exe scripts\train.py --config configs/stvformer_dynamics.yaml
```

训练过程会显示 `tqdm` 进度条。

每轮结束后会打印：

```text
train_loss
train_mse
train_rmse_C
train_mae_C
val_loss
val_mse
val_rmse_C
val_mae_C
```

`RMSE_C` 和 `MAE_C` 表示指标在原始 SST 目标值上计算，单位为摄氏度。当前代码只对输入 `x` 做 z-score 标准化，标签 `y` 保持原始 SST 单位。

训练还会自动保存曲线和历史记录：

```text
outputs/stvformer_dynamics/history.csv
outputs/stvformer_dynamics/history.json
outputs/stvformer_dynamics/training_curves.png
```

默认启用早停机制：

```yaml
training:
  early_stopping_patience: 10
```

含义是：如果验证集 `val_loss` 连续 10 轮没有优于历史最优值，训练会自动停止。

## 断点保存与续训

训练会自动保存：

```text
outputs/stvformer_dynamics/best.pt   # 验证集最优模型
outputs/stvformer_dynamics/last.pt   # 最新一轮模型
outputs/stvformer_dynamics/epoch_XXX.pt
```

从最新断点继续训练：

```bash
C:\Users\xinghe\anaconda3\python.exe scripts\train.py --config configs/stvformer_dynamics.yaml --resume outputs/stvformer_dynamics/last.pt
```

也可以在配置文件中设置：

```yaml
training:
  resume: outputs/stvformer_dynamics/last.pt
```

## 测试

使用最优模型测试：

```bash
C:\Users\xinghe\anaconda3\python.exe scripts\test.py --config configs/stvformer_dynamics.yaml --checkpoint outputs/stvformer_dynamics/best.pt
```

如果服务器使用 PyTorch 2.6 或更新版本，代码会用 `weights_only=False` 兼容读取本项目自己保存的完整 checkpoint。

输出指标包括：

```text
MSE
RMSE
MAE
loss
```

测试还会保存：

```text
outputs/stvformer_dynamics/test_metrics.json
outputs/stvformer_dynamics/test_visualizations/
```

`test_visualizations/` 中包含若干测试样本的三联图：

```text
真实 SST
预测 SST
预测误差
```

默认可视化第一批中的 3 个样本。可以通过参数修改：

```bash
python scripts/test.py --config configs/stvformer_dynamics.yaml --checkpoint outputs/stvformer_dynamics/best.pt --num-vis 6
```

所有指标都使用有效海洋格点 mask 计算，陆地和缺失值不会参与损失与评估。

## 误差诊断

训练和测试完成后，可以运行诊断脚本分析模型不足：

```bash
python scripts/diagnose.py --config configs/stvformer_dynamics.yaml --checkpoint outputs/stvformer_dynamics/best.pt
```

ECS 区域示例：

```bash
python scripts/diagnose.py --config configs/stvformer_dynamics_ecs.yaml --checkpoint outputs/stvformer_dynamics_ecs/best.pt
```

默认输出到：

```text
outputs/xxx/diagnosis/
```

主要输出包括：

```text
metrics_summary.json
lead_day_metrics.csv
tendency_bin_metrics.csv
spatial_rmse_map.png
spatial_mae_map.png
spatial_bias_map.png
spatial_improvement_map.png
gradient_bias_map.png
lead_day_rmse_curve.png
lead_day_mae_curve.png
tendency_bin_rmse.png
```

诊断脚本会在运行结束后打印中文总结，包括：

```text
整体 RMSE/MAE
Persistence 对比
最佳/最差 lead day
梯度 bias
强变化区域误差
主要问题提示
```

如果只想快速试跑一部分 batch：

```bash
python scripts/diagnose.py --config configs/stvformer_dynamics.yaml --checkpoint outputs/stvformer_dynamics/best.pt --max-batches 10
```

## 启用热通量模块

当热通量数据准备好后，将配置改为：

```yaml
data:
  heat_path: F:/path/to/heat_flux.nc

model:
  use_heat_budget: true
  heat_channels: [ssr, str, slhf, sshf]
```

如果热通量变量名不同，在这里修改：

```yaml
data:
  variables:
    ssr: ssr
    str: str
    slhf: slhf
    sshf: sshf
```

如果需要调整净热通量符号：

```yaml
model:
  heat_qnet_signs:
    ssr: 1.0
    str: 1.0
    slhf: 1.0
    sshf: 1.0
```

## 显存建议

默认配置大致需要：

```text
8GB 到 12GB 显存
```

更稳妥建议：

```text
12GB+
```

如果显存不足，优先修改：

```yaml
training:
  batch_size: 1

model:
  patch_size: 16
  embed_dim: 96
  depth: 2
  saliency_topk: 8
```

不要一开始把 `patch_size` 改成 4。对于 `161 × 241` 区域，`patch_size=4` 会显著增加空间 token 数，显存开销可能需要 24GB 以上。

如果服务器内存充足，建议保持：

```yaml
data:
  preload: true
  stats_cache: true
```

这两个选项主要解决训练启动慢和每个 iteration 读 NetCDF 慢的问题。

## 推荐实验顺序

建议按以下顺序逐步验证：

```text
1. SST only
2. SST + u10 + v10 + SLA 直接拼接
3. SST + ODAM 动力学辅助模块
4. SST + Heat Budget 热收支模块
5. SST + ODAM + Heat Budget
```

当前代码默认对应第 3 组：

```text
SST + ODAM
```

等热通量数据完成后，再扩展第 4 和第 5 组。
