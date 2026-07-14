# 香港天文台每日最高温滚动预测系统

本项目将香港天文台和京士柏的午间实时观测整理成 12:00、12:30、13:00、13:30 四个无未来信息的观测快照，预测香港天文台站当天最终最高温。

核心原则：

- 气象特征以 CSV 内容中的时间为准，文件名时间只用于估计数据可获得时刻。
- 模型预测最终最高温相对当前“午夜至现时最高温”的剩余升温，并强制最终预测不低于已经观测到的最高温。
- 回测采用月度扩展窗口，不使用随机拆分。
- 降雨增强模型必须通过与相同训练期核心模型的配对门槛，否则生产预测自动使用核心模型。

## 环境

按项目约定使用 Conda `lcc`：

```powershell
conda activate lcc
python -m pytest
python -m hko_max_temp run-all --data-root D:\findata --output-dir D:\findata\outputs
```

在当前约十万份小文件的数据规模下，首次全量 `build` 约需数分钟，严格月度 `backtest` 也约需数分钟；后续 `predict` 直接读取快照和模型，不会重复全量回测。

也可以分步执行：

```powershell
python -m hko_max_temp build --data-root D:\findata --output-dir outputs
python -m hko_max_temp backtest --snapshots outputs\snapshots.csv.gz --output-dir outputs
python -m hko_max_temp train --snapshots outputs\snapshots.csv.gz --model-dir outputs\models
python -m hko_max_temp predict --snapshots outputs\snapshots.csv.gz --model-dir outputs\models --date 2025-12-31 --cutoff 1330
```

开发验证阶段可使用独立的 `predict-verify` 命令。原有 `predict` 保持不变；验证命令额外输出官方预报、实际最高温、两者误差比较和中文字段说明：

```powershell
python -m hko_max_temp predict-verify --snapshots outputs\snapshots.csv.gz --model-dir outputs\models --date 2025-12-31 --cutoff 1330
```

如果实际最高温尚未写入快照，`verification.status` 为 `pending_actual`，所有依赖真值的误差字段为 `null`；历史日期则为 `verified`。

在 Windows 上通过 `conda run` 执行时，终端中的中文说明会显示为 `\uXXXX` JSON转义，以规避 Conda 的 GBK stdout 错误；使用 `--output` 保存的 JSON 文件仍是正常可读的 UTF-8 中文。

## Python接口

```python
from hko_max_temp import build_snapshots, backtest, predict

snapshots = build_snapshots("D:/findata")
result = backtest(snapshots)
record = predict(snapshots.iloc[-1], model_dir="D:/findata/outputs/models")
```

`PredictionRecord` 返回 0.1°C 点预测、P10/P50/P90、80% 区间、可配置温度档位概率、实际生成时间、模型版本和质量标记。

## 主要输出

- `snapshots.csv.gz`：四时点建模特征。
- `normalized_observations.csv.gz`：统一的 event/available time 长表。
- `data_quality_report.md`：缺失、冲突和延迟审计。
- `backtest_predictions.csv.gz`、`backtest_metrics.csv`：逐日预测和汇总指标。
- `stratified_metrics.csv`：月份、降雨、辐射骤降、官方预报偏差和剩余升温分层结果。
- `reliability.csv`、`reliability_curve.svg`：概率区间可靠性。
- `rain_gate.json`：降雨增强模型是否获准上线。
- `models/`：四个核心模型、降雨候选模型和部署清单。
