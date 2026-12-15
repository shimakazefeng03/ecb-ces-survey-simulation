# ECB CES 消费者预期模拟

基于欧洲央行 Consumer Expectations Survey（CES），研究如何利用个人历史回答、宏观经济信息和本地语言模型预测消费者预期。

[GitHub 协作仓库](https://github.com/shimakazefeng03/ecb-ces-survey-simulation) · [关键结果](reports/KEY_RESULTS.md) · [数据获取](docs/DATA_ACCESS.md) · [参与协作](docs/CONTRIBUTING.md)

## 关键结果

2026 年 1、3、6 月，11 国共 660 条受访者月度记录：

- **个人历史改善预测。** DeepSeek 加入近三期个人回答后，一年期通胀预期 MAE 从 **4.06 降至 2.71** 个百分点，未来财务状况准确率从 **44.2% 提升至 69.8%**。
- **本地轻量微调有效。** Qwen3.5-4B 使用 1,024 条训练记录进行末层 LoRA，未来财务状况准确率从 **49.4% 提升至 72.9%**；实验在 Apple M3 Pro、18 GiB 内存、MLX Metal 上完成。
- **简单方法提供有力参照。** 同一财务状况任务中，近三期众数准确率为 **73.3%**；梯度提升模型使用 1,024 条和 94,850 条训练记录时分别为 **70.3%** 和 **75.5%**。

核心对比与实验设置见 [关键结果](reports/KEY_RESULTS.md)，对应数据见 [key_results.csv](reports/key_results.csv)。

## 研究模块

每项研究的 notebook、运行说明和结果放在同一个模块中：

| 模块 | 内容与入口 |
|---|---|
| [01 · 静态基线](studies/01_static_baseline/) | 六国 persona-only 问卷预测 |
| [02 · 历史窗口](studies/02_history_window/) | 比较 0／3／6／12 次个人历史回答 |
| [03 · 分布与校准](studies/03_distribution_calibration/) | 八组预测的 JSD、Wasserstein、moments 与时间切分校准 |

校准的设计、样本和已保存结果见 [Calibration report](studies/03_distribution_calibration/results/calibration_evaluation_20261208/CALIBRATION_REPORT.md)。这是问卷概率的校准，与宏观 regime 状态预测是不同任务。

## 目录导航

```text
studies/       各研究模块：notebook、说明、配套代码和结果
scripts/       共享数据准备、DeepSeek、Qwen／MLX 与传统基线代码
reports/       精选研究结果
experiments/   后续实验，目前为 ces_mps
sources/       官方数据入口及文件校验记录
docs/          数据获取与协作说明
```

- [研究模块索引](studies/README.md)
- [数据获取与本地复现](docs/DATA_ACCESS.md)
- [参与协作](docs/CONTRIBUTING.md)
- [MPS 后续实验安排](experiments/ces_mps/PROTOCOL.md)

共享脚本继续从仓库根目录运行；模块脚本按各自 README 指定的工作目录运行。

This paper uses data from the ECB Consumer Expectations Survey. Source: ECB Consumer Expectations Survey.
