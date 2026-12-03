# 14类工件分类结果

已完成三组18轮训练，种子2026，分层划分232张训练/58张验证，测试360张。

| 方案 | 验证Macro-F1 | 测试Accuracy | 测试Macro-F1 |
|---|---:|---:|---:|
| ResNet基础版 | 0.7432 | 0.8111 | 0.7992 |
| ResNet增强加权 | 0.8162 | 0.7778 | 0.7685 |
| ConvNeXt增强加权 | 0.8749 | 0.8750 | 0.8690 |

验证集选定ConvNeXt，不能依据测试指标再次调参。增强加权未带来ResNet测试提升，报告保留失败分析。
完整数值、每类报告和预测见 metrics/，CAM、错误案例、曲线和PCA见 figures/。
配置见 configs/task01_classification/experiment.yaml，本地权重与逐轮历史见 runs/task01/。

从仓库根目录使用GPU环境运行：

```powershell
& F:\pytorch_gpu\venv\Scripts\python.exe -m src.task01_classification.train
& F:\pytorch_gpu\venv\Scripts\python.exe -m src.task01_classification.evaluate
& F:\pytorch_gpu\venv\Scripts\python.exe -m src.task01_classification.report
& F:\pytorch_gpu\venv\Scripts\python.exe -m unittest discover -s tests -p test_task01.py
```

训练入口跳过已有summary的实验；需要重新训练时应使用新的运行目录或先备份已有结果。
学习曲线的训练损失使用了不同的类别加权设置，不应把损失绝对值作公平排名。
当前为单种子实验，结果不是统计显著性结论。
