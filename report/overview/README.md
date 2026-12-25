# 同济大学《人工智能》课程设计 · 报告总览与交付索引

本目录汇总全套 8 份课程设计最终报告（学号 `2452983` · 谷俐，智能制造工程专业），所有报告均已完成实验冻结、可视化核验、去防御性文字润色与 Tectonic 零警告编译。

## 最终提交 PDF 清单

1. **任务 1 · 图像分类（14 类工件识别）**：[../task01_classification/main.pdf](../task01_classification/main.pdf)（12 页 / 9 图，含 Grad-CAM 与 PCA 特征可视化）
2. **任务 2 · 情感分类（本地微调 + 大模型 API 综合版）**：[../task02_sentiment/combined/main.pdf](../task02_sentiment/combined/main.pdf)（27 页 / 15 图，含 PCA、词遮挡、Attention 与双路径架构图）
3. **任务 3 · 目标检测（YOLO 非洲动物检测）**：[../task03_detection/main.pdf](../task03_detection/main.pdf)（21 页 / 14 图，含特征可视化与误差解剖）
4. **任务 4 · 图像分割（监督分割 + 本地代码部署 SAM 加分项）**：[../task04_segmentation/main.pdf](../task04_segmentation/main.pdf)（含空间特征 PCA 与 SAM 本地代码附录）
5. **任务 5 · 图像生成与风格迁移（GAN / DCGAN / cGAN + NST）**：[../task05_generation/main.pdf](../task05_generation/main.pdf)（18 页 / 12 图，含退化诊断与卷积核可视化）
6. **任务 6 · 时间序列预测（月度多模型 + 小时用电量盲测）**：[../task06_forecasting/main.pdf](../task06_forecasting/main.pdf)（20 页 / 10 图，覆盖 6 类主流时序模型与 4,416 小时外推）
7. **任务 7 · 小样本学习（Omniglot 孪生网络 / 原型网络 / MAML）**：[../task07_fewshot/main.pdf](../task07_fewshot/main.pdf)（21 页 / 11 图，覆盖 5-way 1-shot/3-shot）
8. **提示词工程与智能体开发（课后实践一二三）**：[../prompt_engineering/main.pdf](../prompt_engineering/main.pdf)（38 页 / 8 图，含架构图与真实交互截图）

## 常用只读核验命令（仓库根目录执行）

```powershell
$py = 'F:\pytorch_gpu\venv\Scripts\python.exe'
& $py scripts/check_task02_llm_collection.py
& $py -m pytest -q --basetemp=tmp/pytest_run tests/test_task02_llm_imdb.py
& $py -m src.task03_detection.appendix_core
& $py -m src.task04_segmentation.verify_final
```
