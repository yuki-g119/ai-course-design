# 任务1：完整实验结果

固定232/58训练验证划分，测试360张，种子2026。新增实验为探索性补充。

| 方案 | 轮数 | 验证F1 | 测试Acc | 测试F1 |
|---|---:|---:|---:|---:|
| resnet_basic | 18 | 0.7432 | 0.8111 | 0.7992 |
| resnet_improved | 18 | 0.8162 | 0.7778 | 0.7685 |
| convnext_improved | 18 | 0.8749 | 0.8750 | 0.8690 |
| resnet_aug_only | 18 | 0.8189 | 0.7861 | 0.7748 |
| resnet_weight_only | 18 | 0.7679 | 0.8194 | 0.8087 |
| swin_t_pilot | 30 | 0.8726 | 0.8667 | 0.8605 |
| resnet_padding | 18 | 0.8298 | 0.7944 | 0.7833 |

验证集选择ConvNeXt，测试Acc为0.8750、Macro-F1为0.8690。
已完成2×2消融、Swin-T、padding、14组FP32计时与图表重绘。
原始三组指标保存在metrics/initial_comparison.json。

运行新增训练：

    python -m src.task01_classification.train --config configs/task01_classification/ablation.yaml
    python -m src.task01_classification.train --config configs/task01_classification/transformer.yaml

汇总、padding训练、评价、计时、报告源码生成：

    python scripts/finalize_task01.py

脚本会跳过已完成的同配置训练；正式模型权重位于本地runs/task01。
完整数值见metrics/，可视化见figures/，报告见report/task01_classification/main.tex。
标准ViT-B/16仅接口验证；Swin-T已经实际微调，满足Transformer比较需求。
