# 同济大学《人工智能》课程设计

机械与能源工程学院课程项目，覆盖七个实验模块，关注公平对比、可复现性、可视化与失败案例分析。

## 当前状态

已完成公开数据准备与任务1七组正式实验，其余模块待推进。任务1验证集选定ConvNeXt，测试Accuracy 87.50%，Macro-F1 0.8690；独立消融、Swin-T、padding、GPU计时、报告与图表已完成。历史结果单独标注。

## 目录导航

| 目录 | 职责 |
|---|---|
| src/ | 通用工具与七个任务模块 |
| configs/ | 配置及本地路径模板 |
| scripts/ | 下载、检查与汇总工具 |
| results/ | 精选指标、图表与表格 |
| report/ | 各任务LaTeX报告与答辩总览 |
| docs/ | 数据来源、实验协议与复现说明 |
| tests/ | 关键逻辑与数据隔离检查 |

## 环境与数据

当前验证环境：Windows、Python 3.10、PyTorch 2.12.0+cu126、RTX 4060 Laptop GPU。
完整版本见 requirements/environment-lock.txt。硬件可用显存及各模块兼容性在正式实验前测量。
参阅 [复现说明](docs/reproduction.md) 与 [数据来源](docs/data_sources.md)。
CUDA版PyTorch按官方适配方式安装，其余依赖按 requirements 分组配置。
尚未验证的模块运行命令不提前写入。

## 全任务进度

| 任务 | 状态 | 对比指标 | 实际结果 | 可视化加分项 |
|---|---|---|---|---|
| 1 14类工件分类 | 实验与分析完成 | Accuracy、Macro-F1 | 0.8750 / 0.8690 | Grad-CAM、PCA、错误案例、混淆矩阵 |
| 2 BERT与GPT-2情感分类 | 待实现 | — | — | 待按模块落实 |
| 3 YOLO非洲动物检测 | 待实现 | — | — | 待按模块落实 |
| 4 语义分割与SAM | 待实现 | — | — | 待按模块落实 |
| 5 GAN、DCGAN、cGAN与风格迁移 | 待实现 | — | — | 待按模块落实 |
| 6 月度与小时用电量预测 | 待实现 | — | — | 待按模块落实 |
| 7 Omniglot孪生网络、原型网络与MAML | 待实现 | — | — | 待按模块落实 |

## 实验规范

参阅 [实验协议](docs/experiment_protocol.md)。所有正式结果保存配置、种子、划分、环境与代码版本。
报告包括实际对比、误差分析、局限和改进方向。测试答案不参与调参。

## Commit Message

格式：`type(scope): 简要说明`。
类型：feat、fix、docs、test、refactor、chore、perf。

- `feat(task01): 添加ResNet训练入口`
- `fix(task06): 修正时间窗口标签泄漏`
- `docs(task04): 说明SAM提示协议`

## 提交范围

仓库默认Private。数据、权重、缓存、完整训练日志、本地路径及教师原件不提交。
精选结果须检查体积与内容，第三方资源保留来源与许可说明。
