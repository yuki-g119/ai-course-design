# 同济大学《人工智能》课程设计

智能制造工程专业（学号 `2452983` · 谷俐）课程设计完整仓库，覆盖全部 **7 项核心实验模块 + 提示词工程与智能体开发实践**，坚持数据防泄漏审计、公平对照实验、配对统计检验、白盒/工程可视化与全链路可复现交付。

## 全部任务成果总览（8 / 8 已完成）

| 模块 | 核心方法与对比方案 | 核心实测结果 | 可视化与提高项亮点 | 最终报告 PDF |
|---|---|---|---|---|
| **任务 1 · 图像分类** | 14 类工件分类：ResNet、ConvNeXt、Swin-T 迁移学习与消融 | 验证选定 ConvNeXt，测试 Accuracy **87.50%**，Macro-F1 **0.8690** | Grad-CAM、PCA 特征可视化、混淆矩阵、错例剖析 | [task01_classification/main.pdf](report/task01_classification/main.pdf)（12 页） |
| **任务 2 · 情感分类（综合）** | 三范式对照：TF-IDF+LR、本地微调 BERT/GPT-2（SST-2 & IMDB，10 模型）+ 同济平台 `Qwen4-35B-A3B` API（4 提示 × 1,000 条 + 4 次补跑）+ 本地 FastAPI 封装 | 全量 IMDB：BERT 512 **94.01%** / GPT-2 512 **93.74%**；同集 1,000 条：结构化 JSON（Q3）**95.90%** 显著领先 BERT（93.20%, Holm *p*=0.0053）与 GPT-2（93.10%） | **PCA 特征投影、按词遮挡特征重要性、Attention 注意力热力图**、双路径架构图、配对统计与帕累托成本图 | [task02_sentiment/combined/main.pdf](report/task02_sentiment/combined/main.pdf)（27 页） |
| **任务 3 · 目标检测** | 非洲动物检测：YOLOv8+ 预训练微调、数据去重隔离、操作点阈值与多组消融 | 代表模型 B0 完成 100 轮完整训练与 227 张测试图（375 实例）冻结评估与 GPU 基准 | 特征可视化、逐类误差解剖、PR/混淆矩阵与推理吞吐基准 | [task03_detection/main.pdf](report/task03_detection/main.pdf)（21 页） |
| **任务 4 · 图像分割（含 SAM 加分项）** | 斯坦福背景 8 类分割：ResNet-34 骨干 U-Net / DeepLabv3+（CE 与 CE+Dice）+ **本地代码部署 SAM `vit_b`（期末 +10 分加分项）** | 监督模型测试 mIoU **0.7300–0.7456**；代码部署 SAM 框提示融合 mIoU **0.8245**，点提示 **0.5917** | 空间特征 PCA、2,924 连通区域误差分析、分口径显存/吞吐基准与 SAM 核心代码附录 | [task04_segmentation/main.pdf](report/task04_segmentation/main.pdf)（16 页） |
| **任务 5 · 生成与风格迁移** | 手写数字生成（原始 GAN / DCGAN / cGAN）+ 退化机制诊断 + 神经风格迁移单因素消融 | 完成三类 GAN 独立评估器定量对比、归一化退化归因与风格/内容权重消融 | 生成样本网格、卷积核与特征可视化、风格迁移对比矩阵 | [task05_generation/main.pdf](report/task05_generation/main.pdf)（18 页） |
| **任务 6 · 时间序列预测** | 子任务 6.1：3 个月度数据集 8:2 多模型对照（LSTM/NBEATS/NHiTS/DLinear/AutoFormer/Informer + 超参优化）；子任务 6.2：2004–2010 小时用电量历史回测与 4,416 小时外推盲测 | 全链路防泄漏滑动窗口与递归外推，完成冻结外推与独立盲测 | 预测曲线对比、误差诊断分布、计算资源开销与核心代码 | [task06_forecasting/main.pdf](report/task06_forecasting/main.pdf)（20 页） |
| **任务 7 · 小样本学习** | Omniglot 5-way 1-shot & 3-shot：孪生网络、原型网络（ProtoNet）与 MAML 统一实现与配对检验 | 核心欧氏 ProtoNet 取得最高 1-shot/3-shot 测试精度，完整配对统计与多维消融 | 嵌入空间可视化、MAML 内循环适应过程分析与误差剖析 | [task07_fewshot/main.pdf](report/task07_fewshot/main.pdf)（21 页） |
| **提示词工程与智能体开发** | 课后实践一二三：基础提示词优化、旅游规划智能体设计与同集回归、企业销售查询智能体职责分工 | 完整多轮实测记录、软硬约束核验与端到端架构设计 | 智能体闭环架构图、评测矩阵与真实交互截图 | [prompt_engineering/main.pdf](report/prompt_engineering/main.pdf)（38 页） |

> 注：任务二另保留了独立的原本地微调报告 [report/task02_sentiment/main_reviewed.pdf](report/task02_sentiment/main_reviewed.pdf)（19 页）与云端 API 扩展报告 [report/task02_sentiment/llm_imdb/main.pdf](report/task02_sentiment/llm_imdb/main.pdf)（24 页），最终提交推荐使用整合综合版 [report/task02_sentiment/combined/main.pdf](report/task02_sentiment/combined/main.pdf)。

## 仓库目录导航

| 目录 | 职责说明 |
|---|---|
| `src/` | 全部七个实验模块的训练、推理、API 采集、审计与绘图源码 |
| `configs/` | 各任务实验配置、提示词模板与路径约定 |
| `scripts/` | 数据准备、只读哈希核验与报告自检脚本 |
| `results/` | 冻结清单、最终评测指标、统计表与高分辨率图表 |
| `report/` | 全部 8 份 LaTeX 源码、自动化核验脚本与最终编译 PDF |
| `docs/` | 数据来源、实验协议与复现说明 |
| `tests/` | 数据隔离、模型推理与 API 幂等账本单元测试 |

## 运行与复现环境

- **基础环境**：Windows、Python 3.10、PyTorch 2.12.0+cu126、RTX 4060 Laptop GPU（8 GiB VRAM）。
- **依赖锁定**：见 [requirements/environment-lock.txt](requirements/environment-lock.txt) 及各任务专属依赖文件。
- **报告编译**：全部 8 份 LaTeX 报告均通过 Tectonic（XeTeX 引擎 + `ctexart`）零警告编译，支持离线复现（无需重新训练或消耗云端 API 额度）。
