# 任务三正式实验执行协议

已按用户确认冻结 `formal_proposal.yaml`：B0 → B1 → A1 → R1，每组 100 轮、AdamW、lr0=0.001、nbs=16、batch=16、workers=4、AMP、seed=2026。配置与划分清单、原始预训练权重的 SHA-256 记录在 `results/task03_detection/formal/protocol_lock.json`。

## 运行与恢复

```powershell
& 'F:\pytorch_gpu\venv\Scripts\python.exe' -u -m src.task03_detection.train
```

该命令顺序训练四组，完成后自动运行 evaluate、benchmark、errors、visualize，并生成最终总表。不要在已有队列正常运行时再启动第二个队列。

中断后使用同一命令：已经完成且 best.pt 哈希一致的组会跳过；未完成组从本组 last.pt 恢复优化器与训练轮次。首次启动每组均只加载原始预训练权重，不复用工程冒烟或其他组微调权重。若 checkpoint 缺失或无法恢复，停止并保留记录，不偷偷重新开始。

```powershell
& 'F:\pytorch_gpu\venv\Scripts\python.exe' -m src.task03_detection.progress
```

状态与完整轮历史：`results/task03_detection/formal/<组别>/status.json`、`epochs.jsonl`。模型、框架 CSV 与每轮检查点：`runs/task03/formal/<组别>/`。进程日志位于各组 `logs/`，尝试记录位于 `attempts/`。

## 选模与异常

- 训练使用派生的 `train_val_only.yaml`，不包含 test 字段。
- 显式以 val mAP@0.5:0.95 为 fitness 保存 best.pt；完全相同的最大值以最后一轮为准。
- 严格检查实际 AdamW、lr0、batch、nbs、workers、AMP 与累积步数。warmup 与调度产生的逐组学习率单独记录。
- NaN/Inf 损失或非有限模型/EMA 权重直接停止；禁止框架静默修补检查点。OOM 自动降 batch 的重建入口也被禁止。
- 所有损失有限不能证明梯度从未溢出；GradScaler 的自适应缩放逐轮保留。
- 总训练时间包含本进程模型构造、训练、逐轮验证、保存和最终 val，不包含停机间隔。峰值按 PyTorch allocated/reserved、MiB（2^20 字节）记录。
- 断电可能丢失最后一次持久化以后的计时。恢复完整轮的 CSV 指标时明确标记来源，无法恢复的单轮计时/显存置空，不编造。

## 测试边界

全部四组完成后先核验 best.pt 哈希。在 val 上用固定候选 `[0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]` 选择 IoU=0.5 下的 micro-F1 最大阈值，完全同分取较高阈值。代表模型依据训练过程最佳 val mAP50-95 选择，同分按 B0/B1/A1/R1 顺序。

上述结果写入 `evaluation/evaluation_lock.json` 后才能开始 test。test 每组只进行一次统一推理评价，原生预测在同次验证中缓存；后续阈值指标、错例和混淆矩阵读取缓存，不重新推理选阈值。test 评价若中断，保留开始/失败标记，禁止自动重复评价。

AP 使用 conf=0.001、NMS IoU=0.7、max_det=300。最终表的 Precision/Recall/F1 使用 val 冻结置信度、同类置信度降序一对一 IoU≥0.5 匹配；框架曲线摘要 P/R 单独存放。混淆矩阵为类无关 IoU 匹配，用于展示错分物种，行是真值、列是预测，附背景行列。

## 基准与图表

- 纯 GPU：融合后的模型、预分配 NCHW 零张量、CUDA Event、最终同步；含检测头解码，不含预处理/H2D/NMS/IO。
- 分别报告 FP32 与 FP16；batch=1 预热20次、测100次中位数/P95；batch=16预热10次、测50次吞吐。关闭 TF32 与 cudnn benchmark，配置随结果落盘。
- 错例：代表模型 test 图像按固定字典序编号，选前8个包含 FP/FN 的图像，不按展示效果挑选。
- 特征：上述固定错例的前4张，展示第6层前8通道与平均绝对响应。只作描述，不称为 Grad-CAM，不证明因果归因或排除背景捷径。

最终总表：`results/task03_detection/FINAL_RESULTS.md`；机器可读完整记录：`FINAL_SUMMARY.json`。只有全部训练、测试、基准、错例与特征图检查通过后才生成完成标记。
