# 冻结划分与工程验证协议

本轮仅运行冻结清单生成、两轮冒烟与资源探测，不启动正式 100 轮训练。

- 原始数据：`数据/public/african-wildlife/`，全部文件内容哈希在运行前后校验。
- 派生副本：`数据/processed/task03_detection/frozen_v1/`。图像及整份标签逐字节复制；Ultralytics 的 `.cache` 只在派生目录生成。
- 全部官方 test 保留；开发侧优先 val；开发同划分按图像相对路径的 Python 字典序保留一个副本。最终 train / val / test = 1017 / 222 / 227。
- `frozen.yaml` 是完整数据配置；每次工程训练另外生成不含 `test` 字段的配置，只训练 train、验证 val。
- 跨划分图像路径与 SHA-256 交集均为零；test 内部重复按冻结政策保留。
- 冒烟从原始 YOLOv8n 权重初始化，训练两轮。其验证数字仅证明指标提取通路可用，不作为正式模型对比。
- 所有资源候选均独立进程、从原始预训练权重初始化；固定随机抽取 256 张内部训练图，种子 2026，两轮训练，FP16 AMP。
- 统一显式 AdamW、lr0=0.001、weight_decay=0.0005、nbs=16。探测 warmup_epochs=0，避免短探测期间累积步数尚未稳定；冒烟 warmup_epochs=1。
- batch=16/8/4 对应稳定累积 1/2/4，有效名义批量均为 16。训练末尾不足一个批次及框架跨轮更新边界不保证每次更新恰好 16 张。
- 训练轮计时以 CUDA synchronize 保护开始与结束，包括数据加载、增强、前后向、优化器与有限损失检查，不含该轮验证。保留两轮耗时，并额外给出第二轮稳态吞吐。
- 峰值为 PyTorch allocated / reserved，单位 MiB，不等于 nvidia-smi 的整卡占用。探测在训练开始时重置峰值，并在训练轮结束读取，未把末轮验证纳入训练峰值。
- 全量轮耗时由 256 张吞吐线性估计，不包含验证、保存和首次初始化；不能冒充实际完整轮耗时。
- Ultralytics 即使 val=False 也会在最后一轮验证，本探测仍只允许读取内部 val；质量指标不参与本轮模型优劣结论。
- 单次候选、两轮测量存在系统温度、后台负载与随机增强波动；workers 的最优设置仅适用于当前工程探测条件。
- 800 分辨率只声称在被测批量范围内可用，不把通过 batch=8 或 16 解释为设备的绝对最大批量。

## 运行命令（仓库根目录 PowerShell）

```powershell
& 'F:\pytorch_gpu\venv\Scripts\python.exe' -m src.task03_detection.splits
& 'F:\pytorch_gpu\venv\Scripts\python.exe' -m unittest tests.test_task03_splits -v
& 'F:\pytorch_gpu\venv\Scripts\python.exe' -m src.task03_detection.smoke
& 'F:\pytorch_gpu\venv\Scripts\python.exe' -m src.task03_detection.probe
```

也可用 `-m src.task03_detection.probe --case s800_b8` 单独复测候选。重复运行产生独立 Ultralytics run 目录；结构化 JSON 为对应候选最近一次结果，归档历史结果后再进行需要保留历史的复测。
