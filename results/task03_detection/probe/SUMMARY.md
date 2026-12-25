# 任务三工程实测汇总

仅用于工程可行性，不作为正式模型质量结论。吞吐取第二轮；全量轮时间按 1017 张线性估算，不含验证与保存。

|候选|workers|batch|allocated / MiB|reserved / MiB|第二轮 images/s|预计训练轮 / s|状态|
|---|---:|---:|---:|---:|---:|---:|---|
|n640_b8|2|8|989.8|1096.0|36.26|28.0|passed|
|s640_b16|2|16|3307.4|3686.0|78.50|13.0|passed|
|s640_b16_w4|4|16|3307.4|3686.0|84.50|12.0|passed|
|s640_b8|2|8|1816.8|1992.0|50.21|20.3|passed|
|s800_b16_w4|4|16|5043.1|5210.0|52.74|19.3|passed|
|s800_b4|2|4|1490.4|1552.0|44.10|23.1|passed|
|s800_b8|2|8|2696.4|2830.0|31.91|31.9|passed|
|workers0|0|16|1869.5|2022.0|58.61|17.4|passed|
|workers2|2|16|1869.5|2022.0|62.48|16.3|passed|
|workers4|4|16|1869.5|2022.0|91.93|11.1|passed|

## 正式 100 轮配置建议（未运行，待用户确认）

共同参数：AdamW，lr0=0.001，nbs=16，AMP=True，seed=2026，warmup_epochs=3。

|实验|模型|imgsz|batch|workers|close_mosaic|
|---|---|---:|---:|---:|---:|
|B0|weights/task03_detection/yolov8n.pt|640|16|4|10|
|B1|weights/task03_detection/yolov8s.pt|640|16|4|10|
|A1|weights/task03_detection/yolov8s.pt|640|16|4|20|
|R1|weights/task03_detection/yolov8s.pt|800|16|4|10|

A1 仅相对 B1 将 close_mosaic 从 10 改为 20；R1 相对 B1 改变分辨率，若微批不同则保持 nbs=16 并披露累积差异。
通过有限损失检查不等于证明所有梯度从未溢出；AMP GradScaler 的动态降尺度单独保留在原始 JSON。
保留首次损失字典接口适配失败记录；修复后冒烟从原始预训练权重重新初始化。
正式训练尚未启动；最终 test 未做模型评估；原始目录哈希校验通过。
