# 同济大学《人工智能》课程设计 · 九项任务
智能制造工程专业　2452983 谷俐

[总报告 PDF](https://github.com/yuki-g119/ai-course-design/blob/main/report/final/人工智能课程设计总报告_2452983_谷俐.pdf) · [项目文件 ZIP](https://github.com/yuki-g119/ai-course-design/raw/refs/heads/main/人工智能课程设计项目文件_2452983_谷俐.zip)

下表页码为正文印刷页码，PDF 阅读器页序加 5。建议先看 PDF 第 5 页的课程要求对照表，再查对应实现。

|章|任务与核查重点|代码位置|正文首页|
|---|---|---|---:|
|1|工件图像分类、架构对照与概率校准|src/task01_classification/ 下的 train.py、calibration.py|1|
|2|SST-2 与 IMDB 本地微调、消融与评价|src/task02_sentiment/ 下的 train.py、run_ablations.py、run_final.py|14|
|3|非洲动物检测、重复隔离与误差分析|src/task03_detection/ 下的 splits.py、train.py、errors.py|33|
|4|监督分割与 SAM 提示分割，区分真值辅助口径|src/task04_segmentation/ 下的 run_core.py、sam_infer.py|54|
|5|生成模型、条件错配负样本与风格迁移|src/task05_generation/ 下的 train_gan.py、mismatch.py、style/transfer.py|70|
|6|月度预测与逐小时固定起点预测|src/task06_forecasting/ 下的 run_monthly.py、run_electricity.py|92|
|7|Omniglot 配对采样与元学习|src/task07_fewshot/ 下的 episodes.py、train.py、stage45.py|113|
|8|IMDB 单条影评请求与单条标签解析、本地接口核对|src/task02_sentiment/llm_imdb/ 下的 formal.py、client.py、parser.py、local_api/|134|
|9|提示词优化、旅游规划回归与销售智能体职责|report/prompt_engineering/ 与 report/提示词/|158|

## 阅读结果时需要区分的条件

- 第 2 章以 25,000 条 IMDB 官方测试影评评估微调模型。第 8 章固定其中 1,000 条做配对比较，Q3、BERT 和 GPT-2 在该子集上分别答对 959、932 和 931 条。
- 第 4 章 SAM 的框来自真值连通区域，融合使用类别先验。第 6 章的 4,416 小时外推只回填预测值，仓库保留汇总结果，原始观测值和带真值的回测明细留在本地。
- 第 9 章两轮测试使用相同的五个用例，完全通过数由 3 例降至 1 例。原始回复和截图与分析分开存放，便于核对。

## 如何查验

本地训练主要使用 Windows、Python 3.10、PyTorch 与 RTX 4060 Laptop GPU（8 GB）。依赖版本见 [环境记录](requirements/environment-lock.txt)。仓库保留分章源稿和总报告，ZIP 只收录提交所需文件。
- 在解压根目录阅读 src/、configs/ 与 tests/。scripts/ 为辅助工具，results/ 仅提供精选汇总。实验图和完整对比表见总报告。部分制图、合并脚本依赖原工作区的中间产物和本机路径，提交包不含完整报告构建环境。
- 按任务选用 requirements/ 中的依赖，在独立环境中安装。将 configs/paths.example.yaml 复制为 configs/paths.local.yaml，按本机数据与权重位置补齐。任务三在原数据准备后运行 python -m src.task03_detection.splits 生成本机冻结路径清单。任务七保留文件名与哈希索引用于核对划分。
- 可在配置环境后运行 python -m pytest tests/test_task07.py。涉及实际数据的检查需先准备数据。各任务的训练与评价入口按上表查阅，运行前核对对应配置。
- 任务八只向模型提供当前影评，不发送整个 CSV。远端请求需要自行授权并配置凭据，可能产生费用。查阅代码和已有汇总无需调用接口。
- 任务九的 archive/prompt_*.txt 为提示输入，record_*.txt 为实测存档，display_*.txt 为排版副本。figures/ 含四张实测截图和四张分析图。两轮各五例，三次重复稳定性仍待复测。
- 按课程提交要求排除原始数据集、逐样本预测明细、盲测真值、预训练及微调权重、缓存、私有配置与请求数据库。模型结构、超参数和实验协议保留。
