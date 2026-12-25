# 任务三：非洲动物图片目标检测正式报告

报告已完成正文、数据驱动表格、图表引用与 LaTeX 编译。作者：2452983 谷俐。

- [正式 PDF](main.pdf)
- [LaTeX 源码](main.tex)
- [逐页检查记录](PAGE_REVIEW.md)
- [机器可读自检](report_checks.json)
- [数值及素材来源哈希](report_provenance.json)
- [渲染版本与页面哈希](render_manifest.json)

全稿 21 页、17 张三线表、14 幅图，覆盖摘要、8 个正文章节、参考资料与附录 A。
附录直接引用 appendix_core.py 和实际 benchmark.py 的 CUDA Event 函数；均通过语法检查。

## 冻结结论与研究边界

冻结划分为 train 1,017 / val 222 / test 227。保留全部官方 test，包括其内部重复副本；
整份代表标签原样保留，原始 3,010 个文件内容哈希未改动。

代表模型 B0 在 test 前依据 val mAP50-95 锁定，测试 mAP50=0.9616、mAP50-95=0.8111。
R1 测试分数最高的事实完整报告，不据此更换代表模型、权重或阈值。
A1 的最佳轮次 79 早于第 81 轮策略干预；B1/A1 前 80 轮记录完全一致。

指标、时间、显存与基准均读取 results/task03_detection/ 的真实记录。
原始实验产物不改写；报告重绘图片只写入本目录 figures/。
报告不新增训练或测试推理，附录核验仅读取预测缓存。
单种子、test 内部重复、小目标低样本量以及特征响应非因果等局限均保留。

## 重新生成、编译与检查

在仓库根目录执行：

~~~powershell
& 'F:\pytorch_gpu\venv\Scripts\python.exe' scripts/build_task03_report.py
~~~

该入口依次运行数据驱动生成器、Tectonic、自动核验与逐页渲染。
Tectonic 使用本机已安装的 C:\Users\lenovo\AppData\Local\Programs\Tectonic\tectonic.exe，
等宽字体为 Windows Consolas；Fontconfig 配置及缓存隔离在本目录 build/。

- 正文生成器：src/task03_detection/report.py
- 编译入口：scripts/build_task03_report.py
- 数值及版面核验：scripts/check_task03_report.py
- 页面渲染：scripts/render_task03_report.py
- 核心缓存审计：src/task03_detection/appendix_core.py

渲染优先使用本机 Poppler，未安装时回退 PyMuPDF。
重编译会清除“已视觉复核”状态；需要实际逐页检查最新渲染后才能重新确认该状态。
Tectonic 输出的“本机字体绝对路径”提示属于本地环境依赖，不是缺字或版面错误。

## 自检口径

自动检查正文段落起止 PDF 目标是否同页、图像边界与重叠、表格数值所在页、
MiB 上标的字号和纵向位置，以及附录的赋值号、星号和循环解包。
304 个表格数值、40 个引用源文件和 111 个结构化结果文件均完成核对。
完整逐页主题与视觉复核状态以 PAGE_REVIEW.md 和 report_checks.json 为准。

坐标复核摘要中的 applied=False 是冻结政策应用前的历史状态；
实际划分以 audit/frozen_summary.json、frozen_manifest.json 及配置清单为准。

