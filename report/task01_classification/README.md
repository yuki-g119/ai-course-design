# 14类工件分类报告

报告入口为 main.tex，署名2452983 谷俐。黑色正文、有目录、无页眉，附录另起一页。

正文模板为 `template.tex`，生成入口为 `python -m src.task01_classification.report`。
数值从实际JSON记录填入；请修改模板及生成代码，避免只修改会被覆盖的 `main.tex`。

图表显示名称统一由 `src/task01_classification/presentation.py` 管理。
精修图表：`python -m src.task01_classification.polish_figures`。
附录直接引用 `appendix_core.py`，其源文件与正文附录副本由生成器同步。

模板包含防孤行/寡行、正文段落保护、浮动屏障、目录长标题保护及浅灰底代码样式。
编译PDF后运行 `python scripts/check_task01_pagination.py`，检查段落锚点、图与标题同页及附录运算符。
运行前须完成全部扩展实验、评价与推理计时，避免将计划写成已验证结论。
新增消融、Swin-T与padding为探索性补充，保留原始划分与初版结果，不声称新的独立盲测。
