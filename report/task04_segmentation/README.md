# 语义分割与SAM报告

按阶段保留真实记录，最终测试与报告定稿在方案冻结后的后续阶段执行。

- [阶段①数据审计与固定划分](STAGE01.md)
- [阶段②依赖、分割与SAM工程探测](STAGE02.md)
- [阶段③监督核心训练协议](STAGE03.md)
- 阶段③实测汇总：四组完成后运行 `python -m src.task04_segmentation.summarize_core`，
  生成 `STAGE03_RESULTS.md` 与结果目录中的训练曲线；未完成项不会填入数字。

- [阶段④SAM冻结规则与开发实测](STAGE04_RESULTS.md)
- [阶段⑤冻结方案测试、性能基准与报告素材](STAGE05_RESULTS.md)

阶段⑤已在143张测试图上完成统一预测并冻结结果；再次运行evaluate会检查完整性后退出，不重跑完整测试。
## 最终报告

- `main.pdf`：15页完整报告，署名2452983 谷俐；黑色正文、有目录、无页眉。
- `main.tex`：七章正文、公式、图表引用与参考文献。
- `tables/`：9份从实际JSON生成的表格；`figures/`：两张A4错例布局，原始17张素材不覆盖。
- [逐页审校](PAGE_REVIEW.md)、`report_checks.json`、`report_provenance.json`：分页、数值与来源检查。

工作区根目录执行：

```powershell
& 'F:\pytorch_gpu\venv\Scripts\python.exe' report/task04_segmentation/build_report.py
& 'C:\Users\lenovo\AppData\Local\Programs\Tectonic\tectonic.exe' -X compile report/task04_segmentation/main.tex --keep-logs
& 'F:\pytorch_gpu\venv\Scripts\python.exe' report/task04_segmentation/check_report.py
```

以上命令不运行新实验。生成器保持真实JSON取值；检查脚本重新渲染PDF，版面修改后仍需查看rendered中的页面。
