# 任务五最终报告

最终成稿为 `main.pdf`，源码为 `main.tex`。正文7节、附录A，作者为2452983 谷俐。

`build_report.py` 从冻结JSON自动生成 `numbers.tex`、`tables/` 和报告专用 `figures/`，不运行训练或重新评价测试集。完整来源、数值单元、图像及代码哈希见 `report_provenance.json`。

在项目根目录运行：

```powershell
$py = 'F:\pytorch_gpu\venv\Scripts\python.exe'
& $py report/task05_generation/build_report.py
Push-Location report/task05_generation
try {
    & 'C:\Users\lenovo\AppData\Local\Programs\Tectonic\tectonic.exe' --keep-logs main.tex
} finally {
    Pop-Location
}
& $py scripts/check_task05_report.py
```

报告使用本机Consolas等宽字体和Fandol中文字体；不宣称跨电脑逐位复现。Tectonic的系统字体绝对路径提示不属于缺字或版面溢出。

交付自检：

- `report_checks.json`：来源哈希、表格、数值宏、段落页边界、上标和附录语法检查。
- `PAGE_REVIEW.md`：每页起止内容及检查结论。
- `VISUAL_REVIEW.md`：Poppler逐页渲染与视觉审校记录。
- `delivery_manifest.json`：最终PDF、源码、表格、图像及检查文件的SHA-256。

实验记录仍在 `results/task05_generation/`，基线与诊断分开存放。原始失败检查点、旧阶段日志与真实测试门禁结论均未覆盖；最终报告保留cGAN单侧平滑未形成整体改善的结果。
