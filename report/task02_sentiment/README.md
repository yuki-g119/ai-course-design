# 任务二：英文情感分类最终报告

阶段一至六均已完成。最终报告为 `main.pdf`，LaTeX 源码为 `main.tex`，署名为 **2452983 谷俐**。
报告共 19 页，包含 8 节正文、独立参考文献页、3 个附录、19 张编号表、1 张固定错例对照表和精选的 11 张原始数据派生图。

- `main.pdf`：提交与展示版本（PDF 默认被 Git 忽略，保存在本地）。
- `main.tex`：由真实记录生成的可编辑 LaTeX。
- `report_checks.json`：缓存指标复算、来源哈希、预测格式与分页检查。
- `report_provenance.json`：表格、段落、图表选择和数值来源。
- `STAGE03_RESULTS.md`、`STAGE04_RESULTS.md`、`STAGE05_RESULTS.md`：各阶段详细结果。

最终评价后方案保持冻结。报告生成不重新运行最终评价，也不修改指标。
SST-2 官方 dev 为最终有标签评价，官方 test 仅导出预测；IMDB 官方 test 为最终评价。
训练记录中的关机中断按实际情况说明，未完成过程损失不用于正式结果。

## 重新生成与核验

在仓库根目录运行：

```powershell
& 'F:\pytorch_gpu\venv\Scripts\python.exe' -m src.task02_sentiment.report
Push-Location report/task02_sentiment
& 'C:\Users\lenovo\AppData\Local\Programs\Tectonic\tectonic.exe' --keep-logs main.tex
Pop-Location
& 'F:\pytorch_gpu\venv\Scripts\python.exe' scripts/check_task02_report.py
```

正文与数值生成逻辑位于 `src/task02_sentiment/report.py`，报告字号优化绘图位于 `report_figures.py`。
图表从缓存数值重绘，阶段五原图保留；固定样本注意力首次需要从冻结权重提取，后续复用本地缓存。
修改报告应编辑生成逻辑，避免只修改会被覆盖的 `main.tex`。

## 阶段一审计说明（历史记录）

Run from the repository root using the configured Python environment:

```powershell
python -m src.task02_sentiment.audit
python -m src.task02_sentiment.check_boundaries
python -m src.task02_sentiment.tokenization
python -m src.task02_sentiment.near_duplicates
```

Original files are read-only. Processed JSONL files retain stable source IDs,
raw text, cleaned text, hashes, labels, roles and cleaning version.
Use physical file iteration when reading JSONL: Unicode line separators can
occur inside text, so `str.splitlines()` is inappropriate.

SST-2 official dev is final local evaluation; official test is prediction only.
IMDB official test is final evaluation. Unsupervised reviews are excluded.
Final sets retain their original multiplicity. Exact overlap is removed only
from development data. Conflicting development groups are quarantined.

Near-duplicate auditing queries 500 seeded samples per corpus using hashed
character 5-grams and cosine similarity >= 0.8, retaining the top five other
neighbours. It includes containment flags, does not delete candidates, and is
not exhaustive. Hash collisions and phrase reuse may yield false positives.

Tokenizer lengths include library-provided special tokens. GPT-2 does not
automatically append EOS under this input policy. Statistics on final sets are
descriptive only; length recommendations use train/validation data.
Padding estimates simulate shuffled batches of 16 with seed 2026 and no
multiple-of rounding. They are not measured GPU throughput.

Stage-1 candidate lengths were SST-2 128/64 and IMDB 256/512.
They have since been tested in stages 2-4; the final representatives were
frozen from internal validation before stage-5 evaluation.

Detailed machine-readable records are under `results/task02_sentiment/audit/`.
Tokenizer files are cached under `weights/huggingface/`; stage 1 downloads no
model weights. Set `HF_HUB_OFFLINE=1` to repeat with the prepared cache.
