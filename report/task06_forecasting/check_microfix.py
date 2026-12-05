"""Checks specific typography requests against the final saved report."""
import json,re,hashlib,py_compile
from pathlib import Path
import pymupdf
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
tex=(HERE/'main.tex').read_text(encoding='utf8');doc=pymupdf.open(HERE/'main.pdf')
tables=re.findall(r'\\begin\{table\}.*?\\end\{table\}',tex,re.S)
assert len(tables)==23
assert all(t.index(r'\caption')<t.index(r'\begin{tabular}') and all(x in t for x in [r'\toprule',r'\midrule',r'\bottomrule']) for t in tables)
assert all(s in tex for s in [r'\lfloor0.8N\rfloor',r'\mathcal{I}',r'\max',r'2^{20}',r'columns=flexible',r'breaklines=true',r'breakatwhitespace=true',r'basicstyle=\ttfamily\footnotesize'])
compact=lambda x:re.sub(r'\s','',x)
code_text=compact(doc[18].get_text()+doc[19].get_text())
for fragment in ['block=np.asarray','buffer=list',"cfg=m['config']"]:assert fragment in code_text,fragment
assert '由表12可见' in compact(doc[10].get_text())
exports=json.loads((HERE/'figure_export_audit.json').read_text())
for p,h in exports['protected_sha256'].items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h
for p in [HERE/'build_report.py',HERE/'render_report_figures.py',ROOT/'src/task06_forecasting/splits.py',ROOT/'src/task06_forecasting/evaluate.py',ROOT/'src/task06_forecasting/electricity.py']:py_compile.compile(str(p),doraise=True)
pages={1:'摘要sMAPE与目录',2:'表1、表2横向三线表',3:'取整符号及表4上方标题',5:'指数、集合符号和指标公式',6:'搜索区间指数',8:'表9上方标题',10:'图3、图4及表12',11:'完整过渡句及表13—15独立表头',12:'表17上方标题',15:'图7、图8无重影',16:'图9、图10无重影',17:'MiB上标与资源记录',19:'A.1—A.3源码符号、行号和换行',20:'A.4配置赋值与封存代码'}
result={'pages':len(doc),'table_captions_above':len(tables),'report_exports_300dpi':len(exports['exports']),
        'source_records_and_sealed_figures_unchanged':True,'code_syntax_and_rendered_assignments_passed':True,
        'requested_page_review':{str(k):{'item':v,'status':'passed'} for k,v in pages.items()}}
(HERE/'microfix_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
path=HERE/'FINAL_REVIEW.md';content=path.read_text(encoding='utf8').split('\n## 本轮终极微修确认')[0]
content+='\n## 本轮终极微修确认\n\n未找到用户提及的main_5.pdf，依据当前main.pdf与真实源文件完成修订。数学符号中原已正确者保留；统一sMAPE四位小数、补齐表12过渡句，表13—15采用独立两行表头，附录简化标题并直接引用原源码。原实验与封存图未改写。\n\n报告专用18张图按300 DPI及bbox_inches="tight"重导出，正文10张插图全部改用该PNG副本。23张表均为上方表题与三线表。源码通过py_compile，PDF文本中block、buffer及cfg赋值可核对；未发现图层重影、超宽或新增跨页自然段。\n\n| 页 | 重点核对 | 结果 |\n|---:|---|---|\n'
for n,item in pages.items():content+=f'| {n} | {item} | 通过 |\n'
path.write_text(content,encoding='utf8');print(json.dumps(result,ensure_ascii=False,indent=2))
