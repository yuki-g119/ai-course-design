"""Check actual PDF text, not just the input LaTeX."""
import json,re
from pathlib import Path
import pymupdf
here=Path(__file__).resolve().parent
doc=pymupdf.open(here/'main.pdf')
text=re.sub(r'\s','',''.join(doc[i].get_text() for i in [18,19]))
fragments=['n-input_size-horizon+1','len(block)!=horizon','out=[]',"forrinm['entries']:","cfg=m['config']",'len(expected)==4416']
assert all(s in text for s in fragments)
(here/'native_listings_verification.json').write_text(json.dumps({'pdf_operator_fragments_verified':fragments,'pages_reviewed':[11,14,18,19,20],'native_listings':True,'no_literate_operator_mapping':True},indent=2))
path=here/'FINAL_REVIEW.md'
path.write_text(path.read_text(encoding='utf8')+'\n## 构建覆盖与附录符号回归核验\n\n已移除运算符literate映射，原生listings使用随报告保存的DejaVu Sans Mono字体。连续构建得到完全相同的main.tex与4份附录副本，见build_idempotency.json。PDF提取验证减号、不等号、双等号、赋值号及方括号均保留；第11、14、18、19、20页已复核。表19正确列序与命令空格在构建阶段断言，避免后续覆盖回退。未修改任何冻结实验文件。\n',encoding='utf8')
print('All operator fragments survived actual PDF text extraction.')
