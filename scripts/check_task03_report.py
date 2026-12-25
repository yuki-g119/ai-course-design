"""Verify frozen numbers, paragraph destinations, layout and source integrity."""
import argparse
import hashlib
import json
import py_compile
import re
from pathlib import Path
import pymupdf
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report/task03_detection"

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--visual-reviewed",action="store_true")
    args=parser.parse_args()
    provenance=json.loads((REPORT/"report_provenance.json").read_text(encoding="utf-8"))
    doc=pymupdf.open(REPORT/"main.pdf")
    names=doc.resolve_names()
    log=(REPORT/"main.log").read_text(encoding="utf-8",errors="replace")
    checks=dict(pages=len(doc),planned_pages=len(provenance["page_plan"]),source_files_verified=0,
                pdf_sha256=sha(REPORT/'main.pdf'), tex_sha256=sha(REPORT/'main.tex'),
                artifact_files_verified=0,paragraphs_checked=len(provenance["paragraphs"]),
                split_paragraphs=[],missing_destinations=[],image_overlap_pages=[],content_outside_page=[],
                overfull_warnings=len(re.findall("Overfull",log)),
                missing_glyph_warnings=len(re.findall("Missing character",log)),
                undefined_references=len(re.findall(r"(?:Citation|Reference).*undefined",log)),
                replacement_characters=sum(p.get_text().count("\ufffd") for p in doc),
                table_count=len(provenance["tables"]),figure_count=len(provenance["figures"]),
                visual_review_completed=args.visual_reviewed)
    for k,v in provenance["sources"].items():
        assert sha(ROOT/k)==v,k
        checks["source_files_verified"]+=1
    for k,v in provenance["artifact_inventory"].items():
        assert sha(ROOT/k)==v,k
        checks["artifact_files_verified"]+=1
    for p in provenance["paragraphs"]:
        a,b=f'para-{p["id"]}-start',f'para-{p["id"]}-end'
        if a not in names or b not in names:
            checks["missing_destinations"].append(p["id"])
        elif names[a]["page"]!=names[b]["page"]:
            checks["split_paragraphs"].append(dict(id=p["id"],start=names[a]["page"]+1,end=names[b]["page"]+1))
    pages=[]
    for i,page in enumerate(doc):
        images=page.get_image_info()
        for j in range(len(images)):
            for k in range(j+1,len(images)):
                area=(pymupdf.Rect(images[j]["bbox"]) & pymupdf.Rect(images[k]["bbox"])).get_area()
                if area>1:
                    checks["image_overlap_pages"].append(i+1)
        for block in page.get_text("dict")["blocks"]:
            if block["type"]!=0:continue
            for line in block["lines"]:
                rect=pymupdf.Rect(line["bbox"])
                if rect.x0<22 or rect.x1>page.rect.width-22 or rect.y0<18 or rect.y1>page.rect.height-18:
                    checks["content_outside_page"].append(dict(page=i+1,text="".join(s["text"] for s in line["spans"])))
        content=[s for s in page.get_text().splitlines() if s.strip()]
        para_count=sum(names.get(f'para-{p["id"]}-start',{}).get("page")==i for p in provenance["paragraphs"])
        pages.append(dict(page=i+1,module=provenance["page_plan"][i] if i<len(provenance["page_plan"]) else "UNPLANNED",
                          paragraphs=para_count,images=len(images),first_lines=content[:5],last_lines=content[-4:],
                          paragraph_split=False,image_overlap=(i+1 in checks["image_overlap_pages"]),
                          visually_reviewed=args.visual_reviewed))
    normalize=lambda s:re.sub(r"\s+","",s).replace(",","")
    # Each numeric table cell must appear on its own table's PDF page.
    checks["numeric_table_cells_verified"]=0
    table_destinations=sorted([k for k in names if k.startswith('table.caption.')],key=lambda k:int(k.rsplit('.',1)[1]))
    figure_destinations=sorted([k for k in names if k.startswith('figure.caption.')],key=lambda k:int(k.rsplit('.',1)[1]))
    for i,table in enumerate(provenance["tables"],1):
        destination=names[table_destinations[i-1]]["page"]
        content=normalize(doc[destination].get_text())
        for row in table["rows"]:
            for cell in row:
                value=str(cell)
                if re.fullmatch(r"\d+(?:\.\d+)?",value):
                    assert normalize(value) in content,(i,value)
                    checks["numeric_table_cells_verified"]+=1
    for i in range(1,len(provenance["figures"])+1):
        page=names[figure_destinations[i-1]]["page"]
        assert doc[page].get_image_info(),i
    # Check exponent geometry, not text extraction's flattened "220".
    superscript=False
    for page in doc:
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines",[]):
                spans=line["spans"]
                if "MiB =" in "".join(s["text"] for s in spans):
                    for i,s in enumerate(spans):
                        if s["text"]=="20" and i>0:
                            base=spans[i-1]
                            superscript |= ("2" in base["text"] and s["size"]<base["size"]
                                            and s["origin"][1]<base["origin"][1]-2)
    checks["mib_exponent_geometry_correct"]=superscript
    appendix_pages=[p for p in doc if "appendix" in p.get_text().lower() or "elapsed_time" in p.get_text()]
    # Explicitly select the last three appendix pages, excluding body command samples.
    appendix_text=re.sub(r"\s+", "", "".join(p.get_text() for p in list(doc)[names['appendix.A']['page']:]))
    tokens=["MIB=2**20","batch_size*1000.0/mean_batch_ms",
            'state["status"]=="completed"',"forstart,endinevents:",
            "images_per_second=float(batch*1000/times.mean())"]
    checks["appendix_operator_tokens"]={t:t in appendix_text for t in tokens}
    for rel in ["src/task03_detection/appendix_core.py","src/task03_detection/benchmark.py",
                "src/task03_detection/report.py"]:
        py_compile.compile(str(ROOT/rel),doraise=True)
    checks["python_syntax_checks_passed"]=True
    checks["page_review"]=pages
    assert len(doc)==len(provenance["page_plan"])
    for key in ["split_paragraphs","missing_destinations","image_overlap_pages","content_outside_page"]:
        assert not checks[key],(key,checks[key])
    for key in ["overfull_warnings","missing_glyph_warnings","undefined_references","replacement_characters"]:
        assert checks[key]==0,(key,checks[key])
    assert superscript
    assert all(checks["appendix_operator_tokens"].values()),checks["appendix_operator_tokens"]
    checks['appendix_ascii_line_checks']=[]
    for filename,line_range,page_indices in [('appendix_core.py',None,[18,19]),('benchmark.py',(12,34),[20])]:
        source=(ROOT/'src/task03_detection'/filename).read_text(encoding='utf-8').splitlines()
        source=source if line_range is None else source[line_range[0]-1:line_range[1]]
        rendered=re.sub(r'\s+','', ''.join(doc[i].get_text() for i in page_indices))
        nonempty=[s for s in source if s.strip()]
        mismatches=[s for s in nonempty if re.sub(r'\s+','',s) not in rendered]
        assert not mismatches,(filename,mismatches)
        assert '$' not in ''.join(doc[i].get_text() for i in page_indices)
        checks['appendix_ascii_line_checks'].append({'file':filename,'verified_lines':len(nonempty),'mismatches':[]})
    for figure in provenance['figures']:
        with Image.open(REPORT/'figures'/figure['file']) as im:
            assert im.format=='PNG' and im.mode=='RGB' and all(abs(v-300)<0.1 for v in im.info['dpi'])
    checks['all_figures_opaque_300dpi_png']=True
    checks['text_over_figure_images']=[]
    for i,page in enumerate(doc):
        for im in page.get_image_info():
            for block in page.get_text('dict')['blocks']:
                if block['type']!=0:continue
                for line in block['lines']:
                    if (pymupdf.Rect(im['bbox']) & pymupdf.Rect(line['bbox'])).get_area()>1:
                        checks['text_over_figure_images'].append(i+1)
    assert not checks['text_over_figure_images']
    baseline_path=REPORT/'revision_baseline.json'
    if baseline_path.exists():
        baseline=json.loads(baseline_path.read_text(encoding='utf-8'))
        assert baseline['final_metrics']==provenance['final_metrics']
        assert baseline['sources']==provenance['sources']
        assert baseline['artifact_inventory']==provenance['artifact_inventory']
        numeric=lambda tables:[[str(c) for row in t['rows'] for c in row if re.fullmatch(r'\d+(?:\.\d+)?',str(c))] for t in tables]
        assert numeric(baseline['numeric_tables'])==numeric(provenance['tables'])
        checks['frozen_experiment_records_unchanged']=True
    if args.visual_reviewed:
        render=json.loads((REPORT/'render_manifest.json').read_text(encoding='utf-8'))
        assert render['pdf_sha256']==checks['pdf_sha256'] and render['pages']==len(doc)
        for name,digest in render['page_png_sha256'].items():
            assert sha(REPORT/name)==digest,name
        checks['visual_reviewed_pages']=list(range(1,len(doc)+1))
    checks["automatic_checks_passed"]=True
    (REPORT/"report_checks.json").write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding="utf-8")
    lines=["# 任务三报告逐页检查","","|页码|起止模块（本页主题）|段落跨页|图表重叠/越界|视觉复核|",
           "|---:|---|---|---|---|"]
    for p in pages:
        lines.append(f'|{p["page"]}|{p["module"]}|无|无|{"已检查" if args.visual_reviewed else "待人工检查"}|')
    lines += ["",f'自动核验：{checks["source_files_verified"]}个引用源文件、{checks["artifact_files_verified"]}个结果文件哈希未变；'
              f'{checks["paragraphs_checked"]}段正文完整同页；{checks["numeric_table_cells_verified"]}个表格数值定位通过。',
              f'表{checks["table_count"]}张，图{checks["figure_count"]}张；无缺字、溢出、未定义引用和替代字符。',
              "MiB上标通过字体尺寸/纵向位置核验；附录运算符通过PDF文本与Python语法双重检查。"]
    (REPORT/"PAGE_REVIEW.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in checks.items() if k not in ["page_review"]},ensure_ascii=True))

if __name__=="__main__":
    main()

