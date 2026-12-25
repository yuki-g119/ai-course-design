"""Audit report evidence, numeric rendering, paragraph boundaries and page inventory."""
import hashlib,json,re,py_compile
from pathlib import Path
import pymupdf

ROOT=Path(__file__).resolve().parents[1];HERE=ROOT/'report/task05_generation'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def chinese(s):return ''.join(re.findall(r'[\u4e00-\u9fff]',s))
def paragraphs(tex):
    result=[];start=0
    while True:
        p=tex.find(r'\p{',start)
        if p<0:return result
        depth=1;i=p+3;begin=i
        while depth:
            if tex[i]=='{' and tex[i-1]!='\\':depth+=1
            if tex[i]=='}' and tex[i-1]!='\\':depth-=1
            i+=1
        result.append(tex[begin:i-1]);start=i

def main():
    provenance=json.loads((HERE/'report_provenance.json').read_text(encoding='utf8'))
    for p,h in provenance['sources'].items():assert sha(ROOT/p)==h,p
    for name,h in provenance['generated_figure_hashes'].items():assert sha(HERE/'figures'/name)==h,name
    for name,t in provenance['tables'].items():
        source_table=(HERE/'tables'/f'{name}.tex').read_text(encoding='utf8')
        for row in t['rows']:assert ' & '.join(map(str,row)) in source_table,(name,row)
    for name in provenance['appendix_files']:py_compile.compile(str(ROOT/'src/task05_generation'/name),doraise=True)
    doc=pymupdf.open(HERE/'main.pdf');text=[p.get_text() for p in doc];flat=re.sub(r'\s+','',''.join(text))
    numeric=[]
    for name,t in provenance['tables'].items():
        for row in t['rows']:
            for cell in row:
                clean=str(cell).replace(r'\%','%')
                if re.fullmatch(r'\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?%?',clean):
                    assert clean in flat,(name,cell);numeric.append(clean)
    for name,value in provenance['macros'].items():assert value.replace(r'\%','%') in flat,(name,value)
    source=(HERE/'main.tex').read_text(encoding='utf8');chpages=[chinese(p) for p in text];pchecks=[]
    revision=HERE/'revision_before.json'
    if revision.exists():
        before=json.loads(revision.read_text(encoding='utf8'))['provenance']
        assert before['macros']==provenance['macros']
        assert all(before['tables'][name]['rows']==t['rows'] for name,t in provenance['tables'].items())
        assert before['sources']==provenance['sources'],'Frozen evidence/source changed'
    abstract=re.sub(r'\s+','',text[0].split('摘要',1)[1].split('目录',1)[0])
    expected='cGAN真实标签平滑将同类近重复配对比例由100.00%降至90.27%，同类特征距离由0.3028升至0.4107，但条件准确率由30.00%降至10.00%，未形成整体改善。'
    assert expected in abstract
    assert abstract.endswith('FID。')
    assert 'α' in flat and flat.count('β')>=7 and flat.count('→')>=6
    assert r'\lstinputlisting' in flat
    appendix=re.sub(r'\s+','',''.join(text[14:]))
    for token in ('__init__','__name__','__main__'):assert token in appendix,token
    captions=[];figure_captions=[];image_overlap=[]
    for n,page in enumerate(doc):
        captions.extend(int(v) for v in re.findall(r'^表\s*(\d+)(?!\d)',page.get_text(),re.M))
        figure_captions.extend(int(v) for v in re.findall(r'^图\s*(\d+)(?!\d)',page.get_text(),re.M))
        rects=[pymupdf.Rect(i['bbox']) for i in page.get_image_info()]
        for i,a in enumerate(rects):
            for b in rects[i+1:]:
                if (a&b).get_area()>1:image_overlap.append(n+1)
    assert sorted(captions)==list(range(1,12)),captions
    assert sorted(figure_captions)==list(range(1,13)),figure_captions
    assert not image_overlap,image_overlap
    for i,paragraph in enumerate(paragraphs(source)):
        c=chinese(paragraph);a=c[:18];b=c[-18:]
        starts=[n+1 for n,p in enumerate(chpages) if a in p];ends=[n+1 for n,p in enumerate(chpages) if b in p]
        assert starts and ends,(i,'unresolved',a,b)
        common=set(starts)&set(ends);assert common,(i,'paragraph crossed pages',starts,ends)
        pchecks.append({'paragraph':i+1,'page':min(common)})
    log=(HERE/'main.log').read_text(encoding='utf8',errors='replace')
    diagnostics={k:len(re.findall(pattern,log)) for k,pattern in [('overfull',r'Overfull'),('underfull',r'Underfull'),('missing_glyphs',r'Missing character'),('undefined_references',r'Reference .* undefined')]}
    assert not any(diagnostics.values()),diagnostics
    assert sum(t.count('\ufffd') for t in text)==0
    assert '=' in text[14] and '*' in ''.join(text[15:])
    assert 'counts' not in ''.join(text[14:]) or '=' in ''.join(text[14:])
    # Verify superscript by geometry, not flattened text "220".
    superscript=False
    for p in doc:
        for block in p.get_text('dict')['blocks']:
            for line in block.get('lines',[]):
                spans=line['spans'];joined=''.join(s['text'] for s in spans)
                if 'MiB =' in joined:
                    for i,s in enumerate(spans):
                        if s['text']=='20' and i:
                            previous=spans[i-1]
                            if previous['text'].endswith('2') and s['size']<previous['size'] and s['origin'][1]<previous['origin'][1]-2:superscript=True
    assert superscript,'MiB exponent not rendered as superscript'
    page_records=[];bounds=[]
    for n,p in enumerate(doc):
        for b in p.get_text('dict')['blocks']:
            if b['type']==0:
                x0,y0,x1,y1=b['bbox']
                if x0<35 or x1>p.rect.width-30 or y0<20 or y1>p.rect.height-20:bounds.append({'page':n+1,'bbox':list(b['bbox'])})
        lines=p.get_text().splitlines();body=lines[:-1] if lines and lines[-1].isdigit() else lines
        page_records.append({'page':n+1,'start':' / '.join(body[:3]),'end':' / '.join(body[-3:]),'images':len(p.get_image_info()),'paragraphs_cross_page':False,'text_outside_safe_bounds':False})
    assert not bounds,bounds
    result={'pages':len(doc),'source_hashes_verified':len(provenance['sources']),'tables_verified':len(provenance['tables']),
            'numeric_cells_verified':len(numeric),'macros_verified':len(provenance['macros']),'paragraphs_verified':len(pchecks),
            'diagnostics':diagnostics,'mib_superscript_verified':superscript,'appendix_sources_py_compile':'passed','operators_equal_multiply_present':True,
            'revision_data_rows_macros_sources_unchanged':revision.exists(),'unique_table_captions':captions,'overlapping_image_pages':image_overlap,
            'unique_figure_captions':figure_captions,
            'abstract_complete':True,'alpha_beta_arrows_visible':True,'double_underscores_visible':True,
            'page_inventory':page_records,'paragraph_pages':pchecks,'pdf_sha256':sha(HERE/'main.pdf')}
    (HERE/'report_checks.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    lines=['# 任务五最终PDF逐页自检','',f"共{len(doc)}页；{len(numeric)}个数值单元、{len(provenance['macros'])}个数值宏和{len(provenance['sources'])}个来源哈希核验通过。",'',
           '| 页码 | 起始模块/内容 | 结束内容 | 段落跨页/越界 |','|---|---|---|---|']
    for r in page_records:lines.append(f"| {r['page']} | {r['start']} | {r['end']} | 无 |")
    lines+=['','此表记录自动检查；逐页渲染的人工视觉审校结论另见VISUAL_REVIEW.md。MiB上标已按PDF字符几何位置核验。附录由真实源文件直接引用且语法检查通过。']
    (HERE/'PAGE_REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('page_inventory','paragraph_pages')},ensure_ascii=True))

if __name__=='__main__':main()
