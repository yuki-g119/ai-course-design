"""检查最终PDF段落锚点、公式/字符和附录源码一致性。"""
from pathlib import Path
import ast,json,re,hashlib
import pymupdf

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'report/task01_classification'

def main():
    doc=pymupdf.open(REPORT/'main.pdf')
    pages=[re.sub(r'\s+','',p.get_text()) for p in doc]
    source=(REPORT/'main.tex').read_text(encoding='utf-8')
    checked=[]; unresolved=[]; split=[]
    for paragraph in re.findall(r'\\begin\{samepage\}(.*?)\\par\\end\{samepage\}',source):
        anchors=re.findall(r'[\u4e00-\u9fff]{5,}',paragraph)
        if not anchors: continue
        start=[i+1 for i,p in enumerate(pages) if anchors[0] in p]
        end=[i+1 for i,p in enumerate(pages) if anchors[-1] in p]
        row={'start_anchor':anchors[0],'end_anchor':anchors[-1],'start_pages':start,'end_pages':end}
        if len(start)==len(end)==1:
            checked.append(row)
            if start!=end: split.append(row)
        else: unresolved.append(row)
    core=(ROOT/'src/task01_classification/appendix_core.py').read_text(encoding='utf-8')
    ast.parse(core)
    log=(REPORT/'main.log').read_text(errors='replace')
    last=doc[-1].get_text()
    image_count=0; caption_pairs=[]
    for index,page in enumerate(doc):
        images=page.get_image_info(); image_count+=len(images)
        captions=[]
        for block in page.get_text('dict')['blocks']:
            if block['type']!=0: continue
            content=' '.join(span['text'] for line in block['lines'] for span in line['spans']).strip()
            if re.match(r'^图\s*\d',content): captions.append((content,block['bbox']))
        for image in images:
            candidates=[(content,bbox) for content,bbox in captions if 0<=bbox[1]-image['bbox'][3]<80]
            if candidates:
                content,bbox=min(candidates,key=lambda item:item[1][1]-image['bbox'][3])
                caption_pairs.append({'figure':'图'+re.match(r'^图\s*(\d+)',content).group(1),'page':index+1,'gap_points':round(bbox[1]-image['bbox'][3],2)})
    audit={'pages':len(doc),'checked_paragraphs':len(checked),'split_paragraphs':split,'unresolved_anchor_paragraphs':unresolved,'replacement_characters':sum(p.count('\ufffd') for p in pages),'overfull_warnings':log.count('Overfull'),'undefined_reference_warnings':len(re.findall(r'Reference .*undefined',log)),'appendix_source_identical':(REPORT/'appendix_core.py').read_bytes()==(ROOT/'src/task01_classification/appendix_core.py').read_bytes(),'appendix_ast_valid':True,'source_equals':core.count('='),'rendered_appendix_equals':last.count('='),'source_multiply':core.count('*'),'rendered_appendix_multiply':last.count('*')}
    audit.update(image_count=image_count,image_caption_pairs=caption_pairs)
    audit['pdf_sha256']=hashlib.sha256((REPORT/'main.pdf').read_bytes()).hexdigest()
    target=ROOT/'results/task01_classification/figures/pagination_checks.json'
    target.write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(audit,ensure_ascii=True,indent=2))
    if split or audit['overfull_warnings'] or audit['replacement_characters'] or audit['source_equals']!=audit['rendered_appendix_equals'] or audit['source_multiply']!=audit['rendered_appendix_multiply'] or len(caption_pairs)!=image_count: raise SystemExit(1)

if __name__=='__main__': main()
