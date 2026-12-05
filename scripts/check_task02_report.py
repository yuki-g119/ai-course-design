"""Check report provenance, cached metrics, figures, paragraphs and PDF layout."""
from pathlib import Path
import csv,json,re,hashlib
import numpy as np
import pymupdf
from PIL import Image,ImageDraw
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'report/task02_sentiment'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    provenance=json.loads((REPORT/'report_provenance.json').read_text(encoding='utf8'))
    doc=pymupdf.open(REPORT/'main.pdf');pages=[re.sub(r'\s+','',p.get_text()) for p in doc]
    log=(REPORT/'main.log').read_text(errors='replace');source=(REPORT/'main.tex').read_text(encoding='utf8')
    checks={'pages':len(doc),'source_files_verified':0,'cached_models_verified':0,'submission_files_verified':0,
            'paragraphs_checked':0,'split_paragraphs':[],'unresolved_paragraphs':[],
            'overfull_warnings':len(re.findall('Overfull',log)),
            'missing_glyph_warnings':len(re.findall('Missing character',log)),
            'undefined_reference_warnings':len(re.findall(r'Reference .* undefined',log)),
            'replacement_characters':sum(p.get_text().count('\ufffd')+p.get_text().count('\uffff') for p in doc),
            'table_count':len(provenance['tables']),'selected_images':len(provenance['selected_figures'])}
    for name,digest in provenance['sources'].items():
        assert sha(ROOT/name)==digest,name
        checks['source_files_verified']+=1
    all_text=''.join(pages)
    baseline_path=REPORT/'revision_baseline.json'
    if baseline_path.exists():
        baseline=json.loads(baseline_path.read_text(encoding='utf8'))
        assert baseline['tables']==provenance['tables']
        assert baseline['final_models']==provenance['final_models']
        assert all(provenance['sources'][k]==v for k,v in baseline['sources'].items())
        checks['original_table_values_unchanged']=True
        checks['original_final_metrics_unchanged']=True
    assert r'\mbox{1 MiB = $2^{20}$ 字节}' in source
    superscript=False
    for page in doc:
        for block in page.get_text('dict')['blocks']:
            for line in block.get('lines',[]):
                spans=line['spans'];text=''.join(s['text'] for s in spans)
                if 'MiB =' in text:
                    for index,span in enumerate(spans):
                        if span['text']=='20' and index and spans[index-1]['text']=='2':
                            base=spans[index-1]
                            superscript=span['size']<base['size'] and span['origin'][1]<base['origin'][1]-2
    assert superscript
    checks['mib_superscript_geometry_verified']=True
    for header,value in [('重复剔除','366'),('冲突隔离','10')]:
        h=doc[1].search_for(header)[0]
        candidates=[r for r in doc[1].search_for(value) if h.y1<r.y0<h.y1+35]
        assert any(abs((r.x0+r.x1-h.x0-h.x1)/2)<2 for r in candidates)
    checks['table2_366_and_10_column_alignment_verified']=True
    for name,metrics in provenance['final_models'].items():
        folder=ROOT/'results/task02_sentiment/final'/name
        with (folder/'predictions.csv').open(encoding='utf8') as f:rows=list(csv.DictReader(f))
        y=[int(r['true_label']) for r in rows];pred=[int(r['pred_label']) for r in rows]
        assert len(rows)==metrics['n']
        assert abs(accuracy_score(y,pred)-metrics['accuracy'])<1e-12
        assert abs(f1_score(y,pred,average='macro')-metrics['macro_f1'])<1e-12
        assert confusion_matrix(y,pred,labels=[0,1]).tolist()==metrics['confusion_matrix']
        assert sha(folder/'predictions.csv')==json.loads((folder/'complete.json').read_text())['prediction_sha256']
        for key in ['accuracy','macro_f1']:assert f'{metrics[key]:.4f}' in all_text
        for c in ['0','1']:
            for key in ['precision','recall','f1-score']:assert f"{metrics['per_class'][c][key]:.4f}" in all_text
        checks['cached_models_verified']+=1
        if (folder/'SST-2.tsv').exists():
            with (folder/'SST-2.tsv').open(encoding='utf8') as f:submission=list(csv.DictReader(f,delimiter='\t'))
            assert len(submission)==1821
            assert [int(r['index']) for r in submission]==list(range(1821))
            assert {r['prediction'] for r in submission}<={'0','1'}
            checks['submission_files_verified']+=1
    for paragraph in provenance['paragraphs']:
        anchors=re.findall(r'[\u4e00-\u9fff]{5,}',paragraph)
        if not anchors:continue
        start=[i+1 for i,p in enumerate(pages) if anchors[0] in p];end=[i+1 for i,p in enumerate(pages) if anchors[-1] in p]
        if len(start)==len(end)==1:
            checks['paragraphs_checked']+=1
            if start!=end:checks['split_paragraphs'].append({'start':start,'end':end,'anchor':anchors[0]})
        else:checks['unresolved_paragraphs'].append({'anchor':anchors[0],'start':start,'end':end})
    figure_pages=[];page_map=[]
    overlaps=[]
    for i,page in enumerate(doc):
        lines=[line for line in page.get_text().splitlines() if line.strip()]
        images=page.get_image_info()
        for a in range(len(images)):
            for b in range(a+1,len(images)):
                intersection=pymupdf.Rect(images[a]['bbox']) & pymupdf.Rect(images[b]['bbox'])
                if not intersection.is_empty and intersection.get_area()>1:overlaps.append(i+1)
        figure_pages.extend([i+1]*len(images))
        captions=[b for b in page.get_text('blocks') if re.match(r'图\s*\d',b[4])]
        if images:assert captions,f'Images without caption on page {i+1}'
        page_map.append({'page':i+1,'start':lines[:2],'end':lines[-3:],'images':len(images)})
    checks['rendered_images']=len(figure_pages);assert len(figure_pages)==checks['selected_images']
    checks['overlapping_image_pages']=overlaps;assert not overlaps
    checks['page_map']=page_map;checks['pdf_sha256']=sha(REPORT/'main.pdf')
    save_path=REPORT/'report_checks.json';save_path.write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf8')
    out=ROOT/'runs/task02_report_review';out.mkdir(exist_ok=True)
    contact=Image.new('RGB',(1600,600*((len(doc)+3)//4)),'#dddddd')
    for i,page in enumerate(doc):
        target=out/f'page-{i+1}.png';page.get_pixmap(matrix=pymupdf.Matrix(1.5,1.5)).save(str(target))
        im=Image.open(target);im.thumbnail((395,570));contact.paste(im,((i%4)*400,(i//4)*600))
        ImageDraw.Draw(contact).text(((i%4)*400+5,(i//4)*600+574),str(i+1),fill='black')
    contact.save(out/'contact.png')
    print(json.dumps({k:v for k,v in checks.items() if k!='page_map'},ensure_ascii=True,indent=2))
    assert not checks['split_paragraphs']
    assert not checks['overfull_warnings'] and not checks['missing_glyph_warnings'] and not checks['replacement_characters']
if __name__=='__main__':main()
