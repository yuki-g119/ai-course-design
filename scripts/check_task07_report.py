"""数值行核验、来源哈希检查、逐页渲染和页面结构清单。"""
import json
import re
import subprocess
from pathlib import Path
import pymupdf
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'report/task07_fewshot'
POPPLER=Path('C:/Users/lenovo/.codex/cache/task05-poppler/Library/bin/pdftoppm.exe')

def main():
    import sys
    sys.path.insert(0,str(ROOT))
    from src.task07_fewshot.common import RESULTS,read,sha
    from src.task07_fewshot.summarize import IDS
    audit=read(REPORT/'numeric_audit.json')
    assert all(sha(ROOT/name)==digest for name,digest in audit['source_sha256'].items())
    frozen=read(RESULTS/'freeze/stage05_manifest.json')
    assert all(sha(ROOT/r['checkpoint'])==r['checkpoint_sha256'] for r in frozen['models'])
    log=(REPORT/'main.log').read_text(encoding='utf-8',errors='replace')
    issues=[line for line in log.splitlines() if any(x in line for x in ['Overfull','Underfull','Missing character','undefined'])]
    assert not issues,issues
    doc=pymupdf.open(REPORT/'main.pdf')
    final=read(RESULTS/'FINAL_RESULTS.json');core=read(RESULTS/'metrics/STAGE03_RESULTS.json')
    vals={r['run']:r for r in final['stage04']+core['records']}
    rows={r['name']:r for r in final['stage05']}
    checked=[]
    def find_row(page,identifier,values):
        words=page.get_text('words')
        for w in words:
            if w[4]!=identifier:continue
            center=(w[1]+w[3])/2
            same=[v for v in words if abs((v[1]+v[3])/2-center)<2.5]
            text=' '.join(v[4] for v in sorted(same,key=lambda v:v[0])).replace('\u2212','-')
            if all(value in text for value in values):return text
        raise AssertionError((page.number+1,identifier,values))
    for name,identifier in IDS.items():
        r=rows[name];v=vals[name]
        # 人工分页使完整数值主表固定在第6/7/8页，按同行坐标验证列未错位。
        valrow=find_row(doc[5],identifier,[str(r['shot']),str(r['seed']),str(v['best_step']),f"{v['best_accuracy']*100:.4f}"])
        accrow=find_row(doc[6],identifier,[f"{r['accuracy']*100:.4f}",f"{r['bootstrap95'][0]*100:.4f}",f"{r['bootstrap95'][1]*100:.4f}",f"{r['episode_sd']*100:.4f}"])
        comp=find_row(doc[7],identifier,[f"{r[k]:.{p}f}" for k,p in [('train_wall_seconds',2),('peak_allocated_mib',2),('peak_reserved_mib',2),('support_ms',3),('query_ms',3),('complete_ms',3),('complete_p95_ms',3)]])
        checked.append(dict(id=identifier,validation_row=valrow,test_row=accrow,compute_row=comp))
    paired_checked=[]
    for p in final['paired_comparisons']:
        a,b=IDS[p['a']],IDS[p['b']]
        row=find_row(doc[8],a,[b,f"{p['mean_difference']*100:+.4f}",
            f"{p['bootstrap95'][0]*100:+.4f}",f"{p['bootstrap95'][1]*100:+.4f}"])
        paired_checked.append(row)
    out=REPORT/'rendered';out.mkdir(exist_ok=True)
    subprocess.run([str(POPPLER),'-r','110','-png',str(REPORT/'main.pdf'),str(out/'page')],check=True)
    pages=[]
    for i,page in enumerate(doc,1):
        text=page.get_text()
        assert '\ufffd' not in text and len(text.strip())>30
        lines=[s.strip() for s in text.splitlines() if s.strip()]
        blocks=page.get_text('blocks')
        outside=[b[:4] for b in blocks if b[0]<20 or b[1]<15 or b[2]>page.rect.width-20 or b[3]>page.rect.height-15]
        assert not outside,(i,outside)
        png=out/f'page-{i:02d}.png'
        assert png.exists()
        pages.append(dict(page=i,first_lines=lines[:8],last_lines=lines[-5:],
            characters=len(text),image_blocks=sum(b[6]==1 for b in blocks),
            png=png.relative_to(ROOT).as_posix(),render_sha256=sha(png),
            visual_review='pending',paragraph_split='pending'))
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',19)
    for i in range(1,len(doc)+1,2):
        images=[Image.open(out/f'page-{j:02d}.png').convert('RGB') for j in range(i,min(i+2,len(doc)+1))]
        canvas=Image.new('RGB',(sum(im.width for im in images)+20*(len(images)+1),max(im.height for im in images)+45),'#e3e6ea')
        draw=ImageDraw.Draw(canvas);x=20
        for j,im in enumerate(images):
            draw.text((x,7),f'PAGE {i+j}',font=font,fill='black');canvas.paste(im,(x,35));x+=im.width+20
        canvas.save(out/f'review-{i:02d}.png')
    # 第二渲染器复核中文与附录符号，避免只依赖某个 PDF 引擎。
    for i in [0,len(doc)-2,len(doc)-1]:
        doc[i].get_pixmap(matrix=pymupdf.Matrix(1.65,1.65),alpha=False).save(out/f'mupdf-{i+1:02d}.png')
    result=dict(pdf_sha256=sha(REPORT/'main.pdf'),pages=pages,numeric_rows_checked=checked,paired_rows_checked=paired_checked,
        source_and_checkpoint_hashes_unchanged=True,latex_layout_warnings=issues,
        missing_characters=False,render_engine='Poppler 110dpi + selected PyMuPDF 119dpi',
        manual_review_complete=False)
    (REPORT/'page_review.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(f'{len(doc)} pages rendered; 36 main rows + 18 paired rows checked; manual review pending.')

if __name__=='__main__':main()
