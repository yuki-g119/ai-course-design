"""渲染每页、保存起止模块和数值/来源核对记录。"""
import json,hashlib,re
from pathlib import Path
import pymupdf
from PIL import Image,ImageDraw

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def main():
    document=pymupdf.open(HERE/'main.pdf');out=HERE/'rendered';out.mkdir(exist_ok=True);rows=[]
    for i,page in enumerate(document):
        page.get_pixmap(matrix=pymupdf.Matrix(1.25,1.25)).save(out/f'page_{i+1:02}.png')
        text=page.get_text();blocks=[b for b in page.get_text('blocks') if b[6]==0]
        rows.append({'page':i+1,'start':text[:140],'end':text[-180:],'text_outside_page':any(b[0]<0 or b[2]>page.rect.width+1 or b[1]<0 or b[3]>page.rect.height+1 for b in blocks),'replacement_character':'\ufffd' in text})
    for start in range(0,len(rows),4):
        sheet=Image.new('RGB',(1000,1420),'#cccccc');draw=ImageDraw.Draw(sheet)
        for k,row in enumerate(rows[start:start+4]):
            image=Image.open(out/f"page_{row['page']:02}.png");image.thumbnail((486,680));x=(k%2)*500+7;y=(k//2)*710+22;sheet.paste(image,(x,y));draw.text((x,y-18),f"Page {row['page']}",fill='black')
        sheet.save(out/f'contact_{start//4+1}.png')
    provenance=json.loads((HERE/'report_provenance.json').read_text(encoding='utf8'))
    hashes=all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in provenance['sources'].items())
    log=(HERE/'main.log').read_text(encoding='utf8',errors='replace')
    all_text=''.join(page.get_text() for page in document)
    numeric_tokens=set(re.findall(r'\d+\.\d+','\n'.join(p.read_text(encoding='utf8') for p in (HERE/'tables').glob('*.tex'))))
    missing_numbers=sorted(n for n in numeric_tokens if n not in all_text)
    checks={'pages':len(document),'all_source_hashes_unchanged':hashes,'table_numeric_tokens_checked':len(numeric_tokens),'missing_table_numeric_tokens':missing_numbers,'overfull_box_count':len(re.findall('Overfull',log)),
            'missing_character_count':len(re.findall('Missing character',log)),'page_reviews':rows,'visual_review_required':True}
    (HERE/'report_checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(checks,ensure_ascii=True))
if __name__=='__main__':main()
