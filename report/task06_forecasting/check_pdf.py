"""Extract page boundaries and render every page for visual review."""
import json,math
from pathlib import Path
import pymupdf as fitz
from PIL import Image,ImageOps,ImageDraw
HERE=Path(__file__).resolve().parent
directory=HERE/'review';directory.mkdir(exist_ok=True)
doc=fitz.open(HERE/'main.pdf');rows=[];thumbnails=[]
for i,page in enumerate(doc):
    text=page.get_text();(directory/f'page_{i+1:02}.txt').write_text(text,encoding='utf8')
    blocks=[b for b in page.get_text('dict')['blocks'] if b['type']==0]
    lines=[line for b in blocks for line in b['lines']]
    outside=[]
    for line in lines:
        box=line['bbox']
        if box[0]<50 or box[2]>page.rect.width-48:
            outside.append({'bbox':box,'text':''.join(s['text'] for s in line['spans'])})
    meaningful=[x.strip() for x in text.splitlines() if x.strip() and not x.strip().isdigit()]
    rows.append({'page':i+1,'start':meaningful[:3],'end':meaningful[-3:],'outside_text_margin':outside,'images':len(page.get_images())})
    pix=page.get_pixmap(matrix=fitz.Matrix(1.35,1.35),alpha=False);pix.save(directory/f'page_{i+1:02}.png')
    img=Image.frombytes('RGB',[pix.width,pix.height],pix.samples);img.thumbnail((300,430))
    canvas=Image.new('RGB',(320,460),'#ddd');canvas.paste(img,((320-img.width)//2,10));ImageDraw.Draw(canvas).text((10,440),f'Page {i+1}',fill='black');thumbnails.append(canvas)
for start in range(0,len(thumbnails),6):
    group=thumbnails[start:start+6];sheet=Image.new('RGB',(960,920),'white')
    for j,img in enumerate(group):sheet.paste(img,((j%3)*320,(j//3)*460))
    sheet.save(directory/f'contact_{start//6+1:02}.png')
(HERE/'page_audit.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf8')
print('PAGES',len(doc));print(json.dumps(rows,ensure_ascii=False,indent=2))
