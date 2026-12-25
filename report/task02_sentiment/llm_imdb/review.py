import pymupdf as pdf
from pathlib import Path
from PIL import Image
import re,hashlib,json,shutil,subprocess
D=Path(__file__).resolve().parent
R=D.parents[2]
O=R/'runs/task02_sentiment/llm_imdb/review07'
O.mkdir(exist_ok=True,parents=True)
doc=pdf.open(D/'main.pdf')
for old in O.glob('p-*.png'):old.unlink()
if shutil.which('pdftoppm'):
    subprocess.run(['pdftoppm','-scale-to','1250','-png',str(D/'main.pdf'),str(O/'p')],check=True)
else:
    for i,p in enumerate(doc):
        s=1250/max(p.rect.width,p.rect.height)
        p.get_pixmap(matrix=pdf.Matrix(s,s)).save(O/f'p-{i+1:02}.png')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
data={'sha256':sha(D/'main.pdf'),'original':sha(D.parent/'main_reviewed.pdf'),'pages':[]}
log=(D/'main.log').read_text(encoding='utf8',errors='replace')
data['warnings']=re.findall(r'^.*(?:Overfull|undefined|Missing character|LaTeX Font Warning).*$',log,re.M)
titles=['首页、摘要与目录','研究设计','语料与抽样','系统架构','提示词开发','分类总表','分类别表现','提示词消融','配对区间','长度分桶','模型一致性','固定错例','请求延迟','Token 与积分','本地一致性','本机吞吐量','结论与参考资料','代码：调用','代码：解析与评价','系统消息','四轮示例','真实响应','配对检验']
titles.insert(6,'四条异常的恢复与复核')
for i,p in enumerate(doc):
    t=p.get_text()
    blocks=[b for b in p.get_text('blocks') if b[1]>55 and b[1]<790]
    imgs=p.get_image_info()
    bounds=[min(b[0] for b in blocks),max(b[2] for b in blocks),max(b[3] for b in blocks)]
    data['pages'].append(dict(page=i+1,topic=titles[i] if i<len(titles) else '?',images=len(imgs),
        invalid=t.count('\ufffd'),bounds=[round(x,1) for x in bounds],footer=t.strip().endswith(str(i+1))))
    if i%6==0: sheet=Image.new('RGB',(1110,1050),'#d3d7db')
    a=Image.open(O/f'p-{i+1:02}.png')
    a.thumbnail((366,519))
    sheet.paste(a,(i%3*370,i%6//3*525))
    if i%6==5 or i==len(doc)-1:sheet.save(O/f'sheet{i//6}.png')
print(len(doc),data['warnings'],[(x['page'],x['bounds'][2]) for x in data['pages']])
print(doc[19].get_text()[-120:])
def norm(t):
    return re.sub(r'\s+|,→|↪','',t)
data['appendix']={}
for name in ['body','post','parser','score','prompt','return','Q1','Q3','Q4','user','shots']:
    t=norm((D/'material'/(name+'.txt')).read_text(encoding='utf8'))
    pages=[p.number+1 for p in doc if t in norm(p.get_text())]
    assert len(pages)==1,name
    data['appendix'][name]=pages[0]
assert data['original']=='6b8e93cd643f098b839592fea027b88a938d3de9b597834221e551bfaec72bb6'
assert len(doc)==24 and not data['warnings']
assert all(x['footer'] and not x['invalid'] and x['images']<=1 for x in data['pages'])
assert sum(x['images'] for x in data['pages'])==11
for name,h in json.loads((D/'material/checksums.json').read_bytes()).items():
    assert sha(D/'material'/name)==h
(D/'report_checks.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
