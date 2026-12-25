"""Generate local API figures from the measured values only."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from ..data import OUT

d=OUT/'stage06'
data=json.loads((d/'benchmark.json').read_bytes())
navy,teal='#244c77','#00796e'
f,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
for ax,name in zip(axes,('bert','gpt2')):
    rows=[r for r in data['bench'] if r['model']==name]
    for key,c,delta in [('direct',navy,-.19),('http',teal,.19)]:
        bars=ax.bar([i+delta for i in range(3)],[r[key]['reviews_s'] for r in rows],
                    width=.35,color=c,label=key.upper())
        ax.bar_label(bars,fmt='%.1f',padding=3)
    ax.set_xticks(range(3),[r['batch'] for r in rows])
    ax.set(xlabel='Batch size',ylabel='Reviews / second',title='BERT' if name=='bert' else 'GPT-2')
    ax.margins(y=.22)
    ax.spines[['top','right']].set_visible(False)
    ax.legend(loc='upper left',frameon=False,ncols=2)
f.savefig(d/'throughput.png',dpi=300)
plt.close(f)

f,a=plt.subplots(figsize=(11,4))
a.set(xlim=(0,11),ylim=(0,4))
a.axis('off')
def block(x,y,w,label,c):
    a.add_patch(FancyBboxPatch((x,y),w,.88,boxstyle='round,pad=.04,rounding_size=.1',
                               facecolor=c+'0d',edgecolor=c,linewidth=1.4))
    a.text(x+w/2,y+.44,label,ha='center',va='center',color=c,fontsize=10)
def arrow(x,y,u,v):
    a.annotate('',xy=(u,v),xytext=(x,y),arrowprops=dict(arrowstyle='->',color='#627487',lw=1.5))
block(.1,1.55,1.65,'Clean IMDB\nreview text',navy)
for y,c,label,model,output in [
    (2.65,navy,'Local FastAPI\n127.0.0.1','BERT / GPT-2\n512 tokens · FP32','Label + probability\nHTTP JSON'),
    (.45,teal,'Q1–Q4 prompts\nFull review','Tongji API\nQwen4-35B-A3B','Strict parser\nLabel or failure')]:
    block(2.5,y,2.1,label,c)
    block(5.15,y,2.45,model,c)
    block(8.2,y,2.55,output,c)
    arrow(1.8,1.99,2.44,y+.44)
    arrow(4.65,y+.44,5.1,y+.44)
    arrow(7.65,y+.44,8.14,y+.44)
f.savefig(d/'architecture.png',dpi=300,bbox_inches='tight',pad_inches=.05)
plt.close(f)
