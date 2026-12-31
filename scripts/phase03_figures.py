"""仅重算已存档结果。没有模型加载、训练或网络访问。自仓库根目录运行。"""
import sys,os,json,csv,zipfile,hashlib
from pathlib import Path
if sys.flags.no_site:sys.path.append(str(Path(sys.executable).parent/'Lib/site-packages'))
os.environ['MPLCONFIGDIR']=str(Path('report/task06_forecasting/build/checked/mpl').resolve())
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
assert __debug__
mpl.rcParams.update({'font.family':'Microsoft YaHei','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False,'axes.edgecolor':'#aec0ce','text.color':'#203d55','axes.labelcolor':'#203d55'})
blue,teal,red='#315a81','#187d79','#bf673f'
cm=LinearSegmentedColormap.from_list('scale',['#edf4f6','#80c3be','#174e71'])
def folder(i):return next(Path('results').glob(f'task0{i}_*'))
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def table(p,key):
    with p.open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    idx={v[key]:v for v in rows}
    assert len(rows)==len(idx)
    return idx
def panels(left,right,size=(11,4.4)):
    global fig,l,r
    fig,(l,r)=plt.subplots(1,2,figsize=size,layout='constrained')
    for ax,title in zip((l,r),(left,right)):
        ax.set_title(title,loc='left',pad=15,fontsize=14,color=blue)
def heat(ax,v,x,y,labels,top=1):
    ax.imshow(v,cmap=cm,vmin=0,vmax=top,aspect='auto')
    ax.set_xticks(range(len(x)),x);ax.set_yticks(range(len(y)),y)
    for sp in ax.spines.values():sp.set_visible(False)
    ax.tick_params(length=0,pad=7)
    for (a,b),z in np.ndenumerate(v):
        ax.text(b,a,labels[a][b],ha='center',va='center',color='white' if z>top*.62 else '#19334a',fontsize=10)
def save(i):
    p=next(Path('report').glob(f'task0{i}_*'))/'phase03.png'
    fig.savefig(p,dpi=300,bbox_inches='tight',pad_inches=.12)
    plt.close(fig)
out={}
# 任务一：以共同测试编号对齐，各类别按自身样本数归一化。
D=folder(1)/'metrics'
models=['resnet_basic','resnet_aug_only','resnet_weight_only','resnet_improved','convnext_improved']
data=[table(D/(n+'_predictions.csv'),'number') for n in models]
ids=sorted(data[0])
assert all(sorted(t)==ids for t in data)
y=np.array([int(data[0][k]['true_label']) for k in ids])
assert all([int(t[k]['true_label']) for k in ids]==y.tolist() for t in data)
pr=np.array([[int(t[k]['label']) for k in ids] for t in data])
ok=pr==y
def move(a,b):return [int(np.sum(m)) for m in (a&b,~a&b,a&~b,~a&~b)]
pairs=[(0,1),(0,2),(1,3),(2,3),(3,4)]
moves=np.array([move(ok[a],ok[b]) for a,b in pairs])
rec=np.array([ok[:,y==i].mean(1) for i in range(14)])
out[1]=dict(n=len(y),moves=moves.tolist(),weak={str(i):ok[:,y==i].sum(1).tolist()+[int((y==i).sum())] for i in (3,6,11)},support=np.bincount(y).tolist())
panels('A   各类召回率（%）','B   同一测试样本的改判数',(11,6))
heat(l,rec,['R00','R10','R01','R11','C11'],[f'{i}  (n={n})' for i,n in enumerate(np.bincount(y))],np.char.mod('%.1f',rec*100))
for off,k,name,col in [(-.17,1,'错转对',teal),(.17,2,'对转错',red)]:
 bars=r.barh(np.arange(5)+off,moves[:,k],height=.29,color=col,label=name)
 r.bar_label(bars,padding=4)
r.set_yticks(range(5),['R00 → R10','R00 → R01','R10 → R11','R01 → R11','R11 → C11'])
r.invert_yaxis();r.set_xlim(0,moves[:,1:3].max()*1.2);r.legend(loc='upper center',bbox_to_anchor=(.5,-.06),ncol=2,frameon=False)
save(1)
# 任务二：正类可靠性；以所有 25,000 个 ID 为固定分母。
D=folder(2)/'final';out[2]={}
panels('A   正类概率与实际正例率','B   预测置信度分布（样本占比）')
l.plot([0,1],[0,1],ls='--',color='#8899ac',label='理想校准')
for index,(name,col) in enumerate([('bert',blue),('gpt2',teal)]):
    ds=[table(D/('imdb_'+name+x)/'predictions.csv','id') for x in ['', '_headtail256','_512']]
    if index==0:ids=sorted(ds[0]);y=np.array([int(ds[0][k]['true_label']) for k in ids])
    assert len(ids)==25000 and all(sorted(t)==ids and [int(t[k]['true_label']) for k in ids]==y.tolist() for t in ds)
    ok=np.array([[int(t[k]['pred_label']) for k in ids] for t in ds])==y
    p=np.array([float(ds[2][k]['positive_probability']) for k in ids])
    assert ((p>=0)&(p<=1)).all() and np.all(((p>=.5)==y)==ok[2])
    bins=np.minimum((p*10).astype(int),9)
    pts=np.array([(m.sum(),p[m].mean(),y[m].mean()) for i in range(10) if (m:=bins==i).any()])
    title=('BERT','GPT-2')[index]+' 512'
    l.plot(pts[:,1],pts[:,2],marker='o',ms=5,color=col,label=title)
    conf=np.maximum(p,1-p)
    counts=np.histogram(conf,bins=np.linspace(.5,1,11))[0]
    r.bar(np.arange(10)+.38*index-.19,counts/250,color=col,width=.37,label=title)
    mask=conf>=.99
    trunc=np.array([int(ds[0][k]['truncated']) for k in ids],bool)
    out[2][name]=dict(bins=pts.tolist(),ece=np.average(abs(pts[:,1]-pts[:,2]),weights=pts[:,0]),high=[int(mask.sum()),int((mask&~ok[2]).sum())],truncated=int(trunc.sum()),changes=[move(ok[0,trunc],t[trunc]) for t in ok[1:]])
l.set(xlabel='分箱内平均正类概率',ylabel='实际正例率',xlim=(-.03,1.03),ylim=(-.03,1.03))
r.set_xticks(range(10),[f'{50+5*i}' for i in range(10)]);r.set(xlabel='置信度分箱下界（%，宽度 5 个百分点）',ylabel='占测试集比例（%）')
for ax in (l,r):ax.legend(frameon=False,loc='upper left')
save(2)
# 任务三：利用已按冻结阈值匹配的漏检清单，复核单维分母。
D=folder(3);miss=np.zeros((3,3),int);n=miss.copy()
records=sorted(read(D/'evaluation/test/B0/predictions.json'),key=lambda x:x['image'])
errors=read(D/'errors/all_images.json')
assert len(errors)==len(records)==227
for row,err in zip(records,errors):
    gt=row['ground_truth'];assert row['image']==err['image'] and len(gt)==err['gt_instances']
    idx=0 if len(gt)==1 else 1 if len(gt)<=3 else 2
    fn=err['fn_ground_truth'].copy()
    for g in gt:
        s=(g[2]-g[0])*(g[3]-g[1]);i=0 if s<.01 else 1 if s<.1 else 2
        n[i,idx]+=1
        if g in fn:fn.remove(g);miss[i,idx]+=1
    assert not fn
x=['1 个','2–3 个','至少 4 个'];y=['小于 1%','1% 至不足 10%','至少 10%']
for dim,keys,axis in [('relative_area',['<0.01','0.01-0.10','>=0.10'],1),('instances_per_image',['1','2-3','>=4'],0)]:
    for i,key in enumerate(keys):
        t=next(v for v in read(D/'errors/stratified_recall.json')['strata'] if v['dimension']==dim and v['group']==key)
        assert (n.sum(axis)[i],miss.sum(axis)[i])==(t['gt_instances'],t['false_negatives'])
out[3]=dict(gt=n.tolist(),miss=miss.tolist())
panels('A   漏检率与样本量','B   各组对全部漏检的贡献',(11,4.1))
for ax,v in [(l,miss/np.where(n,n,np.nan)),(r,miss/miss.sum())]:
    labels=[[('无样本' if not n[i,k] else f'{v[i,k]:.1%}\n{miss[i,k]}/{n[i,k] if ax==l else miss.sum()}') for k in range(3)] for i in range(3)]
    heat(ax,v,x,y,labels,max(.01,np.nanmax(v)));ax.set_xlabel('每图真值目标数')
save(3)
# 任务五：只读张量存储字节，不反序列化模型；核对概率、预测与归档摘要。
D=folder(5)/'stage05';out[5]={}
panels('A   cGAN 基线','B   cGAN 诊断组',(11,5))
for ax,name in [(l,'cGAN_base'),(r,'cgan_diag_fix')]:
    p=next(D.glob('*/'+name+'/evaluation_samples.pt'))
    meta=read(D/'confidence_diagnostics.json')[name]
    assert hashlib.sha256(p.read_bytes()).hexdigest()==meta['source_sha256']
    with zipfile.ZipFile(p) as z:
        def tensor(i,typ):return np.frombuffer(z.read(next(s for s in z.namelist() if s.endswith('/data/'+str(i)))),dtype=typ)
        pred=tensor(1,'<i8');y=tensor(2,'<i8');prob=tensor(3,'<f4').reshape(10000,10)
    assert np.allclose(prob.sum(1),1) and np.array_equal(prob.argmax(1),pred) and np.isclose(prob.max(1).mean(),meta['mean_max_probability'])
    assert np.all(np.bincount(y)==1000)
    mat=np.array([np.bincount(pred[y==i],minlength=10) for i in range(10)])/1000
    out[5][name]=dict(matrix=mat.tolist(),conf=float(prob.max(1).mean()),acc=float((y==pred).mean()),wrong_conf=float(prob.max(1)[y!=pred].mean()))
    heat(ax,mat,range(10),range(10),[['' if not t else '<1' if t<.01 else f'{t*100:.0f}' for t in row] for row in mat])
    ax.set(xlabel='识别器预测数字',ylabel=('指定生成数字' if ax==l else ''))
fig.get_layout_engine().set(wspace=.07)
save(5)
# 任务七：同一查询逐项核对，严禁将不同 episode 的局部类别号当成全局字符。
D=folder(7)/'final';out[7]={}
panels('A   任务净增益的方向（%）','B   共享查询的改判比例（%）')
gains=[];changes=[];names=['ProtoNet','Siamese','MAML']
for name in names:
    one,three=[read(D/f'{name.lower()}_{k}shot_seed2026.json') for k in (1,3)]
    assert one['episode_manifest_sha256']==three['episode_manifest_sha256']
    hits=[]
    for d in (one,three):
        correct=np.array(d['predictions'])==np.repeat(np.arange(5),15)
        assert correct.shape==(1000,75) and np.array_equal(correct.sum(1),d['episode_correct'])
        hits.append(correct)
    diff=hits[1].sum(1)-hits[0].sum(1)
    gains.append([int(m.sum()) for m in (diff>0,diff==0,diff<0)])
    changes.append(move(*hits))
    out[7][name]=dict(gain=gains[-1],move=changes[-1],equal_changed=int(((diff==0)&(hits[0]!=hits[1]).any(1)).sum()))
rates=np.array(gains)/10
heat(l,rates,['提升','持平','下降'],names,np.char.mod('%.1f',rates),100)
for a,i,col,label in [(-.17,1,teal,'错转对'),(.17,2,red,'对转错')]:
    bars=r.barh(np.arange(3)+a,np.array(changes)[:,i]/750,height=.28,color=col,label=label)
    r.bar_label(bars,fmt='%.2f',padding=4)
r.set_yticks(range(3),names);r.invert_yaxis();r.set_xlim(0,np.max(np.array(changes)[:,1:3])/550)
r.legend(loc='upper center',bbox_to_anchor=(.5,-.08),ncol=2,frameon=False)
save(7)
Path('docs/phase03_checks.json').write_text(json.dumps(out,indent=2),encoding='utf8')
