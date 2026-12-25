import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def render(dst,s,metrics,pairs,g,agreement,api,perf):
    folder=dst/'figures'
    folder.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.titleweight':'bold','axes.labelcolor':'#243952'})
    names=s.model.tolist()
    colors=['#8590a2','#31639a','#6870af','#d58738','#008992','#066954','#9c548c']
    def new(w=8,h=4.4):
        return plt.subplots(figsize=(w,h),layout='constrained')
    def finish(f,k):
        f.savefig(folder/(k+'.png'),dpi=300,facecolor='white',bbox_inches='tight')
        plt.close(f)
    def heat(a,m,n,fmt,lower,upper):
        a.imshow(m,vmin=lower,vmax=upper,cmap='Blues')
        a.set_xticks(range(len(n)),n)
        a.set_yticks(range(len(n)),n)
        for (i,j),v in np.ndenumerate(m):
            a.text(j,i,format(v,fmt),ha='center',va='center',
                   color='white' if v>lower+(upper-lower)*.62 else '#132f4a')
    f,(a,b)=plt.subplots(1,2,figsize=(10,4.6),layout='constrained')
    for i,m in enumerate(names):
        r=s.iloc[i]
        a.errorbar(100*r.accuracy,i,xerr=[[100*(r.accuracy-r.lo)],[100*(r.hi-r.accuracy)]],
                   fmt='o',color=colors[i],capsize=4,lw=2)
        a.text(98,i,f'{100*r.accuracy:.1f}',va='center')
        b.scatter(r.valid_macro_f1,i,color=colors[i],s=55)
        b.text(.964,i,f'{r.valid_macro_f1:.4f}',va='center')
    for ax,title,lim in [(a,'End-to-end accuracy (%)  |  95% CI',(87.5,100)),
                         (b,'Macro-F1  |  valid outputs',(.89,.99))]:
        ax.set_yticks(range(7),names)
        ax.set_ylim(6.6,-.6)
        ax.set_xlim(lim)
        ax.set_title(title)
        ax.grid(axis='x',alpha=.18)
    finish(f,'01_scores')
    f,axes=plt.subplots(2,4,figsize=(10,5.5),layout='constrained')
    for ax,m in zip(axes.flat,names):
        heat(ax,np.array(metrics[m]['valid_confusion']),['Neg','Pos'],'d',0,500)
        ax.set_title(m+'   n='+str(metrics[m]['valid']))
    axes.flat[-1].axis('off')
    axes.flat[-1].text(.04,.5,'Rows: actual\nColumns: predicted\nValid outputs only',va='center')
    finish(f,'02_confusion')
    f,a=new(7,6)
    heat(a,agreement.pivot(index='A',columns='B',values='rate').values*100,names,'.1f',84,100)
    a.set_title('Prediction agreement (%)  |  jointly valid pairs')
    finish(f,'03_agreement')
    f,a=new(9,4.5)
    for j in [0,1,2,3,5]:
        a.plot(range(5),g[names[j]][:5]*100,'o-',label=names[j],color=colors[j],lw=2)
    a.set_xticks(range(5),[f'{v}\n(n={n})' for v,n in zip(g.group[:5],g.n[:5])])
    a.set(xlabel='Review length in whitespace-separated words',ylabel='End-to-end accuracy (%)')
    a.grid(axis='y',alpha=.2)
    a.legend(loc='center left',bbox_to_anchor=(1,0.5),frameon=False)
    finish(f,'04_length')
    f,a=new(8,5)
    a.axvline(0,ls='--',color='#8493a4')
    rows=pairs[(pairs.A=='Q1')|(pairs.B=='Q3')|(pairs.A=='Q3')]
    for i,r in enumerate(rows.itertuples()):
        a.plot([100*r.low,100*r.high],[i,i],color='#306190',lw=2)
        a.scatter(r.B_minus_A*100,i,color='#056654',zorder=3)
    a.set_yticks(range(len(rows)),[r.B+' − '+r.A for r in rows.itertuples()])
    a.invert_yaxis()
    a.set_xlabel('Accuracy difference (percentage points)  |  paired 95% CI')
    finish(f,'05_differences')
    f,a=new()
    for j,(q,t) in enumerate(api.groupby('prompt')):
        v=np.sort(t.loc[t.status.eq(200),'elapsed'].values*1000)
        a.step(v,np.arange(1,len(v)+1)/len(v),label=q,color=colors[j+3],lw=1.8)
    a.set(xscale='log',xlabel='HTTP 200 latency (ms, log scale)',ylabel='Cumulative proportion')
    a.legend(frameon=False)
    a.grid(alpha=.2)
    finish(f,'06_latency')
    f,a=new()
    for i,r in enumerate(perf.itertuples()):
        x=r.input/r.http200
        y=100*s.accuracy.iloc[i+3]
        a.scatter(x,y,s=100,color=colors[i+3])
        a.annotate(r.prompt,(x,y),xytext=(8,4),textcoords='offset points')
    a.margins(x=.13,y=.2)
    a.set(xlabel='Mean input tokens per reported request',ylabel='End-to-end accuracy (%)')
    a.grid(alpha=.2)
    finish(f,'07_tokens')
    f,a=new()
    z=s.iloc[3:]
    a.barh(z.model,z.accuracy*100-90,left=90,color=colors[3:],height=.52)
    for r in z.itertuples():
        a.text(r.accuracy*100+.1,r.model,f'{100*r.accuracy:.1f}%',va='center')
    a.set(xlim=(90,97.5),xlabel='End-to-end accuracy (%)  |  axis starts at 90%')
    a.invert_yaxis()
    finish(f,'08_prompts')
