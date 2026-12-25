"""Read-only reconciliation of four replayed responses, before comparing to truth."""
import sqlite3,json
import pandas as pd
from ..data import OUT,PRIVATE,sha
from ..parser import parse
from .recovery import load


def reconcile(pred,api,ids,truth):
    policy,_,_,jobs=load()
    path=PRIVATE/'recovery/retry.sqlite'
    db=sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)
    records=list(db.execute('SELECT meta,state,status,label,elapsed,body FROM attempts JOIN responses USING(key,n)'))
    db.close()
    assert len(records)==4 and (pred<0).sum().sum()==4
    responses=[]
    changes=[]
    for i,q,old in jobs:
        k=old['id']
        assert ids[i-1]==k and pred.loc[k,q]==-1
        (meta,state,status,label,elapsed,body),=[v for v in records if json.loads(v[0])['request_sha']==old['request_sha']]
        obj=json.loads(body)
        choice=obj['choices'][0]
        assert obj['model']==policy['config']['model'] and status==200 and state=='valid'
        assert choice['finish_reason']=='stop' and parse(q,choice['message']['content'])==label
        pred.loc[k,q]=label
        responses.append(dict(id=k,prompt=q,status=status,state=state,label=label,elapsed=elapsed,usage=obj['usage']))
        changes.append(dict(index=i,prompt=q,old=old['state'],response_sha256=sha(body),
                       label=label,truth=truth[k],ms=round(elapsed*1000,2),usage=obj['usage']))
    assert pred.ge(0).all().all()
    return pd.DataFrame(responses).set_index('id'),changes


def plot(dst,summary):
    import matplotlib.pyplot as plt
    a=pd.read_csv(OUT/'stage05/summary.csv').tail(4)
    b=summary.tail(4)
    f,ax=plt.subplots(figsize=(8,3.2),layout='constrained')
    y=range(4)
    ax.barh(y,a.correct,color='#215078',label='Correct on first attempt')
    ax.barh(y,b.correct-a.correct,left=a.correct,color='#e29742',label='Additional correct after retry')
    for i,(x,z) in enumerate(zip(a.correct,b.correct)):
        ax.text(z+.6,i,f'{x}  →  {z}',va='center')
    ax.set(yticks=list(y),yticklabels=a.model.tolist(),xlim=(915,970),xlabel='Correct predictions per 1,000 reviews (axis starts at 915)')
    ax.invert_yaxis()
    ax.legend(loc='lower left',bbox_to_anchor=(0,1),ncol=2,frameon=False)
    ax.spines[['top','right']].set_visible(False)
    f.savefig(dst/'figures/09_recovery.png',dpi=300)
    plt.close(f)
