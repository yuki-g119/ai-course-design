"""仅使用标准库，离线复核已保存结果。禁止载入训练程序或访问服务。"""
import json, hashlib, sqlite3, csv, math, statistics, zipfile
from pathlib import Path
from datetime import datetime,timedelta
from collections import Counter
assert __debug__, "请勿使用 -O"
R=Path('results')
a=R/'task02_sentiment/llm_imdb'
b=R/'task04_segmentation/final'
c=R/'task06_forecasting'
u=Path('runs/task02_sentiment/llm_imdb')
def j(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(obj):return hashlib.sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
audit={}
# 仅在内存中重建请求，报告不输出影评、真实路径 ID 或凭证。
seal=a/'manifests/stage04.json'
policy=j(seal)['protocol']
cfg=policy['config']
sample=u/'private_manifests/evaluation.json'
assert sha(sample)==policy['sample_sha256']
wanted={v['id']:v for v in j(sample)}
assert len(wanted)==1000 and Counter(v['label'] for v in wanted.values())=={0:500,1:500}
texts={}
with open('数据/processed/task02_sentiment/imdb.jsonl',encoding='utf8') as f:
    for line in f:
        r=json.loads(line)
        k=r['id']
        if k in wanted:
            assert r['role']=='final' and k not in texts and all(r[x]==v for x,v in wanted[k].items())
            texts[k]=r['text']
assert texts.keys()==wanted.keys()
db=sqlite3.connect((u/'formal/v2.sqlite').resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
ledger={}
for raw,state,label in db.execute('select meta,state,label from attempts'):
    m=json.loads(raw);key=(m['prompt'],m['id'])
    assert key not in ledger
    ledger[key]=(m['request_sha'],state,label)
db.close()
assert len(ledger)==4000
complete=j(a/'formal/complete.json')
assert sha(seal)==complete['seal']
invalid=[];audit['api']={}
for q in ('Q1','Q2','Q3','Q4'):
    turns=j(u/f'formal/{q}.json')
    assert digest(turns)==policy['prompt_sha256'][q] and len(turns)==(10 if q=='Q2' else 2)
    file=a/f'formal/{q}.json'
    assert sha(file)==complete['files'][q]
    data=j(file)
    assert len(data)==1000 and {r['id'] for r in data}==set(wanted)
    correct=valid=0
    for r in data:
        k=r['id']
        assert r['prompt']==q and r['config_sha']==digest(cfg)
        turns[-1]=dict(role='user',content=json.dumps({'review':texts[k]},ensure_ascii=False))
        h=digest(dict(**cfg['parameters'],model=cfg['model'],messages=turns))
        assert h==r['request_sha'] and ledger[q,k]==(h,r['state'],r['label'])
        if r['state']=='valid':
            assert r['label'] in (0,1)
            valid+=1;correct+=r['label']==wanted[k]['label']
        else:invalid.append((q,k))
    audit['api'][q]=[valid,correct]
changes=j(a/'recovery/analysis/changes.json')
assert len(changes)==len(invalid)==4
assert Counter((v['prompt'],list(wanted)[v['index']-1]) for v in changes)==Counter(invalid)
assert all(v['label']==v['truth']==wanted[list(wanted)[v['index']-1]]['label'] for v in changes)
audit['recovered_indices']=[v['index'] for v in changes]
print(audit)
# 按图像和连通组件双重核对；不加载模型权重执行推理。
frozen=j(b/'evaluation_frozen.json')
rules=b.parent/'stage04/sam_rules_frozen.json'
split=b.parent/'splits/split.json'
assert sha(rules)==frozen['sam_rules_sha256'] and sha(split)==frozen['split_sha256']
assert sha(Path('weights/sam/sam_vit_b_01ec64.pth'))==j(rules)['checkpoint_sha256']
ids={k for k,v in j(split)['assignments'].items() if v['split']=='test'}
assert len(ids)==143 and ids=={p.name for p in (b/'sam').iterdir() if p.is_dir()}
pairs=[];automatic=0
for k in sorted(ids):
    d=b/'sam'/k
    res=j(d/'result.json');prompts=j(d/'prompts.json')
    assert res['id']==k and res['components']==len(prompts)
    with zipfile.ZipFile(d/'automatic.npz') as z:assert 'masks.npy' in z.namelist() and z.testzip() is None
    automatic+=res['automatic']['count']
    for mode in ['box','point']:
        assert (d/f'{mode}.png').stat().st_size>0
        assert len(res[mode]['regions'])==len(prompts)
    for p,x,y in zip(prompts,res['box']['regions'],res['point']['regions'],strict=True):
        for t in (x,y):
            assert (p['id'],p['class_id'],p['area'])==(t['component_id'],t['class_id'],t['area'])
        pairs.append((p['area'],x['iou'],y['iou']))
for i,mode in enumerate(['box','point'],1):
    s=j(b/f'SAM_{mode}.json')
    assert len(pairs)==s['region_count'] and math.isclose(statistics.mean(v[i] for v in pairs),s['region_macro_iou'])
audit['sam']={'images':len(ids),'automatic_masks':automatic}
for name,lo,hi in [('small',0,100),('medium',100,1000),('large',1000,math.inf)]:
    group=[v for v in pairs if lo<=v[0]<hi]
    audit['sam'][name]=[len(group),*[statistics.mean(v[i] for v in group) for i in [1,2]]]
print(audit['sam'])
# 月度滚动预测可使用起点之前已观测值，固定起点不能更新真实历史。
m=c/'monthly/frozen_manifest.json'
assert sha(m)==(m.parent/'manifest.sha256').read_text().strip()
entries=j(m)['entries']
assert len(entries)==36
audit['monthly']={}
for e in entries:
    assert sha(Path(e['checkpoint']))==e['checkpoint_sha256']
    name=e['dataset'];s=j(c/f'splits/{name}.json')
    assert not e['test_used_for_selection'] and e['development_n']==s['development_n']==int(.8*s['n'])
    assert s['internal_train_last']<s['validation_first']<=s['development_last']<s['test_first']
    audit['monthly'][name]=[s['internal_train_n'],s['internal_validation_n'],s['test_n']]
    folder=m.parent/'evaluation'/name/(e['class']+'_'+e['variant'])
    def month(ds):return int(ds[:4])*12+int(ds[5:7])
    base=month(s['test_first']);n=s['test_n']
    for mode in ['rolling','fixed']:
        table=rows(folder/(mode+'.csv'))
        actual=Counter((month(r['origin'])-base,month(r['ds'])-base) for r in table)
        expected=Counter((i,i+t) for i in range(n-11) for t in range(12)) if mode=='rolling' else Counter((0,i) for i in range(n))
        assert actual==expected,(name,mode,list(actual)[-1])
print(audit['monthly'])
d=c/'electricity';mp=d/'future_manifest.json';m=j(mp);blind=j(d/'blind_results.json')
assert sha(mp)==(d/'future_manifest.sha256').read_text().strip()==blind['manifest_sha256']
assert sha(d/'selection.json')==m['selection_sha256'] and not m['answer_read'] and not blind['selection_changed_after_blind']
assert m['representative']==blind['representative']==j(d/'selection.json')['representative']
truth=d/'blind_truth_snapshot.csv'
assert sha(truth)==blind['truth_snapshot_sha256']
times=[str(datetime(2010,5,1)+timedelta(hours=h)) for h in range(4416)]
assert [r['ds'] for r in rows(truth)]==times
audit['hourly']={}
for e in m['entries']:
    if e.get('checkpoint'):assert sha(Path(e['checkpoint']))==e['checkpoint_sha256']
    p=Path(e['prediction']);pred=rows(p)
    assert sha(p)==e['prediction_sha256'] and [r['ds'] for r in pred]==times
    err=[float(r['prediction'])-float(t['truth']) for r,t in zip(pred,rows(truth),strict=True)]
    ref=next(v for v in blind['results'] if v['class']==e['class'])
    assert math.isclose(statistics.mean(map(abs,err)),ref['mae']) and math.isclose(math.sqrt(statistics.mean(x*x for x in err)),ref['rmse'])
    audit['hourly'][e['class']]=[statistics.mean(map(abs,err[i:i+1104])) for i in range(0,4416,1104)]
assert len(audit['hourly'])==5
print(audit['hourly'])
Path('docs/phase02_checks.json').write_text(json.dumps(audit,indent=2),encoding='utf8')
