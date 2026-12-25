"""Extract tables, prompt messages and response fields offline. Never load credentials."""
from pathlib import Path
import ast, csv, hashlib, json, sqlite3, shutil
D=Path(__file__).resolve().parent
R=D.parents[2]
S=R/'src/task02_sentiment/llm_imdb'
A=R/'results/task02_sentiment/llm_imdb'
P=R/'runs/task02_sentiment/llm_imdb'
T=A/'recovery/analysis'
G=D/'material'
G.mkdir(exist_ok=True)
def get(p): return json.loads(p.read_bytes())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,s): (G/name).write_text(s.strip()+'\n',encoding='utf8')
def csvrows(name):
    with (T/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def rows(name,values):
    write(name+'.tex','\n'.join(' & '.join(map(str,v))+r' \\' for v in values))
def pct(x):return f'{100*float(x):.2f}'
for p in [*(T/'figures').glob('*.png'),*(A/'stage06').glob('*.png')]:
    shutil.copyfile(p,G/p.name)
summary=csvrows('summary')
with (A/'stage05/summary.csv').open(encoding='utf-8-sig') as f:
    initial=list(csv.DictReader(f))
names=['TF-IDF + LR','BERT 512','GPT-2 512','零样本','四示例','结构化 JSON','基础 JSON']
metrics=get(T/'class_metrics.json')
rows('score',[(v['model'],names[i],initial[i]['valid'],pct(initial[i]['accuracy']),pct(v['accuracy']),f"{float(initial[i]['valid_macro_f1']):.4f}",f"{float(v['valid_macro_f1']):.4f}") for i,v in enumerate(summary)])
rows('retry',[(r['index'],r['prompt'],'超时' if r['prompt']=='Q1' else '格式无效',r['truth'],r['label'],int(r['ms']),r['usage']['prompt_tokens'],r['usage']['completion_tokens']) for r in get(T/'changes.json')])
rows('length',[(v['group'].replace('-','--'),v['n'],*[pct(v[m]) for m in metrics]) for v in csvrows('length')[:5]])
rows('class',[(m,*[f"{o['valid_report'][y][k]:.4f}" for y in ('0','1') for k in ('precision','recall','f1-score')]) for m,o in metrics.items()])
rows('eff',[(v['prompt'],v['http200'],v['invalid'],*[f"{float(v[k]):.1f}" for k in ('mean_ms','p50_ms','p95_ms')],f"{int(v['input']):,}",f"{int(v['output']):,}") for v in csvrows('performance')])
bench=get(A/'stage06/benchmark.json')
rows('local',[(v['model'].upper().replace('GPT2','GPT-2'),v['batch'],f"{100*v['padding_fraction']:.1f}",*[f'{x:.2f}' for x in (v['direct']['reviews_s'],v['http']['reviews_s'],v['http']['p50_ms'],v['http']['p95_ms'])]) for v in bench['bench']])
def pval(x):return '$<0.0001$' if float(x)<.0001 else f'{float(x):.4f}'
rows('pairs',[(v['B'],v['A'],v['B_only'],v['A_only'],pct(v['B_minus_A']),f"$[{pct(v['low'])}, {pct(v['high'])}]$",pval(v['p']),pval(v['holm'])) for v in csvrows('pairs')])
def snippet(name,start,end,filename):
    t=(S/filename).read_text(encoding='utf-8-sig')
    import textwrap
    write(name+'.txt',textwrap.dedent(t[t.index(start):t.index(end,t.index(start)) if end else None]))
snippet('post','def send_on_wifi',None,'campus.py')
snippet('body','        turns = self.prepare','        for n in range','client.py')
ast.parse((G/'body.txt').read_text(encoding='utf8'))
snippet('parser','import json',None,'parser.py')
snippet('score','from sklearn',None,'evaluate.py')
snippet('prompt','def revised','def settings','recheck.py')
for name in ['post','parser','score','prompt']:ast.parse((G/(name+'.txt')).read_text(encoding='utf8'))
protocol=get(A/'manifests/stage04.json')['protocol']
for q in ['Q1','Q2','Q3','Q4']:
    turns=get(P/f'formal/{q}.json')
    assert hashlib.sha256(json.dumps(turns,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()==protocol['prompt_sha256'][q]
    if q=='Q2':
        assert turns[0]==get(P/'formal/Q1.json')[0]
        write('shots.txt','\n\n'.join(t['role']+'   '+t['content'] for t in turns[1:-1]))
    else:write(q+'.txt',turns[0]['content'])
write('user.txt',turns[-1]['content'])
db=sqlite3.connect((P/'formal/v2.sqlite').as_uri()+'?mode=ro',uri=True)
results=[]
for q in ['Q1','Q2','Q3','Q4']:
    first=get(A/f'formal/{q}.json')[0]
    raw=db.execute("select body from attempts join responses using(key,n) where json_extract(meta,'$.request_sha')=?",(first['request_sha'],)).fetchone()[0]
    data=json.loads(raw)
    choice=data['choices'][0]
    results.append([q,choice['finish_reason'],data['usage']['prompt_tokens'],data['usage']['completion_tokens']])
    if q=='Q3':
        write('return.txt',json.dumps(dict(model=data['model'],choices=[dict(message={'content':choice['message']['content']},finish_reason=choice['finish_reason'])],usage={k:data['usage'][k] for k in ('prompt_tokens','completion_tokens','total_tokens')}),indent=2))
rows('responses',results)
print(results)
refs=[s for s in (D.parent/'main.tex').read_text(encoding='utf8').splitlines() if s.startswith((r'\item Jacob',r'\item Alec',r'\item Andrew'))]
assert len(refs)==3
write('refs.tex','\n'.join(refs))
write('checksums.json',json.dumps({p.name:sha(p) for p in sorted(G.iterdir()) if p.name!='checksums.json'},indent=2))
