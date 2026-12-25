"""Offline material builder for the combined Task 2 report.

Collects verified figures, tables, prompt templates, API responses, local fine-tuning
summaries, and AST-verified commented code snippets without touching frozen sources.
"""
from pathlib import Path
import ast
import csv
import hashlib
import json
import shutil
import sqlite3
import textwrap
from PIL import Image

D = Path(__file__).resolve().parent
R = D.parents[2]
S = R / 'src/task02_sentiment/llm_imdb'
A = R / 'results/task02_sentiment/llm_imdb'
P = R / 'runs/task02_sentiment/llm_imdb'
T = A / 'recovery/analysis'
LOCAL_RES = R / 'results/task02_sentiment'
LOCAL_FIG = LOCAL_RES / 'figures/final'
G = D / 'material'
G.mkdir(exist_ok=True, parents=True)


def get(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(name, s):
    (G / name).write_text(s.strip() + '\n', encoding='utf8')


def csvrows(name):
    with (T / (name + '.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def rows(name, values):
    write(name + '.tex', '\n'.join(' & '.join(map(str, v)) + r' \\' for v in values))


def pct(x):
    return f'{100 * float(x):.2f}'


def hstack_images(left_path, right_path, out_path, gap=24):
    """Horizontally combine two PNG figures onto a clean white canvas."""
    a = Image.open(left_path).convert('RGB')
    b = Image.open(right_path).convert('RGB')
    h = max(a.height, b.height)
    if a.height != h:
        a = a.resize((round(a.width * h / a.height), h), Image.Resampling.LANCZOS)
    if b.height != h:
        b = b.resize((round(b.width * h / b.height), h), Image.Resampling.LANCZOS)
    canvas = Image.new('RGB', (a.width + b.width + gap, h), 'white')
    canvas.paste(a, (0, 0))
    canvas.paste(b, (a.width + gap, 0))
    canvas.save(out_path, optimize=True)


# 1. Copy all API & local FastAPI figures + local length figure
for p in [*(T / 'figures').glob('*.png'), *(A / 'stage06').glob('*.png')]:
    shutil.copyfile(p, G / p.name)
shutil.copyfile(LOCAL_FIG / 'imdb_length_accuracy.png', G / 'local_imdb_length.png')

# Build clean side-by-side interpretability panels (Feature PCA, Word Occlusion, Attention)
hstack_images(LOCAL_FIG / 'imdb_bert_512_pca.png', LOCAL_FIG / 'imdb_gpt2_512_pca.png', G / 'local_pca_pair.png')
hstack_images(LOCAL_FIG / 'imdb_bert_512_occlusion_1.png', LOCAL_FIG / 'imdb_gpt2_512_occlusion_1.png', G / 'local_occlusion_pair.png')
hstack_images(LOCAL_FIG / 'imdb_bert_512_attention_1.png', LOCAL_FIG / 'imdb_gpt2_512_attention_1.png', G / 'local_attention_pair.png')

# 2. Extract API & cross-paradigm tables from verified recovery/stage05 caches
summary = csvrows('summary')
with (A / 'stage05/summary.csv').open(encoding='utf-8-sig') as f:
    initial = list(csv.DictReader(f))
names = ['TF-IDF + LR', 'BERT 512', 'GPT-2 512', '零样本', '四示例', '结构化 JSON', '基础 JSON']
metrics = get(T / 'class_metrics.json')

rows('score', [
    (v['model'], names[i], initial[i]['valid'], pct(initial[i]['accuracy']),
     pct(v['accuracy']), f"{float(initial[i]['valid_macro_f1']):.4f}", f"{float(v['valid_macro_f1']):.4f}")
    for i, v in enumerate(summary)
])
rows('retry', [
    (r['index'], r['prompt'], '超时' if r['prompt'] == 'Q1' else '格式无效',
     r['truth'], r['label'], int(r['ms']), r['usage']['prompt_tokens'], r['usage']['completion_tokens'])
    for r in get(T / 'changes.json')
])
rows('length', [
    (v['group'].replace('-', '--'), v['n'], *[pct(v[m]) for m in metrics])
    for v in csvrows('length')[:5]
])
rows('class', [
    (m, *[f"{o['valid_report'][y][k]:.4f}" for y in ('0', '1') for k in ('precision', 'recall', 'f1-score')])
    for m, o in metrics.items()
])
rows('eff', [
    (v['prompt'], v['http200'], v['invalid'],
     *[f"{float(v[k]):.1f}" for k in ('mean_ms', 'p50_ms', 'p95_ms')],
     f"{int(v['input']):,}", f"{int(v['output']):,}")
    for v in csvrows('performance')
])
bench = get(A / 'stage06/benchmark.json')
rows('local', [
    (v['model'].upper().replace('GPT2', 'GPT-2'), v['batch'], f"{100 * v['padding_fraction']:.1f}",
     *[f'{x:.2f}' for x in (v['direct']['reviews_s'], v['http']['reviews_s'], v['http']['p50_ms'], v['http']['p95_ms'])])
    for v in bench['bench']
])


def pval(x):
    return '$<0.0001$' if float(x) < 1e-4 else f'{float(x):.4f}'


rows('pairs', [
    (v['B'], v['A'], v['B_only'], v['A_only'], pct(v['B_minus_A']),
     f"$[{pct(v['low'])}, {pct(v['high'])}]$", pval(v['p']), pval(v['holm']))
    for v in csvrows('pairs')
])

# 3. Extract local fine-tuning tables from verified report_provenance.json
prov = get(R / 'report/task02_sentiment/report_provenance.json')
tables = prov['tables']
# tables[5]: 4 core models (internal val), tables[6]: 8 ablations (internal val)
# tables[7]: 10 frozen models final eval, tables[8]: 4 representatives per-class final
# tables[10]: engineering summary (8 neural models)
rows('local_final', [
    (r[0], f"{int(r[1]):,}", r[2], r[3], r[4]) for r in tables[7]['rows']
])
rows('local_ablation', [
    (r[0], r[1], r[2], r[3], r[4], r[5]) for r in tables[6]['rows']
])
rows('local_perclass', [
    (r[0], r[1], r[2], r[3], r[4], f"{int(r[5]):,}") for r in tables[8]['rows']
])
rows('local_bench', [
    (r[0], r[1], r[2], r[3], r[4]) for r in tables[10]['rows']
])

# 4. Extract code snippets with Chinese comments and verify AST equivalence to frozen sources
def verify_ast_equiv(orig_code, annotated_code, label):
    a1 = ast.dump(ast.parse(orig_code))
    a2 = ast.dump(ast.parse(annotated_code))
    assert a1 == a2, f'AST mismatch for {label}'


def raw_snippet(start, end, filename):
    t = (S / filename).read_text(encoding='utf-8-sig')
    return textwrap.dedent(t[t.index(start):t.index(end, t.index(start)) if end else None]).strip()


body_orig = raw_snippet('        turns = self.prepare', '        for n in range', 'client.py')
body_anno = """# 构造对话消息并检查在线调用权限与计费上界
turns = self.prepare(row,q,examples)
cfg = self.cfg
if self.transport is post and not cfg['live']:
    raise PermissionError('Offline')
cap = point_cap(cfg)
# 组装 API 请求体并计算规范 JSON 摘要，用于幂等去重与事后核验
body = dict(**cfg['parameters'], model=cfg['model'], messages=turns)
meta = dict(id=row['id'], model=cfg['model'], prompt=q, config_sha=sha(canonical(cfg)),
            request_sha=sha(canonical(body)))
key = sha(canonical(meta))"""
verify_ast_equiv(body_orig, body_anno, 'body')
write('body.txt', body_anno)

post_orig = raw_snippet('def send_on_wifi', None, 'campus.py')
post_anno = """def send_on_wifi(body, timeout):
    # 通过指定校内网卡建立 HTTPS 连接，保留 TLS 域名证书校验
    conn = CampusHTTPS('agi.tongji.edu.cn', timeout=timeout)
    try:
        # 凭据仅从进程环境变量读取，不落盘写入代码或配置
        conn.request('POST', '/v1/chat/completions', json.dumps(body).encode(),
                     {'Content-Type': 'application/json',
                      'Authorization': 'Bearer ' + os.environ['TONGJI_API_KEY']})
        response = conn.getresponse()
        return response.status, response.read()
    finally:
        conn.close()"""
verify_ast_equiv(post_orig, post_anno, 'post')
write('post.txt', post_anno)

prompt_orig = raw_snippet('def revised', 'def settings', 'recheck.py')
prompt_anno = """def revised(q, text, shots):
    # 生成基础消息轮次；对 JSON 方案追加裸对象约束以消除 Markdown 围栏
    turns = messages(q,text,shots)
    if q in ('Q3','Q4'):
        turns[0]['content'] += (
            '\\nYour entire response must be exactly one of these two raw strings: '
            '{"label":0} or {"label":1}. Start with { and end with }. '
            'Never use backticks, Markdown code fences, or a language tag.')
    return turns"""
verify_ast_equiv(prompt_orig, prompt_anno, 'prompt')
write('prompt.txt', prompt_anno)

parser_orig = raw_snippet('import json', None, 'parser.py')
parser_anno = """import json


def parse(q, content):
    # 严格解析模型返回文本，拒绝任何解释性废话或非法类型
    if not isinstance(content, str):
        raise ValueError('Not text')
    if q in ('Q1','Q2'):
        # 单数字方案仅接受去空白后的 '0' 或 '1'
        if content.strip() in ('0','1'):
            return int(content.strip())
    elif q in ('Q3','Q4'):
        # JSON 方案通过 object_pairs_hook 拒绝重复键或多余字段
        def unique(pairs):
            if len(pairs) != 1:
                raise ValueError('Expected exactly one field')
            return dict(pairs)
        obj = json.loads(content, object_pairs_hook=unique)
        # 显式使用 type(...) is int，防止 Python 中 bool 被视作 0/1
        if isinstance(obj, dict) and type(obj.get('label')) is int and obj['label'] in (0,1):
            return obj['label']
    raise ValueError('Invalid label format')"""
verify_ast_equiv(parser_orig, parser_anno, 'parser')
write('parser.txt', parser_anno)

score_orig = raw_snippet('from sklearn', None, 'evaluate.py')
score_anno = """from sklearn.metrics import classification_report, confusion_matrix


def score(truth, predictions):
    # 校验样本 ID 集合，防止键缺失或跨集污染
    if not truth or not set(predictions).issubset(truth):
        raise ValueError('Unexpected IDs')
    # 仅保留合规标签 0/1；端到端准确率始终以全量计划样本数为分母
    valid = [(y,predictions[k]) for k,y in truth.items() if predictions.get(k) in (0,1)]
    result = dict(planned=len(truth), valid=len(valid), coverage=len(valid)/len(truth),
                  end_to_end_accuracy=sum(y==p for y,p in valid)/len(truth))
    if valid:
        # 有效集上计算逐类指标与混淆矩阵
        y,p = zip(*valid)
        result['valid_report'] = classification_report(y,p,labels=[0,1],output_dict=True,zero_division=0)
        result['valid_confusion'] = confusion_matrix(y,p,labels=[0,1]).tolist()
    return result"""
verify_ast_equiv(score_orig, score_anno, 'score')
write('score.txt', score_anno)

# Extract commented local FastAPI inference engine excerpt directly from updated service.py
svc_text = (S / 'local_api/service.py').read_text(encoding='utf-8-sig')
svc_excerpt = svc_text[svc_text.index('class Engine:'):svc_text.index('def create(')].strip()
ast.parse(svc_excerpt)
write('service.txt', svc_excerpt)

# 5. Extract verified prompt messages and real API responses
protocol = get(A / 'manifests/stage04.json')['protocol']
for q in ['Q1', 'Q2', 'Q3', 'Q4']:
    turns = get(P / f'formal/{q}.json')
    assert hashlib.sha256(
        json.dumps(turns, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()
    ).hexdigest() == protocol['prompt_sha256'][q]
    if q == 'Q2':
        assert turns[0] == get(P / 'formal/Q1.json')[0]
        write('shots.txt', '\n\n'.join(t['role'] + '   ' + t['content'] for t in turns[1:-1]))
    else:
        write(q + '.txt', turns[0]['content'])
write('user.txt', turns[-1]['content'])

db = sqlite3.connect((P / 'formal/v2.sqlite').as_uri() + '?mode=ro', uri=True)
results = []
for q in ['Q1', 'Q2', 'Q3', 'Q4']:
    first = get(A / f'formal/{q}.json')[0]
    raw = db.execute(
        "select body from attempts join responses using(key,n) where json_extract(meta,'$.request_sha')=?",
        (first['request_sha'],)
    ).fetchone()[0]
    data = json.loads(raw)
    choice = data['choices'][0]
    results.append([q, choice['finish_reason'], data['usage']['prompt_tokens'], data['usage']['completion_tokens']])
    if q == 'Q3':
        write('return.txt', json.dumps(
            dict(model=data['model'],
                 choices=[dict(message={'content': choice['message']['content']}, finish_reason=choice['finish_reason'])],
                 usage={k: data['usage'][k] for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')}),
            indent=2
        ))
db.close()
rows('responses', results)

refs = [s for s in (R / 'report/task02_sentiment/main.tex').read_text(encoding='utf8').splitlines()
        if s.startswith((r'\item Jacob', r'\item Alec', r'\item Andrew'))]
assert len(refs) == 3
write('refs.tex', '\n'.join(refs))

write('checksums.json', json.dumps(
    {p.name: sha(p) for p in sorted(G.iterdir()) if p.name != 'checksums.json'},
    indent=2
))
print('COMBINED MATERIALS READY:', len(list(G.iterdir())), 'files')
