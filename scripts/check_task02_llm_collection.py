"""只读审计脚本：逐条核对冻结协议、请求体 SHA-256、原始 HTTP 响应与解析标签，不关联真值。"""
import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.task02_sentiment.llm_imdb.data import sha, canonical
from src.task02_sentiment.llm_imdb.formal import inputs, SEAL, DB, BASE, Q, revised
from src.task02_sentiment.llm_imdb.parser import parse


def require(ok):
    """断言辅助函数：任意完整性校验失败时立即抛出异常。"""
    if not ok:
        raise ValueError('Collection integrity mismatch')


# 1. 核对当前源码、样本、示例及协议配置与冻结快照 stage04.json 完全一致
policy,texts,shots,jobs = inputs()
require(policy==json.loads(SEAL.read_bytes())['protocol'])
cfg = policy['config']

# 2. 以只读模式打开 SQLite 账本并执行完整性检查
db = sqlite3.connect(DB.as_uri()+'?mode=ro', uri=True)
db.execute('BEGIN')
require(db.execute('PRAGMA quick_check').fetchone()==('ok',))

rows = {}
counts = Counter()
tokens = Counter()

# 3. 逐条重建请求体哈希，并用严格解析器复验 HTTP 200 响应的标签与状态
for meta,state,label,status,raw in db.execute(
        'SELECT meta,state,label,status,body FROM attempts LEFT JOIN responses USING(key,n)'):
    m = json.loads(meta)
    k,q = m['id'],m['prompt']
    require((k,q) not in rows and q in Q and k in texts)
    body = dict(**cfg['parameters'],model=cfg['model'],messages=revised(q,texts[k],shots))
    require(sha(canonical(body))==m['request_sha'] and m['config_sha']==sha(canonical(cfg)))
    rows[k,q] = (state,label)
    counts[q,state,status] += 1
    if status==200:
        data=json.loads(raw)
        require(data['model']==cfg['model'])
        for name in ('prompt_tokens','completion_tokens','total_tokens'):
            tokens[name]+=data['usage'][name]
        choice=data['choices'][0]
        try:
            pred=parse(q,choice['message']['content']) if choice.get('finish_reason','stop')=='stop' else None
        except ValueError:
            pred=None
        require(pred==label and (pred is not None)==(state=='valid'))
db.close()
print(len(rows),dict(counts),dict(tokens))

# 4. 核对导出的 Q1~Q4 预测 JSON 文件哈希与数据库记录逐条一致
if (BASE/'complete.json').exists():
    summary=json.loads((BASE/'complete.json').read_bytes())
    require(set(rows)==set(jobs) and summary['seal']==sha(SEAL.read_bytes()))
    for q in Q:
        raw=(BASE/f'{q}.json').read_bytes()
        require(sha(raw)==summary['files'][q])
        values=json.loads(raw)
        require(len(values)==1000 and {r['id'] for r in values}==set(texts))
        for r in values:
            require(r['prompt']==q and rows[r['id'],q]==(r['state'],r['label']))
    print('COMPLETE VERIFIED')
