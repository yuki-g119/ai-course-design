"""独立单次补跑脚本：仅对首轮缺失有效标签的 4 条记录按原请求体各重发一次，不覆盖原始账本。"""
import asyncio
import json
import os
from datetime import datetime
from ..formal import inputs,BASE,SEAL,Q,Frozen
from ..data import OUT,PRIVATE,canonical,sha
from ..storage import Ledger
from ..recheck import revised

DST=OUT/'recovery'
LOCAL=PRIVATE/'recovery'


def load():
    """加载冻结协议并定位首轮全部非 valid 记录，校验请求体 SHA-256 与预期范围。"""
    policy,texts,shots,_=inputs()
    assert policy==json.loads(SEAL.read_bytes())['protocol']
    done=json.loads((BASE/'complete.json').read_bytes())
    assert done['seal']==sha(SEAL.read_bytes())
    jobs=[]
    for q in Q:
        raw=(BASE/(q+'.json')).read_bytes()
        assert sha(raw)==done['files'][q]
        for i,row in enumerate(json.loads(raw),1):
            if row['state']=='valid':
                continue
            assert row['label'] is None
            # 重建请求体并核对 SHA-256，保证模型、消息与采样参数与首轮完全一致
            body=dict(**policy['config']['parameters'],model=policy['config']['model'],
                      messages=revised(q,texts[row['id']],shots))
            assert sha(canonical(body))==row['request_sha']
            jobs.append((i,q,row))
    jobs.sort()
    # 严格限定只补跑首轮这 4 条缺失项，防止误重发已有标签的样本
    if [(i,q) for i,q,_ in jobs]!=[(1,'Q2'),(92,'Q2'),(131,'Q1'),(162,'Q2')]:
        raise ValueError('Unexpected retry scope')
    return policy,texts,shots,jobs


async def run():
    """串行执行 4 次补跑（超时延至 90 秒、零重试），结果写入独立 SQLite 账本。"""
    policy,texts,shots,jobs=load()
    cfg=policy['config']|dict(timeout_s=90,max_requests=4,concurrency=1,retries=0)
    assert os.environ.get('TONGJI_API_KEY') and cfg['max_points']==0
    DST.mkdir(exist_ok=True,parents=True)
    ledger=Ledger(LOCAL/'retry.sqlite')
    plan=dict(created=datetime.now().isoformat(),seal=sha(SEAL.read_bytes()),cfg=cfg,
              requests=[[i,q,r['request_sha']] for i,q,r in jobs],
              rule='One replay per missing label; accept strict valid output regardless of correctness')
    planfile=DST/'plan.json'
    if not planfile.exists():
        with planfile.open('x',encoding='utf8') as f:json.dump(plan,f,indent=2)
    prior=json.loads(planfile.read_bytes())
    assert prior==plan|dict(created=prior['created'])
    client=Frozen(cfg,ledger)
    client.texts,client.shots=texts,shots
    for i,q,row in jobs:
        print(i,q,await client.classify(row,q),flush=True)
    print(ledger.totals())
    ledger.db.close()


if __name__=='__main__':
    asyncio.run(run())
