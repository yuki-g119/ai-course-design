"""Task II, stage IV. Seal first, then collect blind predictions under a fixed budget."""
import argparse
import asyncio
import json
import os
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from .client import Client
from .data import ROOT,OUT,PRIVATE,canonical,sha
from .recheck import settings,revised
from .sampling import save
from .smoke import load
from .storage import Ledger

BASE = OUT/'formal'
SEAL = OUT/'manifests/stage04.json'
DB = PRIVATE/'formal/v2.sqlite'
Q = ('Q1','Q2','Q3','Q4')


def inputs():
    _,shots = load()
    audit = json.loads((OUT/'manifests/stage02.json').read_bytes())
    buf = (PRIVATE/'private_manifests/evaluation.json').read_bytes()
    if sha(buf)!=audit['files_sha256']['evaluation']:
        raise ValueError('Evaluation list changed')
    samples = json.loads(buf)
    wanted = {r['id']:r for r in samples}
    if len(wanted)!=1000 or len(samples)!=1000 or Counter(r['label'] for r in samples)!={0:500,1:500}:
        raise ValueError('Wrong sample')
    texts = {}
    with (ROOT/'数据/processed/task02_sentiment/imdb.jsonl').open(encoding='utf8') as f:
        for line in f:
            r = json.loads(line)
            k = r['id']
            if k in wanted:
                if r['role']!='final' or any(r[field]!=v for field,v in wanted[k].items()):
                    raise ValueError('Sample mismatch')
                texts[k]=r['text']
    if texts.keys()!=wanted.keys():
        raise ValueError('Missing sample')
    jobs = [(k,q) for i,k in enumerate(wanted) for q in Q[i%4:]+Q[:i%4]]
    policy = dict(config=settings(4000),sample_sha256=sha(buf),corpus=audit['corpus_sha256'],
        primary='end_to_end_accuracy',secondary='valid_macro_f1',invalid='retain as failure',
        order_sha256=sha(canonical(jobs)),stage02=sha((OUT/'manifests/stage02.json').read_bytes()),
        prompt_sha256={q:sha(canonical(revised(q,'<REVIEW>',shots))) for q in Q},
        source={p.name:sha(p.read_bytes()) for p in Path(__file__).parent.glob('*.py')})
    return policy,texts,shots,jobs


class Frozen(Client):
    def prepare(self,row,q,examples):
        return revised(q,self.texts[row['id']],self.shots)


async def main(action):
    policy,texts,shots,jobs = inputs()
    if action=='seal':
        if DB.exists():
            raise RuntimeError('Already started')
        for q in Q:
            save(PRIVATE/f'formal/{q}.json',revised(q,'<REVIEW>',shots))
        if not SEAL.exists():
            save(SEAL,dict(created=datetime.now().isoformat(),protocol=policy))
        if json.loads(SEAL.read_bytes())['protocol']!=policy:
            raise ValueError('Seal differs')
        print('sealed',sha(SEAL.read_bytes()),len(jobs))
        return
    if json.loads(SEAL.read_bytes())['protocol']!=policy or not os.getenv('TONGJI_API_KEY'):
        raise ValueError('Missing credential or frozen protocol mismatch')
    BASE.mkdir(parents=True,exist_ok=True)
    ledger = Ledger(DB)
    client = Frozen(policy['config'],ledger)
    client.shots,client.texts = shots,texts
    done = {(m['id'],m['prompt']) for (s,) in ledger.db.execute('SELECT meta FROM attempts')
            for m in [json.loads(s)]}
    remaining = [job for job in jobs if job not in done]
    start = time.monotonic()
    with (BASE/'progress.jsonl').open('a',encoding='utf8') as log:
        for i in range(0,len(remaining),100):
            batch = remaining[i:i+100]
            await asyncio.gather(*(client.classify({'id':k},q) for k,q in batch))
            info = dict(timestamp=datetime.now().isoformat(),session_s=time.monotonic()-start,
                        states=dict(ledger.db.execute('SELECT state,count(*) FROM attempts GROUP BY state')),
                        **ledger.totals())
            print(json.dumps(info),file=log,flush=True)
            print(info['requests'],info['states'],flush=True)
            if client.stop:
                break
    records = {}
    for meta,state,label,elapsed,status,usage in ledger.db.execute(
            'SELECT meta,state,label,elapsed,status,usage FROM attempts'):
        m=json.loads(meta)
        records[m['id'],m['prompt']]=dict(**m,state=state,label=label,elapsed=elapsed,
                                          status=status,usage=json.loads(usage) if usage else None)
    if len(records)==4000 and set(records)==set(jobs):
        for q in Q:
            save(BASE/f'{q}.json',[records[k,p] for k,p in jobs if p==q])
        save(BASE/'complete.json',dict(seal=sha(SEAL.read_bytes()),totals=ledger.totals(),
              files={q:sha((BASE/f'{q}.json').read_bytes()) for q in Q}))
    ledger.db.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['seal','collect'])
    asyncio.run(main(parser.parse_args().action))
