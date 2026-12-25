"""Task 02 API development probe. Explicit opt-in; never select final rows."""
import argparse
import asyncio
import json
import os
import time
from datetime import datetime

from .client import Client
from .data import OUT, PRIVATE, CFG, ROOT, config, sha
from .storage import Ledger


def load():
    audit = json.loads((OUT/'manifests/stage02.json').read_bytes())
    for name, h in audit['config_sha256'].items():
        if sha((CFG/name).read_bytes()) != h:
            raise ValueError('Stage II config changed')
    def items(name):
        b = (PRIVATE/'private_manifests'/(name+'.json')).read_bytes()
        if sha(b) != audit['files_sha256'][name]:
            raise ValueError('Manifest mismatch')
        return json.loads(b)
    dev, shots = items('development'), items('examples')
    path = ROOT/'数据/processed/task02_sentiment/imdb.jsonl'
    if sha(path.read_bytes()) != audit['corpus_sha256']:
        raise ValueError('Corpus changed')
    wanted = {r['id'] for r in dev+shots}
    rows = {}
    with path.open(encoding='utf8') as f:
        for line in f:
            r = json.loads(line)
            if r['id'] in wanted:
                rows[r['id']] = r
                if len(rows)==len(wanted):
                    break
    for group, role in [(dev,'validation'),(shots,'train')]:
        for r in group:
            if r['role'] != role or any(rows[r['id']][k]!=v for k,v in r.items()):
                raise ValueError('Role or content mismatch')
    return [rows[r['id']] for r in dev], shots


async def probe(limit, network_recheck=False):
    dev, shots = load()
    if not os.environ.get('TONGJI_API_KEY'):
        raise RuntimeError('Missing TONGJI_API_KEY')
    cfg = config('providers') | dict(live=True, max_requests=40, retries=0,
        max_billed_input_tokens=1048576, max_billed_output_tokens=32,
        input_points_per_million=0, output_points_per_million=0)
    out = OUT/'smoke'
    if network_recheck:
        first = json.loads((out/'batch_01.json').read_bytes())
        if first['attempts'][0]['status'] != 403:
            raise ValueError('Recheck only after the initial network rejection')
        out = out/'after_network_change'
    ledger = Ledger(PRIVATE/'smoke'/out.name/'attempts.sqlite' if network_recheck
                    else PRIVATE/'smoke/attempts.sqlite')
    out.mkdir(exist_ok=True,parents=True)
    jobs = [(r,q) for r in dev for q in config('protocol')['prompts']]
    for start,end,width in [(0,1,1),(1,4,1),(4,12,2),(12,24,4),(24,40,8)]:
        if end>limit:
            break
        file = out/f'batch_{end:02}.json'
        if file.exists():
            previous = json.loads(file.read_bytes())
            if not transport_ok(previous):
                break
            continue
        # Two short waves at each width, not an estimate of allowed sustained RPM.
        client = Client(cfg | dict(concurrency=width,rpm=6000 if width>1 else 60),ledger)
        t = time.monotonic()
        states = await asyncio.gather(*(client.classify(r,q,shots) for r,q in jobs[start:end]))
        elapsed = time.monotonic()-t
        info = dict(timestamp=datetime.now().isoformat(), concurrency=width, wall_s=elapsed,
                    states=states, cumulative=ledger.totals(), attempts=[])
        for state,(r,q) in zip(states,jobs[start:end]):
            if state in ('skip','budget','halted'):
                continue
            status,seconds,usage,raw = ledger.db.execute(
                """SELECT status,elapsed,usage,body FROM attempts JOIN responses USING(key,n)
                WHERE json_extract(meta,'$.id')=? AND json_extract(meta,'$.prompt')=?""",
                (r['id'],q)).fetchone()
            try:
                data = json.loads(raw)
                if not isinstance(data,dict):
                    data = {}
            except ValueError:
                data = {}
            usage = json.loads(usage)
            reasoning = None
            if state=='valid':
                reasoning = bool(data['choices'][0]['message'].get('reasoning_content'))
            info['attempts'].append(dict(prompt=q,status=status,seconds=seconds,
                model=data.get('model'),reasoning_content_present=reasoning,usage=usage))
        info['passed'] = all(s=='valid' for s in states) and not any(
            a['reasoning_content_present'] for a in info['attempts'])
        file.write_text(json.dumps(info,indent=2),encoding='utf8')
        print(json.dumps(info),flush=True)
        if not transport_ok(info):
            break
    ledger.db.close()


def transport_ok(info):
    # Count malformed responses as failures, but allow subsequent distinct probes.
    return (all(s in ('valid','invalid') for s in info['states'])
            and all(a['model']=='Qwen4-35B-A3B' and a['usage']
                    and not a['reasoning_content_present'] and not a['usage'].get('reasoning_tokens')
                    for a in info['attempts']))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--confirmed-free-limit',type=int,choices=[1,4,12,24,40],required=True)
    p.add_argument('--after-network-change', action='store_true')
    args = p.parse_args()
    asyncio.run(probe(args.confirmed_free_limit,args.after_network_change))
