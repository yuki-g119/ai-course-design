"""Read only the corpus pinned by Task 02."""
import hashlib
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
CFG = ROOT / 'configs/task02_sentiment/llm_imdb'
OUT = ROOT / 'results/task02_sentiment/llm_imdb'
PRIVATE = ROOT / 'runs/task02_sentiment/llm_imdb'


def read(p):
    return p.read_text(encoding='utf-8-sig')


def config(name):
    return yaml.safe_load(read(CFG / (name + '.yaml')))


def sha(b):
    return hashlib.sha256(b).hexdigest()


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()


def corpus():
    base = ROOT / 'results/task02_sentiment/final'
    raw = (base / 'frozen_manifest.json').read_bytes()
    if sha(raw) != read(base / 'manifest.sha256').strip():
        raise ValueError('Task02 manifest mismatch')
    manifest = json.loads(raw)
    path = ROOT / manifest['processed_root'] / 'imdb.jsonl'
    digest = manifest['processed_hashes']['imdb']
    if sha(path.read_bytes()) != digest:
        raise ValueError('Corpus hash mismatch')
    groups = {k: [] for k in ('train', 'validation', 'final')}
    ids, owners = set(), {}
    with path.open(encoding='utf8') as f:
        for line in f:
            r = json.loads(line)
            role, key = r['role'], r['clean_hash']
            prefix = 'test' if role == 'final' else 'train'
            label = r['label']
            if (label not in (0, 1) or r['id'] in ids or r['dataset'] != 'imdb'
                    or not r['source'].startswith(prefix + '/' + ('neg','pos')[label] + '/')
                    or not r['text'].strip() or sha(r['text'].encode()) != key
                    or owners.setdefault(key, role) != role):
                raise ValueError('Invalid row or cross-split overlap')
            ids.add(r['id'])
            groups[role].append(r)
    if [len(v) for v in groups.values()] != [22301, 2478, 25000]:
        raise ValueError('Unexpected split sizes')
    return groups, digest

