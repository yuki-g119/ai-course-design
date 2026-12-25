"""Offline preparation. No model predictions or network access."""
import json
from collections import Counter
import numpy as np

from .data import CFG, OUT, PRIVATE, canonical, config, corpus, sha
from .prompts import messages


def select(rows, seed, count, namespace):
    # Hash ranking is independent of input order and Python random implementation.
    def rank(r):
        return sha(canonical([seed, namespace, r['id']]))
    halves = [sorted((r for r in rows if r['label'] == y), key=rank)[:count]
              for y in (0, 1)]
    if any(len(h) != count for h in halves):
        raise ValueError('Insufficient samples')
    return sorted(halves[0] + halves[1], key=rank)


def lengths(rows):
    n = np.array([len(r['text'].split()) for r in rows])
    return dict(count=len(rows), mean_words=round(float(n.mean()), 2),
                p50_p90_p95_p99=np.percentile(n, [50,90,95,99]).tolist(),
                max_words=int(n.max()), over512=int((n > 512).sum()))


def save(path, obj):
    data = (json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + '\n').encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f'Refusing to replace {path}')
    else:
        with path.open('xb') as f:
            f.write(data)
    return sha(data)


def main():
    groups, digest = corpus()
    cfg = config('protocol')
    seed = cfg['seed']
    lo, hi = cfg['example_words']
    pool = [r for r in groups['train'] if lo <= len(r['text'].split()) <= hi]
    shots = select(pool, seed, 2, 'examples')
    sample = select(groups['final'], seed, cfg['per_class'], 'evaluation')
    dev = select(groups['validation'], seed, 5, 'development')
    private = PRIVATE / 'private_manifests'
    hashes = {}
    for name, rows in [('evaluation', sample), ('development', dev), ('examples', shots)]:
        fields = ['id','clean_hash','label','role','cleaning_version']
        if name == 'examples':
            fields.append('text')
        hashes[name] = save(private / (name+'.json'), [{k:r[k] for k in fields} for r in rows])
    for q in cfg['prompts']:
        hashes[q] = save(private / (q+'.json'), messages(q, '<REVIEW>', shots))
    audit = dict(corpus_sha256=digest, seed=seed, sample_counts=dict(Counter(
        str(r['label']) for r in sample)), sample=lengths(sample), population=lengths(groups['final']),
        sample_unique_texts=len({r['clean_hash'] for r in sample}),
        examples_counts=dict(Counter(str(r['label']) for r in shots)),
        example_words=[len(r['text'].split()) for r in shots],
        development=len(dev), split_overlap=0, api_calls=0,
        files_sha256=hashes, config_sha256={p.relative_to(CFG).as_posix():sha(p.read_bytes())
            for p in CFG.rglob('*') if p.is_file()})
    save(OUT / 'manifests/stage02.json', audit)
    print(json.dumps({k:v for k,v in audit.items() if 'sha256' not in k}, indent=2))


if __name__ == '__main__':
    main()
