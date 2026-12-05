"""Read-only corpus audit. Run from repository root with -m."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import yaml
from .cleaning import clean, VERSION
from .splits import partition

ROOT = Path(__file__).resolve().parents[2]
def digest(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()
def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
def row(dataset, origin, role, label, raw):
    text = clean(raw, dataset)
    return dict(id=dataset+':'+origin, dataset=dataset, source=origin,
                role=role, label=label, raw_text=raw, text=text,
                raw_hash=digest(raw), clean_hash=digest(text), cleaning_version=VERSION)
def main():
    cfg=yaml.safe_load((ROOT/'configs/paths.local.yaml').read_text(encoding='utf-8'))
    base=ROOT/cfg['data_root']; out=ROOT/'results/task02_sentiment/audit'
    processed=base/'processed/task02_sentiment'
    audit_cfg=yaml.safe_load((ROOT/'configs/task02_sentiment/audit.yaml').read_text())
    assert audit_cfg['cleaning_version']==VERSION
    assert audit_cfg['validation_fraction']==.1
    for dataset in ['sst2','imdb']:
        records=[]
        if dataset=='sst2':
            for filename,role in [('train.tsv','development'),('dev.tsv','final'),('test.tsv','prediction')]:
                with (base/'public/SST-2/SST-2'/filename).open(encoding='utf-8',newline='') as f:
                    for i,r in enumerate(csv.DictReader(f,delimiter='\t')):
                        label=int(r['label']) if 'label' in r else None
                        assert label in (0,1,None)
                        records.append(row(dataset,f'{filename}:{i}',role,label,r['sentence']))
        else:
            directory=base/'public/aclImdb_v1/aclImdb'
            files=[p for split in ['train','test'] for label in ['pos','neg']
                   for p in sorted((directory/split/label).glob('*.txt'))]
            def load(p):
                rel=p.relative_to(directory)
                return row(dataset,rel.as_posix(),'development' if rel.parts[0]=='train' else 'final',
                           int(rel.parts[1]=='pos'),p.read_bytes().decode('utf-8'))
            with ThreadPoolExecutor(max_workers=16) as pool:
                for i,r in enumerate(pool.map(load,files)):
                    records.append(r)
                    if i%10000==0: print(dataset,i,flush=True)
        duplicate={}
        for key in ['raw_hash','clean_hash']:
            groups=defaultdict(list)
            for r in records: groups[r[key]].append(r)
            duplicate[key]=[{'hash':k,'ids':[r['id'] for r in g],
                             'conflict':len({r['label'] for r in g if r['label'] is not None})>1}
                            for k,g in groups.items() if len(g)>1]
        original=Counter(r['role'] for r in records)
        train,val,excluded=partition(records,seed=audit_cfg['seed'])
        retained=train+val+[r for r in records if r['role'] in ['final','prediction']]
        save(out/f'{dataset}_duplicates.json',duplicate)
        save(out/f'{dataset}_excluded.json',excluded)
        summary={'original':dict(original),'cleaning_version':VERSION,
                 'changed':sum(r['text']!=r['raw_text'] for r in records),
                 'empty':sum(not r['text'] for r in records),
                 'replacement_characters':sum('\ufffd' in r['raw_text'] for r in records),
                 'excluded':dict(Counter(r['reason'] for r in excluded)),
                 'splits':{role:dict(Counter(str(r['label']) for r in retained if r['role']==role))
                           for role in ['train','validation','final','prediction']}}
        save(out/f'{dataset}_summary.json',summary)
        processed.mkdir(parents=True,exist_ok=True)
        with (processed/f'{dataset}.jsonl').open('w',encoding='utf-8') as f:
            for r in retained: f.write(json.dumps(r,ensure_ascii=False)+'\n')
        print(dataset,json.dumps(summary),flush=True)
if __name__=='__main__': main()
