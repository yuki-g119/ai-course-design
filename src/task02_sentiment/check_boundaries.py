"""Validate saved corpora without loading any final-evaluation model scores."""
import json
import yaml
from .audit import ROOT, save
from .cleaning import clean

def main():
    assert clean('Good<br />not bad &amp; fun','imdb')=='Good not bad & fun'
    assert clean('  not good !  ','sst2')=='not good !'
    cfg=yaml.safe_load((ROOT/'configs/paths.local.yaml').read_text(encoding='utf-8'))
    results={}
    for dataset in ['sst2','imdb']:
        p=ROOT/cfg['data_root']/'processed/task02_sentiment'/f'{dataset}.jsonl'
        with p.open(encoding='utf-8') as f: rows=[json.loads(line) for line in f]
        groups={role:{r['clean_hash'] for r in rows if r['role']==role}
                for role in ['train','validation','final']}
        assert not groups['train']&groups['validation']
        assert not (groups['train']|groups['validation'])&groups['final']
        assert len({r['id'] for r in rows})==len(rows)
        assert all('unsup' not in r['source'] for r in rows)
        assert all(r['label'] in [0,1] for r in rows if r['role']!='prediction')
        assert all(r['label'] is None for r in rows if r['role']=='prediction')
        results[dataset]={'passed':True,'records':len(rows),'unique_ids':True,
                          'train_validation_overlap':0,'development_final_overlap':0,
                          'unsup_records':0}
    save(ROOT/'results/task02_sentiment/audit/boundary_checks.json',results)
    print(results)
if __name__=='__main__': main()
