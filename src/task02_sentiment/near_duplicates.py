"""Bounded candidate audit, not an exhaustive proof of absence of near duplicates.

Character 5-gram hashing retrieves neighbours for a deterministic sample.
Containment is checked among retrieved candidates; no automatic removal.
"""
import json
import numpy as np
import yaml
from sklearn.feature_extraction.text import HashingVectorizer
from .audit import ROOT, save

def main():
    cfg=yaml.safe_load((ROOT/'configs/paths.local.yaml').read_text(encoding='utf-8'))
    for dataset in ['sst2','imdb']:
        p=ROOT/cfg['data_root']/'processed/task02_sentiment'/f'{dataset}.jsonl'
        rows=[json.loads(s) for s in p.open(encoding='utf-8')]
        texts=[r['text'].lower() for r in rows]
        vectorizer=HashingVectorizer(analyzer='char',ngram_range=(5,5),n_features=2**18,alternate_sign=False)
        matrix=vectorizer.transform(texts)
        transposed=matrix.T.tocsr()
        indices=np.random.default_rng(2026).choice(len(rows),min(500,len(rows)),replace=False)
        candidates=[]
        for i in indices:
            scores=(matrix[i]@transposed).toarray()[0]
            for j in np.argsort(scores)[-6:][::-1]:
                if i==j or scores[j]<.8: continue
                a,b=rows[i],rows[j]
                candidates.append({'id_a':a['id'],'id_b':b['id'],'role_a':a['role'],'role_b':b['role'],
                                   'similarity':float(scores[j]),'containment':texts[i] in texts[j] or texts[j] in texts[i],
                                   'label_conflict':a['label'] is not None and b['label'] is not None and a['label']!=b['label']})
        save(ROOT/f'results/task02_sentiment/audit/{dataset}_near_candidates.json',
             {'scope':'500 deterministic sampled queries, top 5 other candidates, cosine >= 0.8; NOT exhaustive',
              'automatic_removal':False,'candidates':candidates})
        print(dataset,'near_candidates',len(candidates),flush=True)
if __name__=='__main__': main()
