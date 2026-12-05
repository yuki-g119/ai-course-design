"""Freeze checkpoints and a train-only classical baseline before final scores."""
import hashlib,json,pickle
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from .audit import ROOT,save
from .train import load_development
import yaml

FINAL=ROOT/'results/task02_sentiment/final'
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def load_manifest():
    p=FINAL/'frozen_manifest.json';raw=p.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==(FINAL/'manifest.sha256').read_text().strip()
    manifest=json.loads(raw)
    for e in manifest['entries']:
        for file,digest in e['hashes'].items():
            if sha(ROOT/file)!=digest:raise ValueError('Frozen artifact changed: '+file)
    return manifest
def main():
    FINAL.mkdir(parents=True,exist_ok=True)
    if (FINAL/'frozen_manifest.json').exists():load_manifest();print('Existing manifest verified');return
    paths=yaml.safe_load((ROOT/'configs/paths.local.yaml').read_text(encoding='utf8'))
    names=['sst2_bert','sst2_gpt2','imdb_bert','imdb_gpt2','imdb_bert_512','imdb_gpt2_512','imdb_bert_headtail256','imdb_gpt2_headtail256']
    entries=[]
    for name in names:
        r=json.loads((ROOT/f'results/task02_sentiment/metrics/{name}.json').read_text());c=r['config']
        stage=c.get('stage','core');checkpoint=Path(f'runs/task02_sentiment/{stage}/{name}/best')
        hashes={str(checkpoint/p.name).replace('\\','/'):sha(p) for p in (ROOT/checkpoint).iterdir() if p.is_file()}
        entries.append({'id':name,'dataset':c['dataset'],'model':c['model'],'length':c['max_length'],
                        'strategy':c.get('strategy','head'),'pooling':c.get('pooling','last'),
                        'checkpoint':checkpoint.as_posix(),'epoch':r['best_epoch'],'validation_macro_f1':r['best_validation']['macro_f1'],
                        'representative':name in ['sst2_bert','sst2_gpt2','imdb_bert_512','imdb_gpt2_512'],'hashes':hashes})
    for dataset in ['sst2','imdb']:
        rows=load_development(ROOT/paths['task02']['processed_root']/f'{dataset}.jsonl')['train']
        pipeline=Pipeline([('tfidf',TfidfVectorizer(ngram_range=(1,2),max_features=100000,min_df=2,sublinear_tf=True)),
                           ('classifier',LogisticRegression(C=1.,max_iter=1000,solver='liblinear',random_state=2026))])
        pipeline.fit([r['text'] for r in rows],[r['label'] for r in rows])
        p=ROOT/f'runs/task02_sentiment/final_baselines/{dataset}.pkl';p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('wb') as f:pickle.dump(pipeline,f)
        entries.append({'id':dataset+'_tfidf_lr','dataset':dataset,'model':'tfidf_lr','checkpoint':p.relative_to(ROOT).as_posix(),
                        'representative':False,'hashes':{p.relative_to(ROOT).as_posix():sha(p)},
                        'parameters':{'ngrams':[1,2],'max_features':100000,'min_df':2,'sublinear_tf':True,'C':1,'solver':'liblinear','max_iter':1000,'seed':2026},'fit_role':'train_only'})
    manifest={'entries':entries,'selection_basis':'internal validation Macro-F1 only; exact SST2 GPT2 length tie resolved to prespecified 128',
              'final_roles':{'sst2':'official dev, 872','imdb':'official test, 25000'},
              'evaluation_precision':'FP32','attention':'sdpa','batch_size':4,'no_post_test_selection':True,
              'processed_root':paths['task02']['processed_root'],
              'processed_hashes':{d:sha(ROOT/paths['task02']['processed_root']/f'{d}.jsonl') for d in ['sst2','imdb']}}
    save(FINAL/'frozen_manifest.json',manifest)
    (FINAL/'manifest.sha256').write_text(sha(FINAL/'frozen_manifest.json'))
    print('Frozen 10 models before any final scores',flush=True)
if __name__=='__main__':main()
