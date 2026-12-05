"""Real tokenizer statistics, no model weights or training required."""
import json
from collections import defaultdict
import numpy as np
import yaml
from transformers import AutoTokenizer
from .audit import ROOT, save

def main():
    cfg=yaml.safe_load((ROOT/'configs/paths.local.yaml').read_text(encoding='utf-8'))
    output=ROOT/'results/task02_sentiment/audit'
    for name in ['google-bert/bert-base-uncased','openai-community/gpt2']:
        try:
            tokenizer=AutoTokenizer.from_pretrained(name,cache_dir=str(ROOT/'weights/huggingface'))
        except Exception as exc:
            save(output/(name.split('/')[-1]+'_unavailable.json'),{'error':str(exc)})
            print(name,'UNAVAILABLE',str(exc),flush=True)
            continue
        for dataset,limits in [('sst2',[64,128]),('imdb',[256,512])]:
            source=ROOT/cfg['data_root']/'processed/task02_sentiment'/f'{dataset}.jsonl'
            groups=defaultdict(list)
            with source.open(encoding='utf-8') as f:
                rows=[json.loads(line) for line in f]
            for start in range(0,len(rows),256):
                batch=rows[start:start+256]
                encoded=tokenizer([r['text'] for r in batch],add_special_tokens=True,truncation=False,padding=False)
                for r,ids in zip(batch,encoded['input_ids']):
                    groups[r['role']].append(len(ids))
                    groups[r['role']+':label='+str(r['label'])].append(len(ids))
            result={}
            for group,values in groups.items():
                x=np.asarray(values); budgets={}
                for limit in limits:
                    clipped=np.minimum(x,limit)
                    shuffled=np.random.default_rng(2026).permutation(clipped)
                    allocated=sum(len(b)*int(max(b)) for b in [shuffled[i:i+16] for i in range(0,len(x),16)])
                    budgets[str(limit)]={'over_limit_fraction':float(np.mean(x>limit)),
                        'discarded_token_fraction':float(np.maximum(x-limit,0).sum()/x.sum()),
                        'effective_mean':float(clipped.mean()),
                        'static_padding_fraction':float(1-clipped.sum()/(len(x)*limit)),
                        'dynamic_padding_fraction_batch16_seed2026':float(1-clipped.sum()/allocated)}
                result[group]={'n':len(x),'mean':float(x.mean()),'p50_p90_p95_p99':np.percentile(x,[50,90,95,99]).tolist(),
                               'max':int(x.max()),'budgets':budgets}
            save(output/f'{dataset}_{name.split("/")[-1]}_lengths.json',result)
            save(output/f'{name.split("/")[-1]}_tokenizer_metadata.json',
                 {'name':name,'class':type(tokenizer).__name__,
                  'special_tokens':tokenizer.special_tokens_map,
                  'empty_input_with_special_tokens':tokenizer('',add_special_tokens=True)['input_ids'],
                  'init_kwargs':{k:str(v) for k,v in tokenizer.init_kwargs.items()},
                  'padding_simulation':'random batches of 16, seed 2026, pad to longest; no multiple-of rounding',
                  'length_policy':'clean text; add_special_tokens=True; GPT2 no manually appended EOS'})
            print(dataset,name,'DONE',flush=True)
if __name__=='__main__': main()
