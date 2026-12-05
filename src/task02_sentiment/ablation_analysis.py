"""Internal validation only, selected checkpoints, truncation strata."""
import gc,json
import torch,yaml
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score,f1_score
from .audit import ROOT,save
from .data import tokenizer_for
from .models import build
from .train import load_development,encode,PadBatch

def main():
    cfg=yaml.safe_load((ROOT/'configs/task02_sentiment/ablations.yaml').read_text())
    paths=yaml.safe_load((ROOT/'configs/paths.local.yaml').read_text(encoding='utf8'))
    metrics=ROOT/'results/task02_sentiment/metrics'
    for name in ['imdb_bert','imdb_gpt2','imdb_bert_512','imdb_gpt2_512']:
        summary_path=metrics/f'{name}.json'
        if not summary_path.exists():continue
        summary=json.loads(summary_path.read_text());exp=summary['config'];kind=exp['model'];limit=exp['max_length']
        tok=tokenizer_for(kind);rows=load_development(ROOT/paths['task02']['processed_root']/'imdb.jsonl')['validation']
        raw=tok([r['text'] for r in rows],add_special_tokens=True,truncation=False,padding=False)['input_ids']
        lengths=[len(ids) for ids in raw]
        stage='core' if name in ['imdb_bert','imdb_gpt2'] else 'ablations'
        model=build(kind,tok,offline=True,checkpoint=ROOT/f'runs/task02_sentiment/{stage}/{name}/best',attention='sdpa').cuda().eval()
        loader=DataLoader(encode(rows,tok,limit),batch_size=4,collate_fn=PadBatch(tok));pred=[]
        with torch.inference_mode():
            for batch in loader:
                batch.pop('labels');pred.extend(model(**{k:v.cuda() for k,v in batch.items()}).logits.argmax(1).cpu().tolist())
        result={}
        # Shared 256-token strata permit paired comparisons across length budgets.
        for threshold in sorted(set([256,limit])):
            for truncated in [False,True]:
                ids=[i for i,n in enumerate(lengths) if (n>threshold)==truncated]
                y=[rows[i]['label'] for i in ids];p=[pred[i] for i in ids]
                result[f'threshold{threshold}_truncated{truncated}']={'n':len(ids),'accuracy':accuracy_score(y,p) if ids else None,
                    'macro_f1':f1_score(y,p,labels=[0,1],average='macro',zero_division=0) if ids else None}
        save(metrics/f'{name}_truncation_strata.json',{'scope':'internal_validation_only','groups':result})
        del model;gc.collect();torch.cuda.empty_cache()
    lines=['# Stage 4 internal-validation ablations','',
           'All new runs start from original pretrained weights. No final evaluation.','',
           '| Experiment | Baseline | Val Acc | Val Macro-F1 | Delta F1 | Best epoch | Minutes | Allocated MiB | Reserved MiB |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for exp in cfg['experiments']:
        p=metrics/f"{exp['id']}.json"
        if not p.exists():lines.append(f"| {exp['id']} | {exp['baseline']} | pending | pending | — | — | — | — | — |");continue
        r=json.loads(p.read_text());b=json.loads((metrics/f"{exp['baseline']}.json").read_text());v=r['best_validation']
        lines.append(f"| {exp['id']} | {exp['baseline']} | {v['accuracy']:.4f} | {v['macro_f1']:.5f} | {v['macro_f1']-b['best_validation']['macro_f1']:+.5f} | {r['best_epoch']} | {r['seconds']/60:.1f} | {r['peak_allocated_mib']:.1f} | {r['peak_reserved_mib']:.1f} |")
    (ROOT/'report/task02_sentiment/STAGE04_RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
if __name__=='__main__':main()
