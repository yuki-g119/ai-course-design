"""Summarize completed stage-3 records; never fabricate missing experiments."""
import argparse,json,time
from .audit import ROOT,save

def main():
    p=argparse.ArgumentParser();p.add_argument('--watch',action='store_true');args=p.parse_args()
    names=['sst2_bert','sst2_gpt2','imdb_bert','imdb_gpt2']
    directory=ROOT/'results/task02_sentiment/metrics'
    while True:
        completed={};failed={};progress={}
        for name in names:
            metric=directory/f'{name}.json';run=ROOT/'runs/task02_sentiment/core'/name
            if metric.exists():completed[name]=json.loads(metric.read_text(encoding='utf-8'))
            elif (run/'failure.json').exists():failed[name]=json.loads((run/'failure.json').read_text(encoding='utf-8'))
            elif (run/'progress.json').exists():progress[name]=json.loads((run/'progress.json').read_text(encoding='utf-8'))
        save(directory/'core_status.json',{'completed':list(completed),'failed':failed,'progress':progress,
                                        'all_complete':len(completed)==4,'final_evaluation_performed':False})
        lines=['# Stage 3 internal validation results','',
               'Only actual completed runs are reported. Final evaluation has not been performed.','',
               '| Experiment | Val Acc | Val Macro-F1 | Best epoch | Minutes | Peak allocated MiB | Peak reserved MiB |',
               '|---|---:|---:|---:|---:|---:|---:|']
        for name in names:
            if name not in completed:
                lines.append(f'| {name} | pending | pending | — | — | — | — |');continue
            r=completed[name];v=r['best_validation']
            lines.append(f"| {name} | {v['accuracy']:.4f} | {v['macro_f1']:.4f} | {r['best_epoch']} | {r['seconds']/60:.1f} | {r['peak_allocated_mib']:.1f} | {r['peak_reserved_mib']:.1f} |")
        (ROOT/'report/task02_sentiment/STAGE03_RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        if len(completed)==4 or failed or not args.watch:break
        time.sleep(30)
if __name__=='__main__':main()
