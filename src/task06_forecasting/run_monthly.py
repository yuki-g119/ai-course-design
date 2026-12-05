"""Explicit gates: baseline -> review -> tune -> refit/freeze -> evaluate."""
import argparse,subprocess,sys,os
from .common import ROOT,RESULTS,save
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--with-tuning',action='store_true');args=parser.parse_args()
    steps=['train']+(['tune','freeze_monthly','evaluate','verify_monthly','monthly_summary'] if args.with_tuning else [])
    folder=ROOT/'runs/task06_forecasting/monthly';folder.mkdir(parents=True,exist_ok=True)
    status={'completed':[],'current':None,'all_complete':False,'test_scored':False}
    for step in steps:
        status['current']=step
        if step=='evaluate':status['final_evaluation_started']=True
        save(RESULTS/'monthly/pipeline_status.json',status)
        with (folder/f'{step}.log').open('a',encoding='utf8') as f:
            code=subprocess.run([sys.executable,'-u','-m','src.task06_forecasting.'+step],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT).returncode
        if code:
            status['failed']={'step':step,'returncode':code};save(RESULTS/'monthly/pipeline_status.json',status);return
        if step=='train':
            from .monthly_summary import baseline_review
            if len(baseline_review())!=18:raise RuntimeError('18 baseline gate failed')
        status['completed'].append(step)
        if step=='evaluate':status['test_scored']=True
    status['current']=None;status['all_complete']=True;save(RESULTS/'monthly/pipeline_status.json',status)
if __name__=='__main__':main()
