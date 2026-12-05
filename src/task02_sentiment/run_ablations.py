"""Durable sequential stage-4 orchestration; fail visibly, no final evaluation."""
import datetime,json,os,subprocess,sys,traceback
import yaml
from .audit import ROOT,save

def main():
    config='configs/task02_sentiment/ablations.yaml'
    cfg=yaml.safe_load((ROOT/config).read_text())
    status_path=ROOT/'results/task02_sentiment/metrics/ablation_status.json'
    logroot=ROOT/'runs/task02_sentiment/ablations';logroot.mkdir(parents=True,exist_ok=True)
    env={**os.environ,'HF_HUB_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false'}
    status={'completed':[],'current':None,'failed':{},'all_complete':False,'final_evaluation_performed':False}
    for exp in cfg['experiments']:
        name=exp['id'];status['current']=name;status['updated_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save(status_path,status)
        with (logroot/f'{name}.log').open('a',encoding='utf8') as stream:
            code=subprocess.run([sys.executable,'-u','-m','src.task02_sentiment.train','--fast','--config',config,'--only',name],
                                cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT).returncode
        if code!=0:
            status['failed'][name]={'returncode':code,'log':str(logroot/f'{name}.log')};save(status_path,status);return
        status['completed'].append(name);save(status_path,status)
    status['current']='validation_strata_analysis';save(status_path,status)
    with (logroot/'analysis.log').open('a',encoding='utf8') as stream:
        code=subprocess.run([sys.executable,'-u','-m','src.task02_sentiment.ablation_analysis'],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT).returncode
    status['all_complete']=code==0;status['current']=None
    if code:status['failed']['analysis']={'returncode':code}
    status['updated_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save(status_path,status)
if __name__=='__main__':main()
