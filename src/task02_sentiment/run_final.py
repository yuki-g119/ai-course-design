"""Stage 5 frozen pipeline; stops visibly on any failure."""
import os,subprocess,sys,datetime
from .audit import ROOT,save

def main():
    directory=ROOT/'runs/task02_sentiment/final';directory.mkdir(parents=True,exist_ok=True)
    env={**os.environ,'HF_HUB_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false'}
    status={'completed':[],'current':None,'all_complete':False}
    for step in ['freeze','evaluate','benchmark','final_plots','explain','final_summary']:
        status['current']=step;status['updated_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
        save(ROOT/'results/task02_sentiment/final/pipeline_status.json',status)
        with (directory/f'{step}.log').open('a',encoding='utf8') as f:
            code=subprocess.run([sys.executable,'-u','-m','src.task02_sentiment.'+step],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
        if code:
            status['failed']={'step':step,'returncode':code};save(ROOT/'results/task02_sentiment/final/pipeline_status.json',status);return
        status['completed'].append(step)
    status['current']=None;status['all_complete']=True;save(ROOT/'results/task02_sentiment/final/pipeline_status.json',status)
if __name__=='__main__':main()
