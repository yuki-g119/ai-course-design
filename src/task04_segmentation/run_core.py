"""顺序执行独立核心实验，持久化状态；失败时保留日志并停止。"""
import subprocess,sys,time,traceback
from .common import ROOT,settings,save

def main():
    _,paths=settings();status={'started_at':time.time(),'test_evaluated':False,'experiments':{}}
    destination=paths['results_root']/'stage03/core_status.json'
    for name in ['U1','D1','U2','D2']:
        log=paths['runs_root']/f'core/{name}.log';log.parent.mkdir(parents=True,exist_ok=True)
        status['experiments'][name]={'status':'running','started_at':time.time(),'log':str(log)};save(destination,status)
        with log.open('a',encoding='utf8') as stream:
            result=subprocess.run([sys.executable,'-u','-m','src.task04_segmentation.train','--only',name],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        status['experiments'][name].update(status='completed' if result.returncode==0 else 'failed',exit_code=result.returncode,ended_at=time.time());save(destination,status)
        if result.returncode:raise RuntimeError(f'{name} failed; inspect {log}')
        from .summarize_core import main as summarize
        summarize()
    status['completed_at']=time.time();save(destination,status)

if __name__=='__main__':main()
