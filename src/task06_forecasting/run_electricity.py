"""Explicit stage gates; --with-blind authorizes the final one-shot reader."""
import argparse,subprocess,sys
from .common import ROOT,save
from .electricity import OUT

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--with-blind',action='store_true');args=parser.parse_args()
    steps=[('forecast',['--step','all']),('plots',[]),('verify_electricity',['--pre-blind'])]
    if args.with_blind:steps += [('evaluate',['--electricity-blind']),('plots',['--post-blind']),('verify_electricity',[])]
    # On a completed blind run, only verify saved artifacts; never train/choose again.
    if (OUT/'blind_read_started.json').exists():steps=[('verify_electricity',[])]
    completed=[]
    for module,options in steps:
        save(OUT/'pipeline_status.json',{'completed':completed,'current':[module,*options],'all_complete':False})
        subprocess.run([sys.executable,'-m',f'src.task06_forecasting.{module}',*options],cwd=ROOT,check=True)
        completed.append([module,*options])
    save(OUT/'pipeline_status.json',{'completed':completed,'current':None,'all_complete':True,'blind_scored':(OUT/'blind_results.json').exists()})

if __name__=='__main__':main()
