"""Stage 02 only: deliberately tiny runs, never formal experiments."""
import gc
import platform
import traceback
import torch
from .common import ROOT, save_json
from .classifier import train as classifier
from .train_gan import train
from .evaluate_gan import evaluate
from .latent import run as latent
from .features import run as features
from .style.transfer import run as style

def main():
    result={'purpose':'engineering_only; no formal quality conclusions',
            'environment':{'python':platform.python_version(),'torch':torch.__version__,'cuda':torch.version.cuda,
                           'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'},
            'classifier':classifier(True),'gan':{}}
    for name in ('vanilla','dcgan','cgan'):
        first=train(name,True)
        resumed=train(name,True,True,epochs_override=2,max_batches_override=1)
        assert first['steps']==2 and resumed['steps']==3 and resumed['optimizer_restored']
        assert resumed['reload_max_abs_delta']<=1e-6
        result['gan'][name]={'initial':first,'resume':resumed,'evaluation':evaluate(name,True,100)}
        if name!='vanilla':
            latent(name,True);features(name,True)
        gc.collect();torch.cuda.empty_cache()
    result['style']={}
    for pair in ('gear','animal'):
        result['style'][pair]=style(pair,True)
        gc.collect();torch.cuda.empty_cache()
    result['status']='passed'
    save_json(ROOT/'results/task05_generation/smoke/suite_results.json',result)
    print('STAGE02 SMOKE SUITE PASSED',flush=True)

if __name__=='__main__':
    try:main()
    except Exception:
        save_json(ROOT/'results/task05_generation/smoke/failure.json',{'status':'failed','traceback':traceback.format_exc()})
        raise
