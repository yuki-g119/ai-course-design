"""Non-overwriting baseline evaluation, isolated diagnoses, frozen style matrix."""
import gc,json,traceback
import torch
from .common import ROOT,config,digest,save_json
from .stage05_eval import evaluate
from .train_gan import train
from .style.transfer import run as style

def main():
    protocol=ROOT/'results/task05_generation/audit/stage56_protocol.json'
    if protocol.exists():raise FileExistsError('Existing protocol: inspect completion before restart')
    originals={}
    for parent in ('runs/task05/formal','results/task05_generation/formal'):
        for name in ('vanilla','dcgan','cgan'):
            for path in (ROOT/parent/name).rglob('*'):
                if path.is_file():originals[str(path)]=digest(path)
    frozen={'original_files_sha256':originals,'diagnostics':config('diagnostics.yaml'),'style':config('style.yaml'),
            'baseline_aliases':{'vanilla':'Vanilla GAN','dcgan':'DCGAN_base','cgan':'cGAN_base'},
            'evaluation':'10000 shared independent z from CPU generator 8127; fixed classifier; no test re-evaluation',
            'diagnostic_selection':'prespecified epoch30, fresh pretrained-free GAN initialization seed2026; no candidate search'}
    save_json(protocol,frozen);results={'baselines':{},'diagnostics':{},'style':{}}
    for name,alias in [('vanilla','Vanilla_GAN'),('dcgan','DCGAN_base'),('cgan','cGAN_base')]:
        results['baselines'][alias]=evaluate(name,alias,'baselines');gc.collect();torch.cuda.empty_cache()
    for name,overrides in [('dcgan_diag_fix',{'diagnostic_change':'D BatchNorm -> Identity only'}),('cgan_diag_fix',{'real_target':.9,'diagnostic_change':'D real BCE target 1 -> 0.9 only'})]:
        train(name,True,overrides=overrides)
        results['diagnostics'][name]={'training':train(name,overrides=overrides),'evaluation':evaluate(name,name,'diagnostics')}
        save_json(ROOT/'results/task05_generation/stage05/results.json',results)
        gc.collect();torch.cuda.empty_cache()
    cfg=config('style.yaml')
    for pair in ('gear','animal'):
        for beta in cfg['weight_candidates']:
            key=f'{pair}_full_beta{beta:g}';results['style'][key]=style(pair,False,{'style_weight':beta},key)
        for layers in ('shallow','deep'):
            key=f'{pair}_{layers}';results['style'][key]=style(pair,False,{'style_layers':cfg['layer_sets'][layers]},key)
        save_json(ROOT/'results/task05_generation/stage06/results.json',results['style'])
        gc.collect();torch.cuda.empty_cache()
    assert all(digest(path)==value for path,value in originals.items())
    save_json(ROOT/'results/task05_generation/stage05/results.json',results)
    save_json(ROOT/'results/task05_generation/stage06/results.json',results['style'])
    save_json(ROOT/'results/task05_generation/metrics/stage56_status.json',{'status':'complete','baseline_evaluations':3,'diagnostic_evaluations':2,'style_runs':len(results['style']),'original_hashes_unchanged':True})
    print('STAGES 05 + 06 COMPLETE; BASELINE HASHES UNCHANGED',flush=True)

if __name__=='__main__':
    try:main()
    except Exception:
        save_json(ROOT/'results/task05_generation/metrics/stage56_failure.json',{'traceback':traceback.format_exc()});raise
