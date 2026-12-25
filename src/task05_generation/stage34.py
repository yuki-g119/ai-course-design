"""Authorized sequential stage 03 gate and stage 04 formal training."""
import gc,json,traceback
import torch
from .common import ROOT,config,digest,save_json
from .classifier import train as train_classifier,evaluate_and_freeze
from .train_gan import train

def main():
    style=config('style.yaml');gan=config('gan.yaml')
    assert style['content_weight']==1 and style['tv_weight']==1e-4 and style['long_edge']==384
    assert style['weight_candidates']==[1e4,1e5,1e6]
    assert gan['epochs']==30 and gan['z_dim']==100 and gan['seed']==2026
    freeze=ROOT/'results/task05_generation/audit/stage34_protocol.json'
    protocol={'style':style,'gan':gan,'classifier':config('classifier.yaml'),
              'split_sha256':digest(ROOT/'results/task05_generation/audit/mnist_split.json'),
              'acceleration':'FP32, batch 128 unchanged; resident GPU MNIST tensors; reduced scalar sync; no mixed precision or TF32 enabled',
              'diagnostic_noise':'independent CPU generator seed 2026 shared across models',
              'gate':'single official test; accuracy >=0.985; stop on failure, no automatic retraining',
              'stages_05_06':'not authorized in this run'}
    if freeze.exists():raise FileExistsError('Stage 03/04 protocol already exists; inspect before restart')
    save_json(freeze,protocol)
    train_classifier(False);gate=evaluate_and_freeze()
    if not gate['gate_passed']:
        save_json(ROOT/'results/task05_generation/metrics/stage34_status.json',{'status':'classifier_gate_failed'});return
    result={'classifier':gate,'gan':{}}
    gc.collect();torch.cuda.empty_cache()
    for name in ('vanilla','dcgan','cgan'):
        result['gan'][name]=train(name)
        save_json(ROOT/'results/task05_generation/metrics/stage34_results.json',result)
        gc.collect();torch.cuda.empty_cache()
    save_json(ROOT/'results/task05_generation/metrics/stage34_status.json',{'status':'complete','gan_epochs_each':30})
    print('STAGES 03 + 04 COMPLETE',flush=True)

if __name__=='__main__':
    try:main()
    except Exception:
        save_json(ROOT/'results/task05_generation/metrics/stage34_failure.json',{'traceback':traceback.format_exc()})
        raise
