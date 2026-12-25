"""Fixed-class interpolation and training-image nearest neighbours."""
import argparse
import torch
from .common import ROOT,device,seed_all,save_json
from .models import build
from .plots import grid
from .data import datasets

def interpolate(z1,z2,steps=10):
    t=torch.linspace(0,1,steps,device=z1.device).view(-1,1)
    return (1-t)*z1+t*z2
def run(name,smoke=False,output=None):
    seed_all(920);dev=device();stage='smoke' if smoke else 'formal';g,_=build(name)
    state=torch.load(ROOT/f'runs/task05/{stage}/{name}/checkpoint.pt',map_location=dev,weights_only=False);g.load_state_dict(state['generator']);g.to(dev).eval()
    output=output or ROOT/f'results/task05_generation/{stage}/{name}';xs=[]
    with torch.inference_mode():
        for label in range(10):
            z=interpolate(torch.randn(1,100,device=dev),torch.randn(1,100,device=dev));xs.append(g(z,torch.full((10,),label,device=dev)))
    check=grid(torch.cat(xs),output/'interpolation.png');train,_=datasets();sample=xs[0][:2].detach().cpu().flatten(1);best=torch.full((2,),float('inf'));indices=torch.zeros(2,dtype=torch.long)
    limit=min(256,len(train)) if smoke else len(train)
    for start in range(0,limit,256):
        real=torch.stack([train[i][0] for i in range(start,min(start+256,limit))]).flatten(1)
        distances=torch.cdist(sample,real);v,k=distances.min(1);better=v<best;indices[better]=k[better]+start;best[better]=v[better]
    pairs=torch.stack([image for i in range(2) for image in [sample[i].view(1,28,28),train[int(indices[i])][0]]])
    grid(pairs,output/'nearest_train.png',nrow=2)
    save_json(output/'latent_checks.json',{'smoke':smoke,'interpolation':check,'nearest_search_train_count':limit,'nearest_source_indices':[train.indices[int(i)] for i in indices],
        'pixel_l2':best.tolist(),'limitation':'interpolation shows local continuity, not proof against memorization; smoke nearest search is partial'})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',default='dcgan');p.add_argument('--smoke-test',action='store_true');a=p.parse_args();run(a.model,a.smoke_test)
