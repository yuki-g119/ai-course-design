"""Fixed channel selections, not visually cherry-picked responses."""
import argparse
import torch
from torch import nn
from torchvision.utils import save_image
from .common import ROOT,device,seed_all,save_json
from .models import build

def run(name='dcgan',smoke=False,output=None):
    seed_all();stage='smoke' if smoke else 'formal';dev=device();g,d=build(name);state=torch.load(ROOT/f'runs/task05/{stage}/{name}/checkpoint.pt',map_location=dev,weights_only=False);g.load_state_dict(state['generator']);d.load_state_dict(state['discriminator']);g.to(dev).eval();d.to(dev).eval()
    first=next(m for m in d.modules() if isinstance(m,nn.Conv2d));capture=[]
    handle=first.register_forward_hook(lambda m,args,output:capture.append(output.detach().cpu()))
    with torch.inference_mode():x=g(torch.randn(1,100,device=dev),torch.zeros(1,dtype=torch.long,device=dev));d(x,torch.zeros(1,dtype=torch.long,device=dev))
    handle.remove();out=output or ROOT/f'results/task05_generation/{stage}/{name}'
    save_image(first.weight[:16,:1].detach().cpu(),out/'discriminator_kernels.png',nrow=8,normalize=True,scale_each=True)
    save_image(capture[0][0,:16].unsqueeze(1),out/'discriminator_features.png',nrow=8,normalize=True,scale_each=True)
    save_json(out/'feature_selection.json',{'channels':'first 16 channels in fixed index order','display':'per-channel min/max normalization; not comparable absolute amplitudes','model':str(d)})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',default='dcgan');p.add_argument('--smoke-test',action='store_true');a=p.parse_args();run(a.model,a.smoke_test)
