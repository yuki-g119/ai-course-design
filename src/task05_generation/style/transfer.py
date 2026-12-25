"""Frozen VGG, cached targets, only pixels optimized; smoke has five steps."""
import argparse,gc,time
from pathlib import Path
import torch
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor
from torchvision.utils import save_image
from .vgg import VGGFeatures
from .losses import gram,terms,gradient_stats
from ..common import ROOT,paths,config,seed_all,device,save_json,atomic_checkpoint,digest,reset_memory,memory
from ..checks import images,readable_image

def load_image(path,long_edge):
    with Image.open(path) as im:
        im=im.convert('RGB');w,h=im.size;size=(round(w*long_edge/max(w,h)),round(h*long_edge/max(w,h)))
        im=im.resize(size,Image.Resampling.LANCZOS)
        return pil_to_tensor(im).float().unsqueeze(0)/255
def run(pair_id,smoke=False,overrides=None,run_name=None):
    cfg={**config('style.yaml'),**(overrides or {})};s=config('smoke.yaml');seed_all(cfg['seed']);dev=device()
    pair=next(p for p in paths()['style_pairs'] if p['id']==pair_id)
    assert digest(pair['content'])==pair['content_sha256'] and digest(pair['style'])==pair['style_sha256']
    long_edge=s['style_long_edge'] if smoke else cfg['long_edge'];steps=s['style_steps'] if smoke else cfg['steps']
    cfg={**cfg,'long_edge':long_edge,'steps':steps,'smoke':smoke}
    content=load_image(pair['content'],long_edge).to(dev);style=load_image(pair['style'],long_edge).to(dev)
    requested=set(cfg['style_layers'])|{cfg['content_layer']};model=VGGFeatures(requested).to(dev)
    with torch.no_grad():
        content_target=model(content)[cfg['content_layer']].detach().clone();style_features=model(style)
        style_targets={n:gram(style_features[n]).detach().clone() for n in cfg['style_layers']}
    del style_features
    assert all(not p.requires_grad for p in model.parameters()) and not content_target.requires_grad
    generated=content.detach().clone().requires_grad_(True);optimizer=torch.optim.Adam([generated],lr=cfg['learning_rate'])
    weights={'content':cfg['content_weight'],'style':cfg['style_weight'],'tv':cfg['tv_weight']};history=[];gradients=[]
    stage='smoke' if smoke else 'formal';name=run_name or pair_id;out=ROOT/f'results/task05_generation/{stage}/style/{name}';out.mkdir(parents=True,exist_ok=True)
    runroot=ROOT/f'runs/task05/{stage}/style/{name}';reset_memory();start=time.perf_counter()
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True);features=model(generated);losses=terms(features,content_target,style_targets,generated,cfg['content_layer'],cfg['style_layers'])
        if step in [0,1,steps-1]:gradients.append({'step_before_update':step,**gradient_stats(losses,generated,weights)})
        total=sum(weights[n]*value for n,value in losses.items())
        if not torch.isfinite(total):raise ValueError('Nonfinite NST loss')
        total.backward()
        if generated.grad is None or not torch.isfinite(generated.grad).all():raise ValueError('Missing/nonfinite pixel gradients')
        if any(p.grad is not None for p in model.parameters()):raise ValueError('VGG weights received gradients')
        optimizer.step()
        with torch.no_grad():generated.clamp_(0,1)
        history.append({'step':step+1,**{n:float(v.detach()) for n,v in losses.items()},'weighted_content':float(losses['content'].detach())*weights['content'],
                        'weighted_style':float(losses['style'].detach())*weights['style'],'weighted_tv':float(losses['tv'].detach())*weights['tv'],'total':float(total.detach())})
    check=images(generated,0,1);save_image(generated.detach().cpu()[0],out/'result.png');check['saved']=readable_image(out/'result.png')
    save_image(content.cpu()[0],out/'content.png');save_image(style.cpu()[0],out/'style.png')
    with torch.no_grad():responses=model(generated)
    for layer in sorted(requested):save_image(responses[layer][0,:8].cpu().unsqueeze(1),out/f'features_{layer}.png',nrow=4,normalize=True,scale_each=True)
    with torch.no_grad():
        for source,image in [('content',content),('style',style)]:
            for layer,response in model(image).items():
                save_image(response[0,:8].cpu().unsqueeze(1),out/f'{source}_features_{layer}.png',nrow=4,normalize=True,scale_each=True)
    atomic_checkpoint(runroot/'checkpoint.pt',{'image':generated.detach().cpu(),'optimizer':optimizer.state_dict(),'config':cfg,'steps':steps,'smoke':smoke,'pair':pair})
    state=torch.load(runroot/'checkpoint.pt',map_location='cpu',weights_only=False);torch.testing.assert_close(state['image'],generated.detach().cpu(),atol=0,rtol=0)
    result={'smoke':smoke,'purpose':'engineering_only_not_style_quality_conclusion' if smoke else 'style_experiment','pair':pair,'config':cfg,'steps':steps,
            'content_shape':list(content.shape),'style_shape':list(style.shape),'layer_mapping':{n:model.mapping[n] for n in sorted(requested)},
            'cached_targets_no_grad':True,'vgg_frozen':True,'pixel_gradient_finite':True,'checkpoint_reload':True,'history':history,'gradient_checks':gradients,
            'image_checks':check,'seconds':time.perf_counter()-start,'memory':memory(),
            'gradient_note':'content-image initialization gives zero content gradient at step 0; raw/weighted magnitudes are local diagnostics, not quality scores',
            'feature_display':'first eight channels in index order; each normalized separately'}
    save_json(out/'results.json',result)
    from ..plots import style_losses
    style_losses(history,out/'losses.png')
    print('STYLE SMOKE' if smoke else 'STYLE',pair_id,'steps',steps,'memory',result['memory'],flush=True)
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pair',choices=['gear','animal'],required=True);p.add_argument('--smoke-test',action='store_true');a=p.parse_args();run(a.pair,a.smoke_test)
