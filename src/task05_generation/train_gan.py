"""GAN training entry; smoke runs are isolated and never quality evidence."""
import argparse,json,time
import torch
from torch import nn
from .common import ROOT,config,seed_all,device,save_json,atomic_checkpoint,rng_state,restore_rng,reset_memory,memory
from .data import loader,ResidentLoader
from .models import build
from .checks import finite_gradients
from .plots import grid,losses

def train(name,smoke=False,resume=False,epochs_override=None,max_batches_override=None,overrides=None):
    cfg={**config('gan.yaml'),**(overrides or {})};s=config('smoke.yaml');seed_all(cfg['seed']);dev=device()
    batch_size=s['batch_size'] if smoke else cfg['batch_size'];epochs=epochs_override or (s['epochs'] if smoke else cfg['epochs'])
    max_batches=max_batches_override or (s['max_batches'] if smoke else None)
    cfg={**cfg,'batch_size':batch_size,'epochs':epochs,'max_batches_per_epoch':max_batches,'smoke':smoke}
    if name=='cgan_mismatch':
        assert cfg.get('real_target',1.)==1. and dev.type=='cuda'
        cfg.update(real_target=1.,fake_weight=.5,mismatch_weight=.5,offset_seed_base=172026)
    run=ROOT/'runs/task05'/('smoke' if smoke else 'formal')/name;run.mkdir(parents=True,exist_ok=True)
    out=ROOT/'results/task05_generation'/('smoke' if smoke else 'formal')/name;out.mkdir(parents=True,exist_ok=True)
    dl,_,generator=loader(batch_size,cfg['seed'],smoke);g,d=build(name,cfg['z_dim']);g.to(dev);d.to(dev)
    if not smoke:dl=ResidentLoader(dl.dataset,batch_size,dev,True,generator)
    og=torch.optim.Adam(g.parameters(),lr=cfg['learning_rate'],betas=tuple(cfg['betas']));od=torch.optim.Adam(d.parameters(),lr=cfg['learning_rate'],betas=tuple(cfg['betas']))
    fixed_z=torch.randn(100,cfg['z_dim'],generator=torch.Generator().manual_seed(2026)).to(dev);fixed_y=torch.arange(10,device=dev).repeat_interleave(10)
    criterion=nn.BCEWithLogitsLoss();history=[];start_epoch=0;total_steps=0;restored=False;reload_delta=None
    path=run/'checkpoint.pt'
    if path.exists() and not resume and not smoke:raise FileExistsError('Refusing to overwrite a formal checkpoint')
    save_json(run/'config.json',cfg)
    if resume:
        checkpoint=torch.load(path,map_location='cpu',weights_only=False)
        assert checkpoint['model']==name and checkpoint['smoke']==smoke
        g.load_state_dict(checkpoint['generator']);d.load_state_dict(checkpoint['discriminator']);og.load_state_dict(checkpoint['optimizer_g']);od.load_state_dict(checkpoint['optimizer_d'])
        fixed_z=checkpoint['fixed_z'].to(dev);fixed_y=checkpoint['fixed_y'].to(dev);history=checkpoint['history'];start_epoch=checkpoint['epoch'];total_steps=checkpoint['steps']
        generator.set_state(checkpoint['loader_rng']);restore_rng(checkpoint['rng']);g.eval()
        with torch.no_grad():actual=g(fixed_z,fixed_y).cpu()
        reload_delta=float((actual-checkpoint['fixed_output']).abs().max());torch.testing.assert_close(actual,checkpoint['fixed_output'],atol=1e-6,rtol=1e-6)
        restored=bool(og.state) and bool(od.state);del checkpoint
    else:
        g.eval()
        with torch.no_grad():grid(g(fixed_z,fixed_y),out/'epoch_000.png')
    reset_memory();start=time.perf_counter();epoch_checks=[]
    for epoch in range(start_epoch,epochs):
        epoch_start=time.perf_counter();g.train();d.train();stats=torch.zeros(8,device=dev);count=0;samples=0
        # 独立随机流，仅用于错配标签；按轮次设种子，断点续训时不改变噪声序列。
        if name=='cgan_mismatch':
            offsets=torch.Generator(device=dev).manual_seed(cfg['offset_seed_base']+epoch)
        for real,y in dl:
            real,y=real.to(dev),y.to(dev);z=torch.randn(len(real),cfg['z_dim'],device=dev)
            fake=g(z,y);od.zero_grad(set_to_none=True)
            real_logits=d(real,y);fake_logits=d(fake.detach(),y)
            positive=criterion(real_logits,torch.full_like(real_logits,cfg.get('real_target',1.)))
            negative=criterion(fake_logits,torch.zeros_like(fake_logits))
            if name=='cgan_mismatch':
                # 模十加 1..9 保证每张真图的错配条件都与真值不同。
                wrong=(y+torch.randint(1,10,y.shape,device=dev,generator=offsets))%10
                mismatch=d(real,wrong)
                negative=cfg['fake_weight']*negative+cfg['mismatch_weight']*criterion(mismatch,torch.zeros_like(mismatch))
            d_loss=positive+negative
            if not torch.isfinite(d_loss):raise ValueError('Nonfinite discriminator loss')
            d_loss.backward();finite_gradients(d);od.step();od.zero_grad(set_to_none=True)
            for p in d.parameters():p.requires_grad_(False)
            d.eval();og.zero_grad(set_to_none=True);logits=d(fake,y);g_loss=criterion(logits,torch.ones_like(logits))
            if not torch.isfinite(g_loss):raise ValueError('Nonfinite generator loss')
            g_loss.backward();finite_gradients(g);og.step()
            for p in d.parameters():p.requires_grad_(True)
            d.train()
            with torch.no_grad():
                pr=real_logits.sigmoid();pf=fake_logits.sigmoid();pg=logits.sigmoid();n=len(real)
                stats+=torch.stack([d_loss.detach()*n,g_loss.detach()*n,pr.sum(),pr.square().sum(),pf.sum(),pf.square().sum(),pg.sum(),pg.square().sum()])
            count+=1;total_steps+=1;samples+=n
            if max_batches and count>=max_batches:break
        v=(stats/samples).cpu().tolist()
        record={'epoch':epoch+1,'d_loss':v[0],'g_loss':v[1],'batches':count,'samples':samples,'training_seconds':time.perf_counter()-epoch_start}
        for label,i in [('real_d_train',2),('fake_d_train',4),('fake_g_d_eval',6)]:
            record[label+'_mean']=v[i];record[label+'_std']=max(0,v[i+1]-v[i]**2)**.5
        history.append(record)
        g.eval()
        with torch.no_grad():fixed_output=g(fixed_z,fixed_y).detach().cpu()
        epoch_checks.append(grid(fixed_output,out/f'epoch_{epoch+1:03d}.png'))
        atomic_checkpoint(path,{'model':name,'smoke':smoke,'config':cfg,'epoch':epoch+1,'steps':total_steps,'generator':g.state_dict(),'discriminator':d.state_dict(),
            'optimizer_g':og.state_dict(),'optimizer_d':od.state_dict(),'fixed_z':fixed_z.cpu(),'fixed_y':fixed_y.cpu(),'fixed_output':fixed_output,
            'history':history,'loader_rng':generator.get_state(),'rng':rng_state()})
        save_json(out/'history.json',history)
        print(name,'epoch',epoch+1,'/',epochs,'loss D/G',record['d_loss'],record['g_loss'],'seconds',record['training_seconds'],flush=True)
    losses(history,out/'losses.png')
    result={'model':name,'smoke':smoke,'purpose':'engineering_only' if smoke else 'formal_training','device':str(dev),'history':history,
        'steps':total_steps,'optimizer_restored':restored,'reload_max_abs_delta':reload_delta,'image_checks':epoch_checks,
        'seconds':time.perf_counter()-start,'memory':memory(),'g_parameters':sum(p.numel() for p in g.parameters()),'d_parameters':sum(p.numel() for p in d.parameters()),
        'protocol':'FP32; D:G=1:1; D BN statistics update only in discriminator step; last epoch prespecified'}
    result['config']=cfg;result['timing_boundary']='training epochs plus epoch images/checkpoint/history writes; excludes model/data preparation and final plot'
    save_json(out/('resume_results.json' if resume else 'results.json'),result);print(name,json.dumps(result),flush=True)
    return result
def main():
    p=argparse.ArgumentParser();p.add_argument('--model',choices=['vanilla','dcgan','cgan'],required=True);p.add_argument('--smoke-test',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--epochs',type=int);a=p.parse_args();train(a.model,a.smoke_test,a.resume,a.epochs)
if __name__=='__main__':main()
