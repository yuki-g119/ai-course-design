"""命令行训练入口：固定验证划分，按Macro-F1保存最优模型。"""
import argparse,json,random,time
from pathlib import Path
import numpy as np
import torch
import yaml
from sklearn.metrics import accuracy_score,f1_score
from torch.utils.data import DataLoader
from .data import collect,split,PartsDataset
from .models import build,head_parameters
ROOT=Path(__file__).resolve().parents[2]
def save(path,obj): path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
def evaluate(model,loader):
    model.eval(); ys=[]; ps=[]
    with torch.no_grad():
        for x,y,_ in loader:
            ps.extend(model(x.cuda()).argmax(1).cpu().tolist()); ys.extend(y.tolist())
    return {'accuracy':accuracy_score(ys,ps),'macro_f1':f1_score(ys,ps,labels=list(range(14)),average='macro',zero_division=0)}
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--config',default='configs/task01_classification/experiment.yaml'); ap.add_argument('--only'); args=ap.parse_args()
    cfg=yaml.safe_load((ROOT/args.config).read_text(encoding='utf-8'))
    paths=yaml.safe_load((ROOT/'configs/paths.local.yaml').read_text(encoding='utf-8'))
    samples,test=collect(Path(paths['legacy_parts_root'])); tr,va=split(samples,cfg['seed'])
    out=ROOT/'runs/task01'; out.mkdir(parents=True,exist_ok=True)
    partition={'train':[samples[i][0] for i in tr],'validation':[samples[i][0] for i in va],'test':[str(p) for p in test],'counts':np.bincount([y for _,y in samples]).tolist()}
    split_path=out/'split.json'
    if split_path.exists() and json.loads(split_path.read_text(encoding='utf-8'))!=partition:
        raise ValueError('划分与已保存协议不一致，拒绝覆盖。')
    save(split_path,partition)
    torch.set_num_threads(4)
    for exp in cfg['experiments']:
        if args.only and exp['id']!=args.only: continue
        dest=out/exp['id']; dest.mkdir(exist_ok=True)
        if (dest/'summary.json').exists():
            old=json.loads((dest/'config.json').read_text(encoding='utf-8'))
            # 配置改变时禁止把旧结果误认为新实验；新实验使用新ID。
            if old['experiment']!=exp or any(old['cfg'][k]!=cfg[k] for k in ['seed','epochs','batch_size','learning_rate','weight_decay']):
                raise ValueError(f"{exp['id']}已有不同配置的结果，请使用新实验ID")
            print('skip completed',exp['id'],flush=True); continue
        seed=cfg['seed']; random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark=False
        train=DataLoader(PartsDataset([samples[i] for i in tr],exp['augment'],exp.get('padding',False)),batch_size=cfg['batch_size'],shuffle=True,num_workers=0)
        val=DataLoader(PartsDataset([samples[i] for i in va],padding=exp.get('padding',False)),batch_size=cfg['batch_size'],num_workers=0)
        model=build(exp['model']).cuda(); torch.cuda.reset_peak_memory_stats()
        counts=np.bincount([samples[i][1] for i in tr],minlength=14)
        weight=torch.tensor(len(tr)/(14*counts),dtype=torch.float32,device='cuda') if exp['weighted'] else None
        lossfn=torch.nn.CrossEntropyLoss(weight=weight,label_smoothing=exp.get('label_smoothing',0.0))
        head=head_parameters(model,exp['model']); head_ids={id(p) for p in head}
        groups=[{'params':[p for p in model.parameters() if id(p) not in head_ids],'lr':exp.get('backbone_lr',cfg['learning_rate'])}, {'params':head,'lr':exp.get('head_lr',cfg['learning_rate'])}]
        opt=torch.optim.AdamW(groups,weight_decay=exp.get('weight_decay',cfg['weight_decay']))
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg['epochs'])
        warmup=exp.get('warmup_epochs',0)
        if warmup:
            if not 0<warmup<cfg['epochs']: raise ValueError('warmup需小于总轮数')
            scheduler=torch.optim.lr_scheduler.SequentialLR(opt,[torch.optim.lr_scheduler.LinearLR(opt,start_factor=.1,total_iters=warmup),torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg['epochs']-warmup)],milestones=[warmup])
        scaler=torch.amp.GradScaler('cuda'); history=[]; best=-1; start=time.perf_counter()
        save(dest/'config.json',dict(cfg=cfg,experiment=exp))
        for epoch in range(1,cfg['epochs']+1):
            model.train(); total=0
            for x,y,_ in train:
                x,y=x.cuda(),y.cuda(); opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16): loss=lossfn(model(x),y)
                scaler.scale(loss).backward()
                if exp.get('clip_grad_norm'):
                    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(),exp['clip_grad_norm'])
                scaler.step(opt); scaler.update(); total+=loss.item()*len(y)
            scheduler.step(); metrics=evaluate(model,val)
            row=dict(epoch=epoch,train_loss=total/len(tr),**metrics); history.append(row)
            print(exp['id'],row,flush=True)
            if metrics['macro_f1']>best:
                best=metrics['macro_f1']; torch.save(model.state_dict(),dest/'best.pth'); best_epoch=epoch
            save(dest/'history.json',history)
        save(dest/'summary.json',{'best_epoch':best_epoch,'validation_macro_f1':best,'seconds':time.perf_counter()-start,'parameters':sum(p.numel() for p in model.parameters()),'peak_memory_mb':torch.cuda.max_memory_allocated()/2**20})
        del model,opt; torch.cuda.empty_cache()
if __name__=='__main__': main()
