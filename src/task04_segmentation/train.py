"""阶段三监督核心训练：冻结数据、独立初始化、只按验证mIoU选模。"""
import argparse,gc,json,math,random,time,traceback
from pathlib import Path
import numpy as np
import torch,yaml
from torch.utils.data import DataLoader
from .common import ROOT,settings,sha,save,read_mask,map_labels
from .dataset import StanfordBackground,restore_logits
from .models import build
from .losses import segmentation_loss
from .metrics import summarize

def collate(samples):
    return torch.stack([s[0] for s in samples]),torch.stack([s[1] for s in samples]),[s[2] for s in samples],[s[3] for s in samples]

def make_cache(role,cfg):
    """仅缓存训练/验证；原始文件在读取时核验哈希，避免每轮重复TXT解析。"""
    if role not in ['train','validation']:raise ValueError('正式核心训练禁止读取测试集合')
    dataset=StanfordBackground(role,tuple(cfg['size_wh']),cfg['preprocessing'])
    cache=[];targets={}
    for i in range(len(dataset)):
        sample=dataset[i];cache.append(sample)
        if role=='validation':targets[sample[3]]=map_labels(read_mask(dataset.paths['dataset_root']/dataset.records[sample[3]]['mask']))
    return cache,targets

def validate(model,loader,targets):
    """FP32在原图坐标累计混淆矩阵，255从损失和指标中排除。"""
    model.eval();matrix=torch.zeros(8,8,dtype=torch.int64,device='cuda')
    with torch.inference_mode():
        for x,_,metas,ids in loader:
            logits=model(x.cuda(non_blocking=True))
            if not torch.isfinite(logits).all():raise ValueError('验证logits出现NaN/Inf')
            for i,(meta,key) in enumerate(zip(metas,ids)):
                predicted=restore_logits(logits[i:i+1],meta).argmax(1)[0]
                truth=torch.as_tensor(targets[key].astype(np.int64),device='cuda');valid=truth!=255
                matrix+=torch.bincount(truth[valid]*8+predicted[valid],minlength=64).reshape(8,8)
    counts=matrix.cpu().numpy();return {**summarize(counts),'confusion_matrix':counts.tolist()}

def train_one(experiment,cfg,paths,cache,validation,targets):
    name=experiment['id'];directory=paths['runs_root']/'core'/name;directory.mkdir(parents=True,exist_ok=True)
    output=paths['results_root']/'stage03';metric_path=output/f'{name}.json'
    snapshot={'training':cfg,'experiment':experiment,'mapping_sha256':sha(paths['results_root']/'audit/classes_frozen.json'),
              'split_sha256':sha(paths['results_root']/'splits/split.json'),
              'encoder_sha256':sha(Path(torch.hub.get_dir())/'checkpoints/resnet34-b627a593.pth'),
              'initialization':'original ImageNet ResNet34 encoder + new decoder; never probe weights',
              'validation':'72 internal validation images, original coordinates, FP32','selection':'strictly improving validation mIoU'}
    if (directory/'config.json').exists() and json.loads((directory/'config.json').read_text(encoding='utf8'))!=snapshot:raise ValueError('已有实验配置不同，拒绝覆盖')
    if metric_path.exists():print(name,'already complete',flush=True);return
    save(directory/'config.json',snapshot)
    random.seed(cfg['seed']);np.random.seed(cfg['seed']);torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed'])
    torch.backends.cudnn.benchmark=False
    model=build(experiment['architecture'],True).cuda()
    encoder=list(model.encoder.parameters());encoder_ids={id(p) for p in encoder}
    decoder=[p for p in model.parameters() if id(p) not in encoder_ids]
    optimizer=torch.optim.AdamW([{'params':encoder,'lr':cfg['encoder_lr']},{'params':decoder,'lr':cfg['decoder_lr']}],weight_decay=cfg['weight_decay'],fused=True)
    generator=torch.Generator().manual_seed(cfg['seed'])
    loader=DataLoader(cache,batch_size=cfg['micro_batch'],shuffle=True,generator=generator,collate_fn=collate,num_workers=0,pin_memory=True,drop_last=False)
    val_loader=DataLoader(validation,batch_size=cfg['validation_batch'],collate_fn=collate,num_workers=0,pin_memory=True)
    total_steps=len(loader)*cfg['epochs']
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda step:max(0.,1-step/total_steps)**cfg['poly_power'])
    start_epoch=0;history=[];best=-1.;best_epoch=0;elapsed=0.;previous_allocated=0.;previous_reserved=0.
    resume=directory/'resume.pt'
    if resume.exists():
        state=torch.load(resume,map_location='cpu',weights_only=False)
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler'])
        start_epoch=state['epoch'];history=state['history'];best=state['best'];best_epoch=state['best_epoch'];elapsed=state['elapsed']
        previous_allocated=state['allocated_mib'];previous_reserved=state['reserved_mib']
        generator.set_state(state['generator']);torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state_all(state['cuda_rng'])
        random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng'])
        for parameter,values in optimizer.state.items():
            if torch.is_tensor(values.get('step')):values['step']=values['step'].to(parameter.device)
        del state;print(name,'resuming completed epoch',start_epoch,flush=True)
    # 最后一轮断点已写入、汇总尚未写入时，也应能直接恢复生成最终记录。
    allocated,reserved=previous_allocated,previous_reserved
    gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();started=time.perf_counter()
    for epoch in range(start_epoch,cfg['epochs']):
        model.train();loss_total=torch.zeros((),device='cuda');seen=0;epoch_start=time.perf_counter()
        augment_rng=torch.Generator().manual_seed(cfg['seed']+epoch)
        for x,y,_,_ in loader:
            x=x.cuda(non_blocking=True);y=y.cuda(non_blocking=True)
            flips=(torch.rand(len(x),generator=augment_rng)<cfg['horizontal_flip_probability']).cuda()
            x=torch.where(flips[:,None,None,None],x.flip(-1),x);y=torch.where(flips[:,None,None],y.flip(-1),y)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(x);loss=segmentation_loss(logits,y,experiment['dice_weight'])
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['max_grad_norm'],error_if_nonfinite=True)
            optimizer.step();scheduler.step();loss_total+=loss.detach()*len(x);seen+=len(x)
        if seen!=500 or not torch.isfinite(loss_total):raise ValueError('训练样本数错误或损失非有限')
        torch.cuda.synchronize();training_seconds=time.perf_counter()-epoch_start
        del x,y,logits,loss;torch.cuda.empty_cache()
        validation_start=time.perf_counter();scores=validate(model,val_loader,targets)
        torch.cuda.synchronize();validation_seconds=time.perf_counter()-validation_start
        if scores['miou'] is None or not math.isfinite(scores['miou']):raise ValueError('验证mIoU不可用')
        record={'epoch':epoch+1,'train_loss':loss_total.item()/seen,'validation':scores,
                'training_seconds':training_seconds,'validation_seconds':validation_seconds,
                'learning_rates':[g['lr'] for g in optimizer.param_groups]}
        history.append(record)
        if scores['miou']>best:
            best=scores['miou'];best_epoch=epoch+1
            torch.save({'model':model.state_dict(),'epoch':best_epoch,'validation':scores,'config':snapshot},directory/'best.tmp')
            (directory/'best.tmp').replace(directory/'best.pt')
        allocated=max(previous_allocated,torch.cuda.max_memory_allocated()/2**20);reserved=max(previous_reserved,torch.cuda.max_memory_reserved()/2**20)
        save(directory/'history.json',history)
        progress={'experiment':name,'epoch':epoch+1,'epochs':cfg['epochs'],'best_epoch':best_epoch,'best_miou':best,
                  'last_validation':scores,'allocated_mib':allocated,'reserved_mib':reserved,'elapsed_seconds':elapsed+time.perf_counter()-started}
        save(directory/'progress.json',progress);print(name,json.dumps(progress),flush=True)
        state={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),
               'epoch':epoch+1,'history':history,'best':best,'best_epoch':best_epoch,'elapsed':elapsed+time.perf_counter()-started,
               'allocated_mib':allocated,'reserved_mib':reserved,'generator':generator.get_state(),
               'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),'python_rng':random.getstate(),'numpy_rng':np.random.get_state()}
        torch.save(state,directory/'resume.tmp');(directory/'resume.tmp').replace(resume);del state
        torch.cuda.empty_cache()
    save(metric_path,{'experiment':name,'configuration':snapshot,'actual_epochs':len(history),'best_epoch':best_epoch,
                     'best_validation':history[best_epoch-1]['validation'],'best_checkpoint':str(directory/'best.pt'),
                     'seconds':elapsed+time.perf_counter()-started,'peak_allocated_mib':allocated,'peak_reserved_mib':reserved,
                     'timing_scope':'training + validation + checkpoint I/O; excludes data caching and initial model load',
                     'history':history,'test_evaluated':False})
    print('COMPLETE',name,flush=True)
    del model,optimizer,scheduler,encoder,decoder;gc.collect();torch.cuda.empty_cache()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--only',choices=['U1','D1','U2','D2']);args=parser.parse_args()
    torch.set_num_threads(4)
    if not torch.cuda.is_bf16_supported():raise RuntimeError('BF16硬件支持不足')
    _,paths=settings();cfg=yaml.safe_load((ROOT/'configs/task04_segmentation/core.yaml').read_text(encoding='utf8'))
    cache,_=make_cache('train',cfg);validation,targets=make_cache('validation',cfg)
    if len(cache)!=500 or len(validation)!=72:raise ValueError('冻结划分数量不符')
    for experiment in cfg['experiments']:
        if args.only and experiment['id']!=args.only:continue
        try:train_one(experiment,cfg,paths,cache,validation,targets)
        except Exception:
            save(paths['runs_root']/f"core/{experiment['id']}/failure.json",{'traceback':traceback.format_exc(),'time':time.time()})
            raise
if __name__=='__main__':main()
