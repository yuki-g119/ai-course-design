"""六组正式核心训练；只使用 meta-train 与固定 meta-val。

每次外更新后记录 loss/梯度范数，每 250 步验证及保存可恢复检查点。
已完成实验严格核验配置后跳过；异常保留当前 attempt 日志，不吞错。
"""
import argparse
import hashlib
import json
import os
import random
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
import torch
import torch.nn.functional as F
import yaml
from torch.func import functional_call
from .common import CONFIG, ROOT, RESULTS, read, sha
from .cache import DevelopmentCache
from .episodes import EpisodeSampler
from .models.protonet import ProtoNet
from .models.siamese import Siamese
from .models.maml import MAML
from .models.protonet_cosine import CosineProtoNet
from .safety import gpu_idle, GPUBusy

CLASSES = {'protonet': ProtoNet, 'siamese': Siamese, 'maml': MAML}
CLASSES.update(fomaml=MAML,protonet_cosine=CosineProtoNet,protonet_repeat=ProtoNet)
ORDER = [(a, s) for a in ['protonet', 'siamese', 'maml'] for s in [1, 3]]

def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temp, path)

def atomic_save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    torch.save(obj, temp)
    os.replace(temp, path)

def load_config(algorithm, shot):
    cfg = yaml.safe_load((CONFIG / f'{algorithm}.yaml').read_text(encoding='utf-8'))
    assert cfg['seed'] == (2027 if algorithm=='protonet_repeat' else 2026) and cfg['updates'] == 3000 and cfg['meta_batch'] == 4
    assert cfg['precision'] == 'fp32' and not cfg['amp'] and cfg['channels'] == 32
    assert cfg['lr'] == 0.001 and cfg['validate_every'] == 250 and cfg['val_episodes'] == 200
    cfg['shot'] = shot
    cfg['data_fingerprints'] = {str(p.relative_to(ROOT)): sha(p) for p in [
        CONFIG / 'protocol.yaml', CONFIG / 'splits/meta-train.json',
        CONFIG / 'splits/meta-val.json', RESULTS / 'episodes/meta-val_paired.json']}
    cfg['model_source_fingerprints'] = {p.name: sha(p) for p in sorted((Path(__file__).parent / 'models').glob('*.py'))}
    cfg['implementation_fingerprints'] = {p.name: sha(p) for p in [Path(__file__),Path(__file__).with_name('cache.py')]}
    if cfg['algorithm'] == 'maml':
        assert cfg['inner_steps'] == 5 and cfg['inner_lr'] == 0.4
        assert cfg['first_order'] == (algorithm=='fomaml')
    return cfg

def config_digest(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()

def evaluate(model, cache, cfg):
    """MAML 测试时仍需支持集梯度，但不构建二阶图或累积外梯度。

    标签 targets 只在 logits 产生后用于计分，不传入 adapt。
    """
    model.eval()
    values = []
    losses = []
    for prepared in cache.prepared_val[cfg['shot']]:
        support, labels, query, targets = cache.materialize(prepared)
        if cfg['algorithm'] == 'maml':
            with torch.enable_grad():
                params, buffers = model.adapt(support, labels, steps=cfg['inner_steps'],
                                               inner_lr=cfg['inner_lr'], first_order=True)
            with torch.no_grad():
                logits = functional_call(model, (params, buffers), (query,))
        else:
            with torch.no_grad():
                logits = model.logits(support, labels, query)
        assert torch.isfinite(logits).all(), '验证 logits 非有限'
        values.append(float((logits.argmax(1) == targets).float().mean()))
        if cfg['algorithm'] != 'siamese':
            losses.append(float(F.cross_entropy(logits, targets)))
    torch.cuda.synchronize()
    model.train()
    return {'query_accuracy': sum(values) / len(values), 'episode_accuracies': values,
            'query_ce': sum(losses) / len(losses) if losses else None, 'episodes': len(values)}

def loss_for_task(model, task, cfg):
    if cfg['algorithm'] == 'maml':
        return model.loss(*task, steps=cfg['inner_steps'], inner_lr=cfg['inner_lr'], first_order=cfg.get('first_order',False))
    return model.loss(*task)

def run_one(cache, algorithm, shot):
    cfg = load_config(algorithm, shot)
    fingerprint = config_digest(cfg)
    name = f'{algorithm}_{shot}shot_seed{cfg["seed"]}'
    output = RESULTS / 'metrics' / name
    run = ROOT / 'runs/task07' / name
    output.mkdir(parents=True, exist_ok=True)
    run.mkdir(parents=True, exist_ok=True)
    if (output / 'summary.json').exists():
        prior = read(output / 'summary.json')
        assert prior['config_digest'] == fingerprint, f'{name} 配置与已有记录不一致'
        if prior['status'] == 'completed':
            assert prior['updates_completed'] == 3000 and (run / 'best.pt').exists()
            print(f'SKIP completed {name}', flush=True)
            return prior
    torch.manual_seed(cfg['seed'])
    random.seed(cfg['seed'])
    model = CLASSES[algorithm](channels=cfg['channels']).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['lr'])
    sampler = EpisodeSampler('meta-train', cfg['train_episode_seed'])
    state = dict(status='running', run=name, config_digest=fingerprint, config=cfg,
                 updates_completed=0, best_accuracy=-1.0, best_step=None,
                 training_seconds=0.0, validation_seconds=0.0, wall_seconds=0.0,
                 peak_allocated_mib=0.0, peak_reserved_mib=0.0,
                 gradient_clipped_updates=0, max_preclip_grad_norm=0.0,
                 train_episodes_seen=0, train_query_images_seen=0, train_support_images_seen=0,
                 pair_batch_size=4*2*75*shot if algorithm=='siamese' else None,
                 training_pairs_seen=0 if algorithm=='siamese' else None,
                 val_history=[], segments=[], parameter_count=sum(p.numel() for p in model.parameters()),
                 timing_boundary='wall 包含验证/检查点；training 含采样、缓存取图、前后向、Adam与裁剪，不含验证；共用缓存初始化另计',
                 memory_boundary='PyTorch CUDA 峰值，包含共享内部数据张量缓存及模型/Adam/验证；非 nvidia-smi 整卡占用',
                 test_accessed=False, device=torch.cuda.get_device_name(), torch_version=torch.__version__)
    if (run / 'last.pt').exists():
        checkpoint = torch.load(run / 'last.pt', map_location='cpu', weights_only=False)
        assert checkpoint['config_digest'] == fingerprint
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        state = checkpoint['state']
        sampler.rng.setstate(checkpoint['sampler_rng'])
        torch.set_rng_state(checkpoint['torch_rng'])
        torch.cuda.set_rng_state_all(checkpoint['cuda_rng'])
        print(f'RESUME {name} from committed update {state["updates_completed"]}', flush=True)
    atomic_json(output / 'config.json', cfg)
    attempt = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    state['segments'].append(dict(attempt=attempt, resume_from_step=state['updates_completed'],
                                  note='此前未写入 last.pt 的尾部步骤保留在旧 attempt 日志，不计入恢复后的有效轨迹'))
    start = time.perf_counter()
    previous_wall = state['wall_seconds']
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    def refresh():
        state['wall_seconds'] = previous_wall + time.perf_counter() - start
        state['peak_allocated_mib'] = max(state['peak_allocated_mib'],torch.cuda.max_memory_allocated()/2**20)
        state['peak_reserved_mib'] = max(state['peak_reserved_mib'],torch.cuda.max_memory_reserved()/2**20)
    def save_checkpoint():
        refresh()
        atomic_save(run / 'last.pt', dict(config_digest=fingerprint, config=cfg, model=model.state_dict(),
                    optimizer=optimizer.state_dict(), state=state, sampler_rng=sampler.rng.getstate(),
                    torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all()))
    log = (output / f'train_{attempt}.jsonl').open('a', encoding='utf-8')
    try:
        for step in range(state['updates_completed']+1, cfg['updates']+1):
            torch.cuda.synchronize()
            begin = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            loss_total = 0.0
            for task_index in range(cfg['meta_batch']):
                episode_number = (step-1)*cfg['meta_batch']+task_index
                e = sampler.sample(episode_number)
                task = cache.materialize(cache.prepare(e, shot))
                loss = loss_for_task(model, task, cfg) / cfg['meta_batch']
                assert torch.isfinite(loss), f'{name} update {step} loss 非有限'
                loss.backward()
                loss_total += float(loss.detach())
            limit = cfg['gradient_clip_norm']
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), limit if limit else float('inf'),
                                                  error_if_nonfinite=True)
            norm_value = float(norm)
            assert all(p.grad is not None for p in model.parameters())
            optimizer.step()
            torch.cuda.synchronize()
            state['training_seconds'] += time.perf_counter()-begin
            state['updates_completed'] = step
            state['train_episodes_seen'] = step*4
            state['train_query_images_seen'] = step*4*75
            state['train_support_images_seen'] = step*4*5*shot
            if algorithm=='siamese':state['training_pairs_seen']=step*state['pair_batch_size']
            state['max_preclip_grad_norm']=max(state['max_preclip_grad_norm'],norm_value)
            state['gradient_clipped_updates'] += int(limit is not None and norm_value>limit)
            log.write(json.dumps(dict(step=step,loss=loss_total,preclip_grad_norm=norm_value,
                                      postclip_grad_norm=min(norm_value,limit) if limit else norm_value,
                                      gradient_clipped=bool(limit and norm_value>limit),
                                      episodes_seen=step*4,training_seconds=state['training_seconds']))+'\n')
            if step<=50 or step%25==0:
                log.flush()
                refresh()
                atomic_json(output / 'summary.json',state)
            if step<=5 or step%50==0:
                print(f'{name} step={step}/3000 loss={loss_total:.5f} grad={norm_value:.4f} '
                      f'train_s={state["training_seconds"]:.1f}',flush=True)
            if step%cfg['validate_every']==0:
                vb=time.perf_counter()
                result=evaluate(model,cache,cfg)
                state['validation_seconds']+=time.perf_counter()-vb
                result['step']=step
                state['val_history'].append(result)
                # 严格大于时替换；并列保留最早步数，不看最终测试集。
                if result['query_accuracy']>state['best_accuracy']:
                    state['best_accuracy']=result['query_accuracy'];state['best_step']=step
                    atomic_save(run/'best.pt',dict(model=model.state_dict(),config=cfg,
                                config_digest=fingerprint,step=step,meta_val=result))
                atomic_json(output/f'val_step{step:04d}.json',result)
                print(f'VALIDATION {name} step={step} acc={result["query_accuracy"]:.6f} '
                      f'best={state["best_accuracy"]:.6f}@{state["best_step"]}',flush=True)
                save_checkpoint()
                atomic_json(output/'summary.json',state)
        assert len(state['val_history'])==12 and state['train_episodes_seen']==12000
        state['status']='completed'
        state['model_checkpoint']=str((run/'best.pt').relative_to(ROOT))
        save_checkpoint()
        refresh()
        atomic_json(output/'summary.json',state)
        print(f'COMPLETED {name} best={state["best_accuracy"]:.6f}@{state["best_step"]} '
              f'wall_s={state["wall_seconds"]:.1f}',flush=True)
        return state
    except BaseException as exc:
        refresh()
        state.update(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',error=repr(exc))
        atomic_json(output/'summary.json',state)
        (output/f'failure_{attempt}.txt').write_text(traceback.format_exc(),encoding='utf-8')
        raise
    finally:
        log.flush();log.close()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--algorithm',choices=list(CLASSES))
    parser.add_argument('--shot',type=int,choices=[1,3])
    args=parser.parse_args()
    assert bool(args.algorithm)==bool(args.shot),'algorithm 与 shot 必须一起指定，均不指定则依序训练六组'
    idle,occupancy=gpu_idle()
    if not idle:
        atomic_json(RESULTS/'metrics/stage03_status.json',dict(status='deferred_gpu_busy',occupancy=occupancy))
        print('GPU 忙：本次未启动正式训练。',occupancy,flush=True)
        return
    assert torch.cuda.is_available()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    began=time.perf_counter()
    status=dict(status='loading_development_cache',initial_occupancy=occupancy,
                order=[list(x) for x in ORDER],test_accessed=False)
    atomic_json(RESULTS/'metrics/stage03_status.json',status)
    try:
        cache=DevelopmentCache('cuda')
    except GPUBusy as exc:
        status.update(status='deferred_gpu_busy',occupancy=exc.occupancy)
        atomic_json(RESULTS/'metrics/stage03_status.json',status)
        print('缓存准备后检测到 GPU 忙，本次未启动训练。',exc.occupancy,flush=True)
        return
    status['cache_setup_seconds']=time.perf_counter()-began
    status['cache_images']=len(cache.rows)
    status['cache_tensor_mib']=cache.images.numel()*cache.images.element_size()/2**20
    results=[]
    chosen=[(args.algorithm,args.shot)] if args.algorithm else ORDER
    for algorithm,shot in chosen:
        status.update(status='training',current_run=f'{algorithm}_{shot}shot_seed2026')
        atomic_json(RESULTS/'metrics/stage03_status.json',status)
        result=run_one(cache,algorithm,shot)
        results.append({k:result[k] for k in ['run','status','best_accuracy','best_step','wall_seconds',
            'training_seconds','validation_seconds','peak_allocated_mib','peak_reserved_mib',
            'train_episodes_seen','training_pairs_seen','train_query_images_seen','train_support_images_seen',
            'gradient_clipped_updates','max_preclip_grad_norm']})
        atomic_json(RESULTS/'metrics/core_results.json',results)
        torch.cuda.empty_cache()
    status.update(status='completed',completed_runs=len(results),stage_wall_seconds=time.perf_counter()-began)
    atomic_json(RESULTS/'metrics/stage03_status.json',status)

if __name__=='__main__':main()
