"""冒烟与资源探测共用的受控训练器；不读取官方 test。"""
import json
import time
from pathlib import Path
import torch
from ultralytics import YOLO
from .splits import ROOT, OUT, dump, verify_source, sha

def run_case(name, model='yolov8n', imgsz=640, batch=16, workers=0,
             epochs=1, probe=False):
    verify_source()
    target = ROOT / ('results/task03_detection/probe' if probe else 'results/task03_detection/smoke')
    target.mkdir(parents=True, exist_ok=True)
    prior = target / f'{name}.json'
    if prior.exists():
        from datetime import datetime, timezone
        import shutil
        history = target / 'history'
        history.mkdir(exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        shutil.copyfile(prior, history / f'{name}_{stamp}.json')
    weights = ROOT / 'weights/task03_detection' / f'{model}.pt'
    weights.parent.mkdir(parents=True, exist_ok=True)
    if not weights.exists():
        from ultralytics.utils.downloads import attempt_download_asset
        import shutil
        downloaded = Path(attempt_download_asset(str(weights)))
        if downloaded.resolve() != weights.resolve():
            shutil.copyfile(downloaded, weights)
    net = YOLO(str(weights))
    # 派生配置显式删除 test，训练/验证管线没有最终评价入口。
    import yaml
    data = yaml.safe_load((OUT / 'frozen.yaml').read_text(encoding='utf-8'))
    data.pop('test', None)
    if probe:
        import random
        lines = (OUT / 'train.txt').read_text(encoding='utf-8').splitlines()
        # 固定随机抽取，避免字典序前 256 张集中在单一物种。
        lines = random.Random(2026).sample(lines, 256)
        subset = target / 'probe_train.txt'
        subset.write_text('\n'.join(lines) + '\n', encoding='utf-8')
        data['train'] = subset.as_posix()
    dataset = target / f'{name}_data.yaml'
    dataset.write_text(yaml.safe_dump(data, allow_unicode=True), encoding='utf-8')
    state = {'name': name, 'engineering_only': True, 'model': model, 'imgsz': imgsz,
             'batch': batch, 'workers': workers, 'nbs': 16, 'epochs': epochs,
             'loss_batches_checked': 0, 'train_epoch_seconds': [], 'status': 'running'}
    state['pretrained_weight_sha256'] = sha(weights)
    state['precision'] = 'FP16 autocast + GradScaler (AMP=True)'
    state['split_manifest_sha256'] = sha(ROOT / 'results/task03_detection/audit/frozen_manifest.json')
    epoch_start = [0.0]
    def start(t):
        assert t.args.optimizer == 'AdamW' and t.args.lr0 == 0.001
        assert type(t.optimizer).__name__ == 'AdamW'
        assert t.args.batch == batch, '框架静默改变了 batch'
        state['optimizer'] = type(t.optimizer).__name__
        state['initial_lr'] = [p.get('initial_lr', p['lr']) for p in t.optimizer.param_groups]
        state['amp_enabled'] = bool(t.amp)
        state['actual_loader_workers'] = t.train_loader.num_workers
        state['device'] = torch.cuda.get_device_name()
        state['device_total_mib'] = torch.cuda.get_device_properties(0).total_memory / 2**20
        state['torch_version'] = torch.__version__
        state['configuration'] = vars(t.args).copy()
        state['scaler_initial_scale'] = float(t.scaler.get_scale())
        assert t.amp, 'AMP 未实际启用'
        torch.cuda.reset_peak_memory_stats()
    def epoch_begin(t):
        torch.cuda.synchronize()
        epoch_start[0] = time.perf_counter()
    def batch_end(t):
        # 当前版本检测损失为字典；兼容旧版张量接口。
        values = t.loss_items.values() if isinstance(t.loss_items, dict) else [t.loss_items]
        assert all(torch.isfinite(torch.as_tensor(v)).all() for v in values), 'NaN/Inf loss'
        assert t.args.batch == batch, 'OOM 恢复修改了 batch'
        state['loss_batches_checked'] += 1
        state['actual_accumulate'] = int(t.accumulate)
        state['effective_batch_at_last_step'] = batch * int(t.accumulate)
        state['scaler_final_scale'] = float(t.scaler.get_scale())
    def epoch_end(t):
        torch.cuda.synchronize()
        state['train_epoch_seconds'].append(time.perf_counter() - epoch_start[0])
        state['peak_allocated_mib'] = torch.cuda.max_memory_allocated() / 2**20
        state['peak_reserved_mib'] = torch.cuda.max_memory_reserved() / 2**20
    for event, callback in [('on_train_start', start), ('on_train_epoch_start', epoch_begin),
                            ('on_train_batch_end', batch_end), ('on_train_epoch_end', epoch_end)]:
        net.add_callback(event, callback)
    started = time.perf_counter()
    try:
        result = net.train(data=str(dataset), epochs=epochs, imgsz=imgsz, batch=batch,
                           workers=workers, device=0, amp=True, optimizer='AdamW', lr0=0.001,
                           weight_decay=0.0005, nbs=16, warmup_epochs=0 if probe else 1,
                           seed=2026, deterministic=True, close_mosaic=0, cache=False,
                           project=str(ROOT / 'runs/task03' / ('probe' if probe else 'smoke')),
                           name=name, exist_ok=False, plots=False, save=not probe,
                           val=not probe, verbose=False)
        state['metrics'] = {k: float(v) for k, v in result.results_dict.items()}
        state['per_class'] = [{'class_id': int(c), 'ap50': float(result.box.ap50[i]),
                               'ap50_95': float(result.box.ap[i]),
                               'precision': float(result.box.p[i]), 'recall': float(result.box.r[i])}
                              for i, c in enumerate(result.box.ap_class_index)]
        state['status'] = 'passed'
        n = 256 if probe else 1017
        state['images_per_second'] = n / sum(state['train_epoch_seconds']) * epochs
        state['steady_images_per_second'] = n / state['train_epoch_seconds'][-1]
        state['estimated_steady_full_train_epoch_seconds'] = 1017 / state['steady_images_per_second']
        state['estimated_full_train_epoch_seconds'] = 1017 / state['images_per_second']
        state['timing_boundary'] = '训练 epoch 含 DataLoader/增强/前后向/优化器，不含验证；全量耗时为线性估计'
    except Exception as exc:
        state['status'] = 'failed'
        state['error'] = repr(exc)
        raise
    finally:
        state['total_wall_seconds'] = time.perf_counter() - started
        if 'peak_allocated_mib' not in state:
            state['peak_allocated_mib'] = torch.cuda.max_memory_allocated() / 2**20
            state['peak_reserved_mib'] = torch.cuda.max_memory_reserved() / 2**20
        verify_source()
        state['source_unchanged'] = True
        dump(target / f'{name}.json', state)
    return state
