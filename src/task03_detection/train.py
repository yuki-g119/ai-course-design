"""四组冻结配置顺序训练。每组独立进程，已完成组校验后跳过，中断组恢复 last。"""
import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
import torch
import yaml
from ultralytics import YOLO
from ultralytics.models.yolo.detect.train import DetectionTrainer
from .splits import ROOT, OUT, AUDIT, dump, sha, verify_source

RESULT = ROOT / 'results/task03_detection/formal'
RUN = ROOT / 'runs/task03/formal'
ORDER = ['B0', 'B1', 'A1', 'R1']

def now():
    return datetime.now(timezone.utc).isoformat()

def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    dump(tmp, value)
    os.replace(tmp, path)

def protocol():
    """冻结配置、划分和原始预训练权重；重启时拒绝静默改变。"""
    verify_source()
    config_path = OUT / 'formal_proposal.yaml'
    cfg = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    assert cfg['common']['epochs'] == 100 and list(cfg['experiments']) == ORDER
    lock = {'configuration': cfg, 'configuration_sha256': sha(config_path),
            'manifest_sha256': sha(AUDIT / 'frozen_manifest.json'),
            'list_sha256': {s: sha(OUT / f'{s}.txt') for s in ['train', 'val', 'test']},
            'pretrained_sha256': {k: sha(ROOT / v['model']) for k, v in cfg['experiments'].items()},
            'checkpoint_selection': 'maximum val mAP@0.5:0.95; last epoch on exact tie',
            'test_access_during_training': False}
    path = RESULT / 'protocol_lock.json'
    if path.exists():
        assert json.loads(path.read_text(encoding='utf-8')) == lock, '冻结配置或输入文件已改变'
    else:
        atomic(path, lock)
    data = yaml.safe_load((OUT / 'frozen.yaml').read_text(encoding='utf-8'))
    data.pop('test')
    (RESULT / 'train_val_only.yaml').write_text(yaml.safe_dump(data, allow_unicode=True), encoding='utf-8')
    return cfg, lock

class StrictTrainer(DetectionTrainer):
    """以 val mAP50-95 显式选模；异常保留日志并停止，禁止自动改变 batch。"""
    def _build_train_pipeline(self):
        assert self.args.batch == 16, 'OOM 恢复试图改变冻结 batch，停止本组'
        return super()._build_train_pipeline()

    def validate(self):
        metrics = self.validator(self)
        metrics.pop('fitness', None)
        fitness = float(metrics['metrics/mAP50-95(B)'])
        assert torch.isfinite(torch.tensor(list(metrics.values()))).all(), '非有限验证指标'
        if self.best_fitness is None or fitness > self.best_fitness:
            self.best_fitness = fitness
        return metrics, fitness

    def _handle_nan_recovery(self, epoch):
        values = self.tloss.values() if isinstance(self.tloss, dict) else [self.tloss]
        if any(not torch.isfinite(torch.as_tensor(v)).all() for v in values):
            raise FloatingPointError(f'epoch {epoch + 1}: NaN/Inf，禁止静默恢复')
        return False

    def save_model(self):
        for module in [self.model, self.ema.ema]:
            if any(not torch.isfinite(v).all() for v in module.state_dict().values()
                   if isinstance(v, torch.Tensor) and v.is_floating_point()):
                raise FloatingPointError('权重出现 NaN/Inf，禁止静默修补检查点')
        return super().save_model()

def run_one(key):
    cfg, lock = protocol()
    folder = RESULT / key
    folder.mkdir(parents=True, exist_ok=True)
    state_file, history_file = folder / 'status.json', folder / 'epochs.jsonl'
    previous = json.loads(state_file.read_text(encoding='utf-8')) if state_file.exists() else {}
    best, last = RUN / key / 'weights/best.pt', RUN / key / 'weights/last.pt'
    if previous.get('status') == 'completed':
        assert best.exists() and sha(best) == previous['best_sha256']
        print(f'{key}: already completed, skipped', flush=True)
        return
    rows = [json.loads(s) for s in history_file.read_text(encoding='utf-8').splitlines()] if history_file.exists() else []
    # 已跑满但最终标记尚未来得及写入的中断，可以从完整逐轮记录完成交付。
    finished_epochs = {r['epoch'] for r in rows}
    resume = last.exists() and finished_epochs != set(range(1, 101))
    if resume:
        ckpt = torch.load(last, map_location='cpu', weights_only=False)
        assert ckpt['epoch'] >= 0 and ckpt.get('optimizer') is not None, 'last 无法恢复优化器状态'
        checkpoint_epoch = int(ckpt['epoch']) + 1
        # 异常区间的日志保留在 attempts；主历史仅保留已提交检查点的完整轮。
        if history_file.exists():
            archive = folder / 'attempts' / ('history_before_resume_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '.jsonl')
            archive.parent.mkdir(parents=True, exist_ok=True)
            archive.write_bytes(history_file.read_bytes())
        rows = [r for r in rows if r['epoch'] <= checkpoint_epoch]
        # 保存 checkpoint 后、回调落盘前断电时，以框架 CSV 补回完整轮的真实指标。
        import csv
        csv_path = RUN / key / 'results.csv'
        if csv_path.exists():
            existing = {r['epoch'] for r in rows}
            with csv_path.open(encoding='utf-8') as f:
                for entry in csv.DictReader(f):
                    entry = {k.strip(): v for k, v in entry.items()}
                    epoch = int(entry['epoch'])
                    if epoch <= checkpoint_epoch and epoch not in existing:
                        rows.append(dict(epoch=epoch,
                            losses={k: float(v) for k, v in entry.items() if k.startswith('train/')},
                            metrics={k: float(v) for k, v in entry.items() if k.startswith(('metrics/', 'val/'))},
                            learning_rates=[float(entry[f'lr/pg{i}']) for i in range(3)],
                            epoch_train_val_save_seconds=None, peak_allocated_mib=None, peak_reserved_mib=None,
                            recovered_from_framework_csv=True, timing_note='未写入回调，单轮计时/峰值不可恢复'))
            rows.sort(key=lambda r: r['epoch'])
        history_file.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
        finished_epochs = {r['epoch'] for r in rows}
    elif rows and finished_epochs != set(range(1, 101)):
        raise RuntimeError('存在历史记录但缺少可恢复 last.pt，停止以防重复训练')
    attempt_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    attempt_file = folder / 'attempts' / f'{attempt_id}.json'
    state = dict(previous)
    state.pop('error', None)
    state.pop('traceback', None)
    state.update(experiment=key, status='running', started_utc=now(), resumed=resume,
                 pretrained_sha256=lock['pretrained_sha256'][key], attempts=previous.get('attempts', []),
                 timing_boundary='进程内模型构造、训练、每轮验证、保存及最终 val；不包含停机间隔',
                 partial_history_preserved_in='attempts and stdout logs')
    state['attempts'].append(str(attempt_file.relative_to(ROOT)))
    started = time.perf_counter()
    epoch_begin = [0.0]
    attempt = {'started_utc': now(), 'resume': resume, 'epochs': [], 'status': 'running'}
    atomic(state_file, state)
    try:
        if finished_epochs != set(range(1, 101)):
            exp = cfg['experiments'][key]
            model = YOLO(str(last if resume else ROOT / exp['model']))
            def start(t):
                assert type(t.optimizer).__name__ == 'AdamW' and t.args.lr0 == 0.001
                assert t.args.batch == t.args.nbs == 16 and t.train_loader.num_workers == 4
                assert t.args.epochs == 100 and t.amp and t.args.split == 'val'
                state['actual_configuration'] = vars(t.args).copy()
                state['optimizer'] = type(t.optimizer).__name__
                state['initial_lr'] = [g.get('initial_lr', g['lr']) for g in t.optimizer.param_groups]
                state['gpu'] = torch.cuda.get_device_name()
                state['torch_version'] = torch.__version__
                torch.cuda.reset_peak_memory_stats()
                atomic(state_file, state)
            def begin(t):
                torch.cuda.synchronize()
                epoch_begin[0] = time.perf_counter()
            def batch(t):
                assert t.args.batch == 16 and int(t.accumulate) == 1
                values = t.loss_items.values() if isinstance(t.loss_items, dict) else [t.loss_items]
                assert all(torch.isfinite(torch.as_tensor(v)).all() for v in values), 'NaN/Inf loss'
            def fit(t):
                # Ultralytics 在最终 best 验证时再触发一次回调，不把它记作第 101 轮。
                if t.epoch >= 100:
                    return
                torch.cuda.synchronize()
                losses = t.label_loss_items(t.tloss)
                row = dict(epoch=t.epoch + 1, losses={k: float(v) for k, v in losses.items()},
                           metrics={k: float(v) for k, v in t.metrics.items()},
                           learning_rates=[float(g['lr']) for g in t.optimizer.param_groups],
                           epoch_train_val_save_seconds=time.perf_counter() - epoch_begin[0],
                           peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                           peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                           scaler_scale=float(t.scaler.get_scale()), attempt_id=attempt_id)
                rows[:] = [r for r in rows if r['epoch'] != row['epoch']]
                rows.append(row)
                with history_file.open('a', encoding='utf-8') as f:
                    f.write(json.dumps(row) + '\n')
                attempt['epochs'].append(row)
                attempt['wall_seconds'] = time.perf_counter() - started
                attempt['timing_complete'] = False
                state.update(last_completed_epoch=row['epoch'], latest_validation=row['metrics'],
                             elapsed_current_attempt_seconds=time.perf_counter()-started,
                             peak_allocated_mib=max(previous.get('peak_allocated_mib', 0), row['peak_allocated_mib']),
                             peak_reserved_mib=max(previous.get('peak_reserved_mib', 0), row['peak_reserved_mib']))
                atomic(state_file, state)
                atomic(attempt_file, attempt)
            for event, callback in [('on_train_start', start), ('on_train_epoch_start', begin),
                                    ('on_train_batch_end', batch), ('on_fit_epoch_end', fit)]:
                model.add_callback(event, callback)
            kwargs = dict(cfg['common'])
            kwargs.update({k: v for k, v in exp.items() if k not in ['model', 'engineering_evidence']})
            kwargs.update(data=str(RESULT / 'train_val_only.yaml'), device=0,
                          project=str(RUN), name=key, exist_ok=True, save=True,
                          plots=False, val=True, split='val', verbose=False)
            if resume:
                kwargs['resume'] = str(last)
            model.train(trainer=StrictTrainer, **kwargs)
        assert {r['epoch'] for r in rows} == set(range(1, 101)), '未完成全部 100 轮'
        assert best.exists()
        selected = max(rows, key=lambda r: (r['metrics']['metrics/mAP50-95(B)'], r['epoch']))
        state.update(status='completed', completed_utc=now(), last_completed_epoch=100, best_epoch=selected['epoch'],
                     best_validation=selected['metrics'], best_sha256=sha(best),
                     best_checkpoint=str(best.relative_to(ROOT)))
        attempt['status'] = 'completed'
    except BaseException as exc:
        state.update(status='failed', error=repr(exc), traceback=traceback.format_exc())
        attempt.update(status='failed', error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        attempt['wall_seconds'] = time.perf_counter() - started
        attempt['timing_complete'] = True
        attempt['ended_utc'] = now()
        atomic(attempt_file, attempt)
        prior_seconds = sum(json.loads((ROOT / p).read_text(encoding='utf-8')).get('wall_seconds', 0)
                            for p in state['attempts'] if ROOT / p != attempt_file and (ROOT / p).exists())
        state['actual_total_wall_seconds'] = prior_seconds + attempt['wall_seconds']
        try:
            verify_source()
            state['source_unchanged'] = True
        finally:
            atomic(state_file, state)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment', choices=ORDER)
    parser.add_argument('--training-only', action='store_true', help='只完成训练，不接续评估')
    args = parser.parse_args()
    protocol()
    if args.experiment:
        run_one(args.experiment)
        return
    for key in ORDER:
        log_dir = RESULT / key / 'logs'
        log_dir.mkdir(parents=True, exist_ok=True)
        log = log_dir / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '.log')
        with log.open('w', encoding='utf-8') as f:
            result = subprocess.run([sys.executable, '-u', '-m', 'src.task03_detection.train',
                                     '--experiment', key], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'{key} 失败，停止队列；查看 {log}')
    if not args.training_only:
        for module in ['evaluate', 'benchmark', 'errors', 'visualize']:
            log = RESULT / f'{module}.log'
            with log.open('w', encoding='utf-8') as f:
                result = subprocess.run([sys.executable, '-u', '-m', f'src.task03_detection.{module}'],
                                        cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f'{module} 失败，日志 {log}')

if __name__ == '__main__':
    main()
