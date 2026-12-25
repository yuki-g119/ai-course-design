"""每个候选在独立进程运行，避免显存和 DataLoader 状态污染。"""
import argparse
import json
import subprocess
import sys
from .splits import ROOT, dump

CASES = [
    ('workers0', 'yolov8n', 640, 16, 0),
    ('workers2', 'yolov8n', 640, 16, 2),
    ('workers4', 'yolov8n', 640, 16, 4),
    ('n640_b8', 'yolov8n', 640, 8, 2),
    ('s640_b8', 'yolov8s', 640, 8, 2),
    ('s640_b16', 'yolov8s', 640, 16, 2),
    ('s800_b4', 'yolov8s', 800, 4, 2),
    ('s800_b8', 'yolov8s', 800, 8, 2),
    ('s800_b16', 'yolov8s', 800, 16, 2),
]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--case', choices=[c[0] for c in CASES])
    parser.add_argument('--workers', type=int, choices=[0, 2, 4], help='单候选复测覆盖 workers')
    args = parser.parse_args()
    if args.case:
        from .runtime import run_case
        name, model, size, batch, workers = next(c for c in CASES if c[0] == args.case)
        if args.workers is not None:
            workers = args.workers
            name += f'_w{workers}'
        run_case(name, model, size, batch, workers, epochs=2, probe=True)
        return
    out = ROOT / 'results/task03_detection/probe'
    out.mkdir(parents=True, exist_ok=True)
    for case in CASES:
        with (out / f'{case[0]}.log').open('w', encoding='utf-8') as log:
            completed = subprocess.run([sys.executable, '-m', 'src.task03_detection.probe',
                                        '--case', case[0]], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        print(case[0], completed.returncode, flush=True)
    # 用吞吐最好的 workers 再复核拟用于正式训练的大批量配置。
    candidates = [json.loads((out / f'workers{w}.json').read_text(encoding='utf-8'))
                  for w in [0, 2, 4]]
    stable = [r for r in candidates if r['status'] == 'passed']
    selected_workers = max(stable, key=lambda r: r['steady_images_per_second'])['workers']
    if selected_workers != 2:
        for name in ['s640_b16', 's800_b16']:
            with (out / f'{name}_w{selected_workers}.log').open('w', encoding='utf-8') as log:
                subprocess.run([sys.executable, '-m', 'src.task03_detection.probe', '--case', name,
                                '--workers', str(selected_workers)], cwd=ROOT, stdout=log,
                               stderr=subprocess.STDOUT)
    rows = [json.loads((out / f'{c[0]}.json').read_text(encoding='utf-8'))
            for c in CASES if (out / f'{c[0]}.json').exists()]
    dump(out / 'summary.json', rows)
    lines = ['# 工程探测（不作为正式指标）', '',
             '|候选|状态|allocated MiB|reserved MiB|images/s|估计完整训练轮秒|',
             '|---|---|---:|---:|---:|---:|']
    for r in rows:
        lines.append('|{}|{}|{:.1f}|{:.1f}|{:.2f}|{:.1f}|'.format(
            r['name'], r['status'], r.get('peak_allocated_mib', 0),
            r.get('peak_reserved_mib', 0), r.get('images_per_second', 0),
            r.get('estimated_full_train_epoch_seconds', 0)))
    (out / 'SUMMARY.md').write_text('\n'.join(lines), encoding='utf-8')
    from .summarize import main as summarize
    summarize()

if __name__ == '__main__':
    main()
