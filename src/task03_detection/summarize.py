"""仅汇总真实 JSON，生成待确认的正式配置；不调用训练。"""
import json
from pathlib import Path
import yaml
from .splits import ROOT, OUT, dump, verify_source

def main():
    verify_source()
    out = ROOT / 'results/task03_detection/probe'
    rows = []
    for p in sorted(out.glob('*.json')):
        r = json.loads(p.read_text(encoding='utf-8'))
        if isinstance(r, dict) and r.get('engineering_only'):
            rows.append(r)
    dump(out / 'summary.json', rows)
    lines = ['# 任务三工程实测汇总', '',
             '仅用于工程可行性，不作为正式模型质量结论。吞吐取第二轮；全量轮时间按 1017 张线性估算，不含验证与保存。', '',
             '|候选|workers|batch|allocated / MiB|reserved / MiB|第二轮 images/s|预计训练轮 / s|状态|',
             '|---|---:|---:|---:|---:|---:|---:|---|']
    for r in rows:
        speed = r.get('steady_images_per_second', 0)
        lines.append(f"|{r['name']}|{r['workers']}|{r['batch']}|{r.get('peak_allocated_mib',0):.1f}|"
                     f"{r.get('peak_reserved_mib',0):.1f}|{speed:.2f}|{1017/speed if speed else 0:.1f}|{r['status']}|")
    stable = [r for r in rows if r['status'] == 'passed']
    workers = max([r for r in stable if r['name'].startswith('workers')],
                  key=lambda r: r['steady_images_per_second'])['workers']
    def choose(model, size):
        choices = [r for r in stable if r['model'] == model and r['imgsz'] == size
                   and r['peak_reserved_mib'] < 0.9 * 8187.5]
        assert choices, f'缺少安全实测配置: {model} {size}'
        # 显存留有余量的前提下，按实测稳态吞吐选择。
        return max(choices, key=lambda r: (r['steady_images_per_second'],
                                            r['workers'] == workers, r['batch']))
    n, s, large = choose('yolov8n', 640), choose('yolov8s', 640), choose('yolov8s', 800)
    common = dict(epochs=100, seed=2026, optimizer='AdamW', lr0=0.001, lrf=0.01,
                  weight_decay=0.0005, warmup_epochs=3.0, nbs=16, amp=True,
                  deterministic=True, cache=False, patience=100, cos_lr=False)
    experiments = {}
    for key, record, close in [('B0', n, 10), ('B1', s, 10), ('A1', s, 20), ('R1', large, 10)]:
        experiments[key] = dict(model='weights/task03_detection/' + record['model'] + '.pt', imgsz=record['imgsz'],
                                batch=record['batch'], workers=record['workers'],
                                close_mosaic=close, engineering_evidence=record['name'])
    proposal = dict(status='PROPOSED_NOT_RUN_AWAITING_USER_CONFIRMATION',
                    selection_basis='仅资源与稳定性；lr0 为预先显式工程配置，未做验证指标调优',
                    common=common, experiments=experiments)
    proposal_path = OUT / 'formal_proposal.yaml'
    existing = yaml.safe_load(proposal_path.read_text(encoding='utf-8')) if proposal_path.exists() else {}
    if existing.get('status') == 'FROZEN_USER_CONFIRMED':
        # 工程复测不能覆盖已经由用户冻结的训练配置。
        common, experiments = existing['common'], existing['experiments']
    else:
        proposal_path.write_text(yaml.safe_dump(proposal, allow_unicode=True, sort_keys=False), encoding='utf-8')
    lines += ['', '## 正式 100 轮配置建议（未运行，待用户确认）', '',
              '共同参数：AdamW，lr0=0.001，nbs=16，AMP=True，seed=2026，warmup_epochs=3。', '',
              '|实验|模型|imgsz|batch|workers|close_mosaic|', '|---|---|---:|---:|---:|---:|']
    for key, r in experiments.items():
        lines.append(f"|{key}|{r['model']}|{r['imgsz']}|{r['batch']}|{r['workers']}|{r['close_mosaic']}|")
    lines += ['', 'A1 仅相对 B1 将 close_mosaic 从 10 改为 20；R1 相对 B1 改变分辨率，若微批不同则保持 nbs=16 并披露累积差异。',
              '通过有限损失检查不等于证明所有梯度从未溢出；AMP GradScaler 的动态降尺度单独保留在原始 JSON。',
              '保留首次损失字典接口适配失败记录；修复后冒烟从原始预训练权重重新初始化。',
              '正式训练尚未启动；最终 test 未做模型评估；原始目录哈希校验通过。']
    (out / 'SUMMARY.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps(experiments, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
