"""从冻结的 C11 权重导出测试集预测概率并计算 ECE。"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from .data import PartsDataset, collect
from .models import build


def load_labels(csv_path):
    with csv_path.open(encoding='utf-8-sig') as f:
        return {int(r['number']): int(r['label']) for r in csv.DictReader(f)}


def main():
    torch.set_num_threads(4)
    metrics_dir = Path('results/task01_classification/metrics')
    out_dir = metrics_dir / 'calibration_c11'
    out_dir.mkdir(exist_ok=True)

    # 读取本地数据路径并加载测试集真值与原提交预测
    data_root = Path(yaml.safe_load(Path('configs/paths.local.yaml').read_text(encoding='utf8'))['legacy_parts_root'])
    _, test_paths = collect(data_root)
    truth_map = load_labels(data_root / '参考/答案.csv')
    ref_pred = load_labels(metrics_dir / 'convnext_improved_predictions.csv')

    ids = [int(p.stem) for p in test_paths]
    loader = torch.utils.data.DataLoader(
        PartsDataset([(str(p), truth_map[int(p.stem)]) for p in test_paths]),
        batch_size=16,
    )

    # 加载验证集选定的 C11 权重做单次前向推理
    ckpt = Path('runs/task01/convnext_improved/best.pth')
    model = build('convnext_tiny', False).cuda()
    model.load_state_dict(torch.load(ckpt, map_location='cuda', weights_only=True))
    model.eval()

    with torch.inference_mode():
        logits = torch.cat([model(x.cuda()).cpu() for x, _, _ in loader])

    probs = logits.softmax(1).numpy()
    preds = logits.argmax(1).numpy()
    if preds.tolist() != [ref_pred[i] for i in ids]:
        raise ValueError('推理结果与原提交不一致')

    # 按 10 个等宽置信度分箱统计正确率与 ECE
    y_true = np.array([truth_map[i] for i in ids])
    correct = preds == y_true
    conf = probs.max(1)
    bin_idx = np.minimum((conf * 10).astype(int), 9)

    bins = []
    for b in range(10):
        mask = bin_idx == b
        if mask.any():
            bins.append([b, int(mask.sum()), float(conf[mask].mean()), float(correct[mask].mean())])

    summary = {
        'weight_sha256': hashlib.sha256(ckpt.read_bytes()).hexdigest(),
        'matched': len(ids),
        'correct': int(correct.sum()),
        'bins': bins,
        'ece': sum(n * abs(avg_c - acc) for _, n, avg_c, acc in bins) / len(ids),
        'high': [int((conf >= 0.9).sum()), int(((conf >= 0.9) & ~correct).sum())],
        'mean': [float(conf[correct].mean()), float(conf[~correct].mean())],
        'weak': {
            c: [int((y_true == c).sum()), int(((y_true == c) & ~correct).sum()),
                int(((y_true == c) & ~correct & (conf >= 0.9)).sum())]
            for c in (3, 6, 11)
        },
        'torch': torch.__version__,
        'gpu': torch.cuda.get_device_name(),
    }

    with (out_dir / 'probabilities.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['number', 'truth', 'prediction', 'confidence'] + [f'p{i}' for i in range(14)])
        for img_id, yt, yp, c, p in zip(ids, y_true, preds, conf, probs):
            writer.writerow([img_id, yt, yp, c, *p])

    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf8')
    print(f"C11 calibration done: {summary['correct']}/{summary['matched']}, ECE={summary['ece']:.4f}")


if __name__ == '__main__':
    main()
