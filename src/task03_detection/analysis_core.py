"""固定阈值检测匹配与可视化工具。所有阈值仅由 val 决定。"""
from pathlib import Path
import numpy as np
from .splits import NAMES

def iou(box, boxes):
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    lo = np.maximum(box[:2], boxes[:, :2])
    hi = np.minimum(box[2:], boxes[:, 2:])
    inter = np.maximum(hi-lo, 0).prod(axis=1)
    return inter / np.maximum((box[2]-box[0])*(box[3]-box[1]) +
                             (boxes[:, 2]-boxes[:, 0])*(boxes[:, 3]-boxes[:, 1])-inter, 1e-12)

def ground_truth(image):
    image = Path(image)
    parts = list(image.parts)
    parts[parts.index('images')] = 'labels'
    path = Path(*parts).with_suffix('.txt')
    out = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        c, x, y, w, h = map(float, line.split())
        out.append([x-w/2, y-h/2, x+w/2, y+h/2, int(c)])
    return out

def match(record, threshold, overlap=0.5):
    """按置信度降序逐一匹配同类 GT；IoU>=0.5，GT 不重复使用。"""
    pred = [p for p in record['predictions'] if p[4] >= threshold]
    pred = sorted(pred, key=lambda p: -p[4])
    gt = record['ground_truth']
    used, pairs, fp = set(), [], []
    for pi, p in enumerate(pred):
        candidates = [j for j, g in enumerate(gt) if j not in used and int(g[4]) == int(p[5])]
        if candidates:
            scores = iou(np.asarray(p[:4]), [gt[j][:4] for j in candidates])
            k = int(np.argmax(scores))
            if scores[k] >= overlap:
                j = candidates[k]
                used.add(j)
                pairs.append((pi, j))
                continue
        fp.append(pi)
    return dict(predictions=pred, matches=pairs, fp=fp,
                fn=[j for j in range(len(gt)) if j not in used])

def operating_metrics(records, threshold):
    counts = np.zeros((4, 3), dtype=int)  # TP / FP / FN
    for r in records:
        m = match(r, threshold)
        for pi, _ in m['matches']:
            counts[int(m['predictions'][pi][5]), 0] += 1
        for pi in m['fp']:
            counts[int(m['predictions'][pi][5]), 1] += 1
        for gi in m['fn']:
            counts[int(r['ground_truth'][gi][4]), 2] += 1
    tp, fp, fn = counts.sum(axis=0)
    def values(t, p, n):
        precision = float(t / max(t+p, 1))
        recall = float(t / max(t+n, 1))
        return dict(tp=int(t), fp=int(p), fn=int(n), precision=precision,
                    recall=recall, f1=2*precision*recall/max(precision+recall, 1e-12))
    return dict(threshold=threshold, iou_threshold=0.5,
                matching_rule='confidence-descending same-class greedy one-to-one',
                **values(tp, fp, fn), per_class={NAMES[i]: values(*row) for i, row in enumerate(counts)})

def confusion(records, threshold):
    """行是真值，列是预测；类无关 IoU 匹配用于展现物种混淆。"""
    matrix = np.zeros((5, 5), dtype=int)
    for r in records:
        pred = [p for p in r['predictions'] if p[4] >= threshold]
        gt = r['ground_truth']
        candidates = []
        for pi, p in enumerate(pred):
            scores = iou(np.asarray(p[:4]), [g[:4] for g in gt])
            candidates.extend((float(s), pi, gi) for gi, s in enumerate(scores) if s >= 0.5)
        used_p, used_g = set(), set()
        for _, pi, gi in sorted(candidates, reverse=True):
            if pi not in used_p and gi not in used_g:
                matrix[int(gt[gi][4]), int(pred[pi][5])] += 1
                used_p.add(pi); used_g.add(gi)
        for pi, p in enumerate(pred):
            if pi not in used_p:
                matrix[4, int(p[5])] += 1
        for gi, g in enumerate(gt):
            if gi not in used_g:
                matrix[int(g[4]), 4] += 1
    return matrix

def plot_confusion(matrix, path, normalized=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    values = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1) if normalized else matrix
    fig, ax = plt.subplots(figsize=(7.4, 6.2), layout='constrained')
    im = ax.imshow(values, cmap='Blues', vmin=0, vmax=1 if normalized else None)
    labels = NAMES + ['background']
    ax.set(xticks=range(5), yticks=range(5), xticklabels=labels, yticklabels=labels,
           xlabel='Predicted class', ylabel='Ground truth', title='Fixed-val-threshold confusion (IoU=0.5)')
    plt.setp(ax.get_xticklabels(), rotation=30, ha='right')
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f'{values[i,j]:.2f}' if normalized else str(matrix[i,j]),
                    ha='center', va='center', color='white' if values[i,j] > values.max()/2 else 'black')
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.savefig(path, dpi=180)
    plt.close(fig)
