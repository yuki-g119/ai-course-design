"""读取冻结评价缓存，按固定字典序展示代表模型前八个含 FP/FN 的图像。"""
import json
from pathlib import Path
import numpy as np
from collections import defaultdict
from PIL import Image
from .splits import ROOT, NAMES, dump, verify_source
from .evaluate import EVAL
from .analysis_core import match

def draw_boxes(ax, image, boxes, pred=False, highlight=None):
    import matplotlib.patches as patches
    ax.imshow(image)
    w, h = image.size
    for i, b in enumerate(boxes):
        c = int(b[5] if pred else b[4])
        color = '#d62728' if highlight is not None and i in highlight else ['#0072B2', '#E69F00', '#009E73', '#CC79A7'][c]
        ax.add_patch(patches.Rectangle((b[0]*w, b[1]*h), (b[2]-b[0])*w, (b[3]-b[1])*h,
                                      fill=False, edgecolor=color, linewidth=1.7))
        label = NAMES[c] + (f' {b[4]:.2f}' if pred else '')
        ax.text(max(0,b[0]*w), max(10,b[1]*h), label, fontsize=8, color='white',
                bbox=dict(facecolor=color, alpha=0.8, edgecolor='none', pad=1.2))
    ax.axis('off')

def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    assert (EVAL / 'test_results.json').exists()
    lock = json.loads((EVAL / 'evaluation_lock.json').read_text(encoding='utf-8'))
    key = lock['representative']
    threshold = lock['selections'][key]['confidence']
    records = json.loads((EVAL / 'test' / key / 'predictions.json').read_text(encoding='utf-8'))
    out = ROOT / 'results/task03_detection/errors'
    out.mkdir(parents=True, exist_ok=True)
    all_rows, selected = [], []
    strata = defaultdict(lambda: [0, 0])  # GT 实例数 / 漏检数
    for index, r in enumerate(sorted(records, key=lambda x: x['image']), 1):
        m = match(r, threshold)
        gt = r['ground_truth']
        areas = [(g[2]-g[0])*(g[3]-g[1]) for g in gt]
        missed = set(m['fn'])
        for gi, g in enumerate(gt):
            area = areas[gi]
            aspect = (g[2]-g[0]) / max(g[3]-g[1], 1e-12)
            groups = [('relative_area', '<0.01' if area < .01 else '0.01-0.10' if area < .10 else '>=0.10'),
                      ('instances_per_image', '1' if len(gt) == 1 else '2-3' if len(gt) <= 3 else '>=4'),
                      ('bbox_aspect_ratio', '<0.5' if aspect < .5 else '>2.0' if aspect > 2 else '0.5-2.0')]
            for group in groups:
                strata[group][0] += 1
                strata[group][1] += int(gi in missed)
        row = dict(fixed_test_index=index, image=r['image'], tp=len(m['matches']), fp=len(m['fp']), fn=len(m['fn']),
                   gt_instances=len(gt), min_relative_gt_area=min(areas) if areas else None,
                   fp_predictions=[m['predictions'][i] for i in m['fp']], fn_ground_truth=[gt[i] for i in m['fn']])
        all_rows.append(row)
        if (m['fp'] or m['fn']) and len(selected) < 8:
            selected.append(row)
            image = Image.open(r['image']).convert('RGB')
            fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout='constrained')
            draw_boxes(axes[0], image, gt, highlight=set(m['fn']))
            draw_boxes(axes[1], image, m['predictions'], pred=True, highlight=set(m['fp']))
            axes[0].set_title('Ground truth (red: unmatched FN)')
            axes[1].set_title(f'Prediction (red: FP), confidence >= {threshold:.2f}')
            fig.suptitle(f'{key} | test index {index:03d} | {Path(r["image"]).name} | '
                         f'TP={row["tp"]}, FP={row["fp"]}, FN={row["fn"]}', fontsize=11)
            fig.savefig(out / f'error_{index:03d}.png', dpi=180)
            plt.close(fig)
    dump(out / 'all_images.json', all_rows)
    stratified = [dict(dimension=d, group=g, gt_instances=n, false_negatives=fn,
                       recall=(n-fn)/n) for (d,g), (n,fn) in sorted(strata.items())]
    dump(out / 'stratified_recall.json', dict(model=key, confidence=threshold, strata=stratified,
         limitation='描述性分组，需注意样本量；每图实例数不等同于遮挡程度，分组差异不证明因果。'))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), layout='constrained')
    for ax, dimension in zip(axes, ['relative_area', 'instances_per_image', 'bbox_aspect_ratio']):
        groups = [r for r in stratified if r['dimension'] == dimension]
        bars = ax.bar(range(len(groups)), [r['recall'] for r in groups], color='#0072B2', width=.6)
        ax.set(xticks=range(len(groups)), xticklabels=[r['group'] for r in groups],
               ylim=(0,1.15), ylabel='Recall at frozen threshold', title=dimension.replace('_',' '))
        for bar, row in zip(bars, groups):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+.025,
                    f'{row["recall"]:.2f}\nn={row["gt_instances"]}', ha='center', fontsize=9)
    fig.savefig(out / 'stratified_recall.png', dpi=180); plt.close(fig)
    dump(out / 'selected_cases.json', dict(representative=key, confidence=threshold,
         rule=lock['error_selection'], cases=selected,
         interpretation='红框只表示固定匹配规则下的错误，不自动推断遮挡、背景捷径或物种混淆原因'))
    lines = ['# 固定顺序错误案例', '', f'代表模型：{key}，仅依据 val 选定；阈值 {threshold:.2f}。',
             '', '|固定编号|图像|TP|FP|FN|', '|---:|---|---:|---:|---:|']
    for r in selected:
        lines.append(f'|{r["fixed_test_index"]}|{Path(r["image"]).name}|{r["tp"]}|{r["fp"]}|{r["fn"]}|')
    lines += ['', '选择规则是字典序前八个含 FP 或 FN 的测试图像；不按视觉效果挑选，不用错例反向调参。']
    (out / 'SUMMARY.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    verify_source()

if __name__ == '__main__':
    main()
