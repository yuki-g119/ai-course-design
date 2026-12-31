"""绘制任务一 C11 的可靠性曲线与置信度分箱直方图。"""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    report_dir = Path('report/task01_classification')
    calib_dir = Path('results/task01_classification/metrics/calibration_c11')

    summary = json.loads((calib_dir / 'summary.json').read_text(encoding='utf8'))
    rows = list(csv.DictReader((calib_dir / 'probabilities.csv').open(encoding='utf8')))

    plt.rcParams.update({
        'font.family': 'Microsoft YaHei',
        'font.size': 11,
        'axes.spines.right': False,
        'axes.spines.top': False,
    })

    fig, (ax_rel, ax_hist) = plt.subplots(1, 2, figsize=(11, 4.2), layout='constrained')

    # 左图：各非空分箱的平均置信度与实际正确率
    bins = np.array(summary['bins'])
    ax_rel.plot([0, 1], [0, 1], '--', color='#8496ab', label='理想校准')
    ax_rel.plot(bins[:, 2], bins[:, 3], 'o-', color='#176e77', label='C11')
    ax_rel.set(xlabel='箱内平均置信度', ylabel='箱内正确率', xlim=(0, 1.03), ylim=(0, 1.05))
    ax_rel.set_title('A   可靠性曲线', loc='left')
    ax_rel.legend(frameon=False)

    # 右图：同一置信度区间内正确与错误样本的数量分布
    for idx, (label, color) in enumerate([('正确', '#315a81'), ('错误', '#bd603d')]):
        vals = [float(r['confidence']) for r in rows if (r['truth'] != r['prediction']) == bool(idx)]
        counts = np.histogram(vals, bins=np.linspace(0, 1, 11))[0]
        bars = ax_hist.bar(np.arange(10) + 0.38 * idx - 0.19, counts, 0.37, color=color, label=label)
        ax_hist.bar_label(bars, labels=[str(k) if k else '' for k in counts], fontsize=9, padding=2)

    ax_hist.set_xticks(range(10), np.arange(10) * 10)
    ax_hist.set(xlabel='分箱下界（%，箱宽 10 个百分点）', ylabel='图像数', ylim=(0, 172))
    ax_hist.set_title('B   同一分箱内的正确与错误数量', loc='left')
    ax_hist.legend(frameon=False)

    fig.savefig(report_dir / 'calibration.png', dpi=300, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
