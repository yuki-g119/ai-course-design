"""生成任务五 CB/CF/CM 三组条件对比图与 CM 样本网格。"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.task05_generation.common import ROOT
from src.task05_generation.models import build

RES = ROOT / 'results/task05_generation'
REP = ROOT / 'report/task05_generation'


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def cond_matrix(sample_path):
    """计算请求标签（行）到分类器预测标签（列）的百分比矩阵。"""
    data = torch.load(sample_path, map_location='cpu', weights_only=False)
    mat = np.zeros((10, 10), dtype=float)
    for r, c in zip(data['targets'].numpy(), data['predictions'].numpy()):
        mat[int(r), int(c)] += 1
    return mat / mat.sum(axis=1, keepdims=True) * 100.0


def plot_analysis(cb_res, cf_res, cm_res):
    plt.rcParams.update({
        'font.family': 'Microsoft YaHei',
        'font.size': 10,
        'axes.spines.top': False,
        'axes.spines.right': False,
    })

    mats = [
        ('CB 基线（30.0%）', cond_matrix(RES / 'stage05/baselines/cGAN_base/evaluation_samples.pt')),
        ('CF 标签平滑（10.0%）', cond_matrix(RES / 'stage05/diagnostics/cgan_diag_fix/evaluation_samples.pt')),
        ('CM 错配负样本（18.3%）', cond_matrix(RES / 'stage05/supplement/cgan_mismatch/evaluation_samples.pt')),
    ]

    fig = plt.figure(figsize=(12.2, 7.6), layout='constrained')
    gs = fig.add_gridspec(2, 6, height_ratios=[1.15, 1.0])

    # 上排：三组条件类别热力图
    for i, (title, mat) in enumerate(mats):
        ax = fig.add_subplot(gs[0, i * 2:(i + 1) * 2])
        ax.imshow(mat, cmap='Blues', vmin=0, vmax=100, aspect='equal')
        for r in range(10):
            for c in range(10):
                val = int(round(mat[r, c]))
                if val > 0:
                    ax.text(c, r, str(val), ha='center', va='center',
                            fontsize=7.5, color='white' if val >= 55 else '#1f2937')
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
        ax.set_xlabel('识别器预测数字')
        if i == 0:
            ax.set_ylabel('请求条件数字')
        ax.set_title(title, fontsize=10.5, pad=6)

    # 下左：30 轮 D/G 损失曲线
    epochs = np.arange(1, 31)
    colors = {'CB': '#2b5c8f', 'CF': '#d97724', 'CM': '#b83227'}
    ax_loss = fig.add_subplot(gs[1, 0:3])
    for tag, res in [('CB', cb_res), ('CF', cf_res), ('CM', cm_res)]:
        d_loss = [max(h['d_loss'], 1e-8) for h in res['history']]
        g_loss = [max(h['g_loss'], 1e-8) for h in res['history']]
        ax_loss.plot(epochs, d_loss, '-', color=colors[tag], lw=1.7, label=f'{tag} D损失')
        ax_loss.plot(epochs, g_loss, '--', color=colors[tag], lw=1.3, alpha=0.85, label=f'{tag} G损失')
    ax_loss.set_yscale('log')
    ax_loss.set(xlabel='训练轮次', ylabel='BCE 损失（对数坐标）', xlim=(1, 30), ylim=(3e-8, 8))
    ax_loss.set_title('A  三组条件 GAN 训练损失演化', loc='left', fontsize=10.5)
    ax_loss.legend(ncol=3, fontsize=8, frameon=True, facecolor='white', framealpha=0.9, edgecolor='none', loc='lower left')

    # 下右：生成图在 D(train) 与 D(eval) 下的判别概率
    ax_prob = fig.add_subplot(gs[1, 3:6])
    for tag, res in [('CB', cb_res), ('CF', cf_res), ('CM', cm_res)]:
        ax_prob.plot(epochs, [h['fake_g_d_eval_mean'] for h in res['history']], '-', color=colors[tag], lw=1.8, label=f'{tag} eval(G步)')
        ax_prob.plot(epochs, [h['fake_d_train_mean'] for h in res['history']], ':', color=colors[tag], lw=1.4, label=f'{tag} train(D步)')
    ax_prob.set(xlabel='训练轮次', ylabel='判别器输出概率均值', xlim=(1, 30), ylim=(-0.03, 1.06))
    ax_prob.set_title('B  生成样本在 D(train) 与 D(eval) 下的概率分裂', loc='left', fontsize=10.5)
    ax_prob.legend(ncol=3, fontsize=8, frameon=True, facecolor='white', framealpha=0.9, edgecolor='none',
                   loc='center right', bbox_to_anchor=(1.0, 0.77))

    fig.savefig(REP / 'cm_analysis.png', dpi=300, bbox_inches='tight')
    plt.close(fig)


@torch.inference_mode()
def plot_grids():
    plt.rcParams.update({'font.family': 'Microsoft YaHei', 'font.size': 10})

    # 加载 CM 末轮生成器权重
    ckpt = torch.load(ROOT / 'runs/task05/formal/cgan_mismatch/checkpoint.pt', map_location='cpu', weights_only=False)
    gen, _ = build('cgan_mismatch', z_dim=100)
    gen.load_state_dict(ckpt['generator'])
    gen.eval()

    # 左图：10 组固定噪声 × 10 个标签；右图：10 个标签 × 10 组独立噪声
    z_fixed = torch.randn(10, 100, generator=torch.Generator().manual_seed(2026)).repeat_interleave(10, dim=0)
    imgs_fixed_z = (gen(z_fixed, torch.arange(10).repeat(10)).clamp(-1, 1) + 1) / 2.0

    z_ind = torch.randn(100, 100, generator=torch.Generator().manual_seed(8127))
    imgs_fixed_y = (gen(z_ind, torch.arange(10).repeat_interleave(10)).clamp(-1, 1) + 1) / 2.0

    def stitch(imgs):
        canvas = np.full((298, 298), 0.85, dtype=np.float32)
        arr = imgs.squeeze(1).numpy()
        for r in range(10):
            for c in range(10):
                canvas[r * 30:r * 30 + 28, c * 30:c * 30 + 28] = arr[r * 10 + c]
        return canvas

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 5.1), layout='constrained')
    ticks = [i * 30 + 14 for i in range(10)]

    ax1.imshow(stitch(imgs_fixed_z), cmap='gray', vmin=0, vmax=1)
    ax1.set_xticks(ticks, [str(i) for i in range(10)])
    ax1.set_yticks(ticks, [f'z{i}' for i in range(10)])
    ax1.set(xlabel='请求条件标签（列）', ylabel='固定噪声编号（行）')
    ax1.set_title('A  固定噪声改变标签（每行共享同一 z）', loc='left', fontsize=10.5)

    ax2.imshow(stitch(imgs_fixed_y), cmap='gray', vmin=0, vmax=1)
    ax2.set_xticks(ticks, [f'n{i}' for i in range(10)])
    ax2.set_yticks(ticks, [str(i) for i in range(10)])
    ax2.set(xlabel='独立评价噪声编号（列）', ylabel='固定条件标签（行）')
    ax2.set_title('B  固定标签改变噪声（检查类内多样性）', loc='left', fontsize=10.5)

    fig.savefig(REP / 'cm_grids.png', dpi=300, bbox_inches='tight')
    plt.close(fig)


def main():
    cb_res = load_json(RES / 'formal/cgan/results.json')
    cf_res = load_json(RES / 'formal/cgan_diag_fix/results.json')
    cm_res = load_json(RES / 'formal/cgan_mismatch/results.json')
    plot_analysis(cb_res, cf_res, cm_res)
    plot_grids()
    print('Plots updated: cm_analysis.png, cm_grids.png')


if __name__ == '__main__':
    main()
