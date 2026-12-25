"""Stage 03/04 completion tables and training diagnostics, from saved records."""
import json
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import ROOT,digest

def main():
    root=ROOT/'results/task05_generation';d=json.loads((root/'metrics/stage34_results.json').read_text(encoding='utf8'))
    gate=d['classifier'];assert gate['gate_passed']
    assert digest(gate['checkpoint'])==gate['checkpoint_sha256']
    lines=['# 任务五阶段③—④实测验收','',
           '本轮只完成评估器训练/一次性测试/冻结与三类 GAN 正式训练。未开展阶段⑤生成质量量化评价或阶段⑥风格迁移正式消融。',
           '','## 评估器','',
           f"MNIST 内部训练 54,000、验证 6,000；按验证准确率选择第 {gate['best_epoch']} 轮，验证准确率 {gate['internal_validation_accuracy']:.4%}。官方测试 10,000 张仅评估一次，准确率 **{gate['test_accuracy']:.4%}**，通过 98.5% 门禁。权重只读，SHA-256 `{gate['checkpoint_sha256']}`。",
           '',f"训练区间耗时 {gate['training']['seconds']:.3f} 秒；测试区间耗时 {gate['evaluation_seconds']:.3f} 秒。训练峰值 allocated/reserved：{gate['training']['memory']['allocated_mib']:.2f}/{gate['training']['memory']['reserved_mib']:.2f} MiB。测试逐类指标和混淆矩阵见 `metrics/classifier_eval.json`。",
           '','## GAN 正式训练','',
           '共同协议：随机种子 2026，固定同一 54,000 张内部训练集，30 轮、batch 128（尾批 112）、噪声维度 100、FP32、Adam 2×10⁻⁴、betas=(0.5,0.999)、D:G=1:1；不按输出视觉效果选择轮次，最终检查点固定第 30 轮。固定诊断噪声由独立 CPU Generator(2026) 生成，三模型逐元素一致。',
           '','| 模型 | 轮数 / D与G各更新步数 | 第30轮 D损失 | 第30轮 G损失 | 训练区间秒 | allocated / reserved MiB |',
           '|---|---:|---:|---:|---:|---:|']
    noise=[];warnings=[];fig,axes=plt.subplots(3,2,figsize=(12,10),layout='constrained')
    for row,name in enumerate(('vanilla','dcgan','cgan')):
        r=d['gan'][name];h=r['history'];assert len(h)==30 and r['steps']==30*422
        assert [v['epoch'] for v in h]==list(range(1,31)) and all(v['samples']==54000 for v in h)
        ck=torch.load(ROOT/f'runs/task05/formal/{name}/checkpoint.pt',map_location='cpu',weights_only=False)
        assert ck['epoch']==30 and not ck['smoke'];noise.append(ck['fixed_z'])
        pixels=(ck['fixed_output'].float()+1)/2
        dark=int((pixels.flatten(1).mean(1)<.01).sum())
        gap=abs(h[-1]['fake_g_d_eval_mean']-h[-1]['fake_d_train_mean'])
        warnings.append({'model':name,'near_black_fixed_images_mean_below_0_01':dark,'fixed_images':len(pixels),
                         'fake_probability_train_eval_gap':gap,'note':'engineering warnings, not classifier-based quality scores'})
        for epoch in (1,5,10,20,30):assert (root/f'formal/{name}/epoch_{epoch:03d}.png').is_file()
        v=h[-1];m=r['memory']
        lines.append(f"| {name} | 30 / {r['steps']} | {v['d_loss']:.6g} | {v['g_loss']:.6g} | {r['seconds']:.3f} | {m['allocated_mib']:.2f} / {m['reserved_mib']:.2f} |")
        for key in ('d_loss','g_loss'):axes[row,0].plot([x['epoch'] for x in h],[x[key] for x in h],label=key)
        for key,label in [('real_d_train','real: D train'),('fake_d_train','fake: D train'),('fake_g_d_eval','fake: G step, D eval')]:
            axes[row,1].plot([x['epoch'] for x in h],[x[key+'_mean'] for x in h],label=label)
        axes[row,0].set(title=name+' objectives',xlabel='Epoch',ylabel='Sample-weighted loss')
        axes[row,1].set(title=name+' discriminator probabilities',xlabel='Epoch',ylabel='Mean sigmoid output',ylim=(0,1))
        for ax in axes[row]:ax.legend(fontsize=8);ax.grid(alpha=.2)
    assert all(torch.equal(noise[0],x) for x in noise[1:])
    (root/'metrics/training_warnings.json').write_text(json.dumps(warnings,indent=2),encoding='utf8')
    fig.savefig(root/'metrics/training_diagnostics.png',dpi=180);plt.close(fig)
    lines+=['','### 第30轮判别概率','',
            '| 模型 | 真实 D train：均值±标准差 | 生成 D train：均值±标准差 | 生成 G步 D eval：均值±标准差 |',
            '|---|---:|---:|---:|']
    for name,r in d['gan'].items():
        v=r['history'][-1]
        cells=[f"{v[key+'_mean']:.6g} ± {v[key+'_std']:.6g}" for key in ('real_d_train','fake_d_train','fake_g_d_eval')]
        lines.append('| '+name+' | '+' | '.join(cells)+' |')
    lines+=['','每轮记录样本加权 D/G 损失、真实与生成判别概率均值/标准差、训练时间、batch 与样本数；所有 30 轮固定噪声网格均保留，包含要求的 1/5/10/20/30 轮。cGAN 每行固定标签 0—9。',
            '','判别概率口径：real_d_train 与 fake_d_train 来自判别器更新前的 train 模式；fake_g_d_eval 来自生成器更新时的 D eval 模式，两者因 BatchNorm 模式和参数更新时间不同，不视为完全相同条件的概率。',
            '','概率统计使用 FP32 累积，一阶/二阶矩推导标准差；极小方差会受到消去误差影响，负舍入残差截为0。因此接近饱和时显示的标准差0不能解释为所有概率完全相同。后续实验可预先改用更稳定的方差累积，本轮不回填无法恢复的高精度统计。',
            '','GAN 损失值不直接代表图像质量，当前不报告未运行的条件准确率、类别多样性或其他生成质量分数。阶段⑤才使用已冻结评估器统一量化评价。',
            '','## 计时、加速与完整性','',
            'MNIST 一次性归一化并驻留 GPU，减少 Windows DataLoader 和逐样本转换开销；每轮聚合统计后同步，保留每步有限梯度门禁。未改变微批、精度或训练预算。小网络受 kernel 调度与检查开销约束，不能用 GPU 利用率是否达到100%判断训练是否有效。',
            '','GAN 总耗时包含各轮训练、网格图、检查点和 history 写入，不含数据/模型构建及最终曲线绘制；每轮 training_seconds 仅到统计同步完成。显存是 PyTorch allocator 进程峰值，不等于整卡占用，单位 MiB=2²⁰ 字节。',
            '','源协议：`audit/stage34_protocol.json`；全量结果：`metrics/stage34_results.json`；原始日志：`runs/task05_stage34.log`。检查点包含 G/D、双优化器、随机数状态、DataLoader Generator状态和配置。断点续训目前支持 epoch 边界。',
            '','风格参数已冻结：α=1，β∈{10⁴,10⁵,10⁶}，γ=10⁻⁴，长边384；本轮未启动任何正式风格迁移。']
    lines+=['','## 必须保留的异常观察','',
            '损失有限与图像数值合法不代表生成成功。补充对最终100张固定噪声图进行近黑检查（反归一化后单图均值<0.01），以及判别器 train/eval 模式概率差异检查：']
    for warning in warnings:
        lines.append(f"- {warning['model']}：近黑 {warning['near_black_fixed_images_mean_below_0_01']}/100，最终生成判别概率模式差 {warning['fake_probability_train_eval_gap']:.6f}。")
    lines+=['','逐图查看最终固定网格：DCGAN 明显近黑，不能算作有效数字生成结果；cGAN 有数字轮廓但同类样本外观高度相似，存在多样性不足的视觉迹象，具体程度尚未经过冻结评估器量化。',
            '','这些记录不能被低生成器损失掩盖。明显退化应作为失败或不稳定实验保留；BatchNorm 模式差异是待检验的机制假设，不能仅凭模式概率差确认因果。后续如需修复 BatchNorm 模式策略，必须单列协议变更与全新训练实验，不能覆盖当前30轮记录。']
    p=ROOT/'report/task05_generation/STAGE03_04.md';p.write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('STAGE03/04 RECORDS VERIFIED: 3 x 30 epochs, shared noise, frozen assessor hash, required grids')

if __name__=='__main__':main()
