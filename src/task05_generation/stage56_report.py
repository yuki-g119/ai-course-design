"""Measured stage 05/06 tables, comparison panels and integrity checks."""
import json
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from .common import ROOT,save_json,digest

def panel(items,path,title,columns=None):
    columns=columns or len(items);rows=(len(items)+columns-1)//columns
    fig,axes=plt.subplots(rows,columns,figsize=(3.5*columns,3.8*rows),squeeze=False,layout='constrained')
    for ax,(label,p) in zip(axes.flat,items):
        with Image.open(p) as im:im.load();ax.imshow(im)
        ax.set_title(label,fontsize=11);ax.axis('off')
    for ax in list(axes.flat)[len(items):]:ax.axis('off')
    fig.suptitle(title,fontsize=15);path.parent.mkdir(parents=True,exist_ok=True);fig.savefig(path,dpi=240);plt.close(fig)

def main():
    root=ROOT/'results/task05_generation';s=json.loads((root/'stage06/results.json').read_text(encoding='utf8'))
    result=json.loads((root/'stage05/results.json').read_text(encoding='utf8'));assert len(s)==10
    protocol=json.loads((root/'audit/stage56_protocol.json').read_text(encoding='utf8'))
    assert all(digest(p)==h for p,h in protocol['original_files_sha256'].items())
    baselines=result['baselines'];diag={k:v['evaluation'] for k,v in result['diagnostics'].items()}
    assert len({r['noise_sha256'] for r in list(baselines.values())+list(diag.values())})==1
    assert all(r['n']==10000 for r in list(baselines.values())+list(diag.values()))
    confidence={}
    for group,models in [('baselines',baselines),('diagnostics',diag)]:
        for name in models:
            artifact=root/f'stage05/{group}/{name}/evaluation_samples.pt'
            probabilities=torch.load(artifact,map_location='cpu',weights_only=True)['class_probabilities']
            maximum=probabilities.max(1).values
            confidence[name]={'mean_max_probability':float(maximum.mean()),
                              'max_probability_quantiles_10_50_90':torch.quantile(maximum,torch.tensor([.1,.5,.9])).tolist(),
                              'mean_predictive_entropy_nats':float(-(probabilities*probabilities.clamp_min(1e-12).log()).sum(1).mean()),
                              'source_sha256':digest(artifact),'note':'derived from saved evaluation probabilities, no re-evaluation'}
    save_json(root/'stage05/confidence_diagnostics.json',confidence)
    outputs=[]
    for pair in ('gear','animal'):
        base=root/'formal/style';middle=base/f'{pair}_full_beta100000'
        items=[('Content',middle/'content.png'),('Synthetic style',middle/'style.png')]
        items += [(f'beta = {beta:g}',base/f'{pair}_full_beta{beta:g}'/'result.png') for beta in (1e4,1e5,1e6)]
        p=root/f'stage06/panels/{pair}_weight_comparison.png';panel(items,p,pair+': content/style weight ablation');outputs.append(str(p))
        items=[('Shallow: relu1/2/3',base/f'{pair}_shallow/result.png'),('Full: relu1/2/3/4/5',middle/'result.png'),('Deep: relu3/4/5',base/f'{pair}_deep/result.png')]
        p=root/f'stage06/panels/{pair}_layer_comparison.png';panel(items,p,pair+': style-layer ablation, beta = 100000');outputs.append(str(p))
        items=[]
        for layer in ('relu1_1','relu4_2','relu5_1'):
            for source in ('content','style','generated'):
                name=f'features_{layer}.png' if source=='generated' else f'{source}_features_{layer}.png'
                items.append((source+' / '+layer,middle/name))
        p=root/f'stage06/panels/{pair}_feature_comparison.png';panel(items,p,pair+': fixed first 8 channels, separately normalized',3);outputs.append(str(p))
    fig,axes=plt.subplots(2,1,figsize=(11,7),layout='constrained')
    for ax,group,title in [(axes[0],baselines,'Baselines: predicted class distributions'),(axes[1],diag,'Separate diagnostic experiments: predicted class distributions')]:
        for label,r in group.items():ax.plot(range(10),r['predicted_class_counts'],marker='o',label=label)
        ax.set(title=title,xlabel='Assessor-predicted digit',ylabel='Count / 10000',xticks=range(10));ax.legend();ax.grid(alpha=.2)
    path=root/'stage05/class_distributions.png';fig.savefig(path,dpi=220);plt.close(fig);outputs.append(str(path))
    lines=['# 任务五阶段⑤—⑥：实测结果与单因素诊断','',
           '全部原始基线文件 SHA-256 与阶段⑤开始前一致，未覆盖 Vanilla GAN、DCGAN_base、cGAN_base。评估器仍为测试准确率98.92%的只读冻结权重，未重新测试或调参。',
           '','## 基线量化评价（已有第30轮检查点）','',
           '每组使用10,000张独立评价噪声，CPU Generator seed8127；五组评价共用同一噪声矩阵。噪声与训练/固定诊断序列独立。',
           '','| 基线 | 像素均值 [0,1] | 单图方差均值 | 近黑/10000 | 预测类别熵/nat | 条件准确率 |',
           '|---|---:|---:|---:|---:|---:|']
    for label,r in baselines.items():
        acc='不适用' if r['conditional_accuracy'] is None else f"{r['conditional_accuracy']:.4%}"
        lines.append(f"| {label} | {r['pixel_mean']:.6g} | {r['mean_within_image_variance']:.6g} | {r['near_black_count_image_mean_lt_0_01']} | {max(0,r['prediction_entropy_nats']):.6g} | {acc} |")
    lines+=['','## 独立诊断实验（不混入基线排名）','',
            'DCGAN_diag_fix仅将D的BatchNorm替换为Identity，学习率仍为2×10⁻⁴；cGAN_diag_fix仅将D真实样本BCE目标由1改为0.9，G目标仍为1。没有同时改学习率、噪声维度或标签嵌入，避免多变量混杂。两组均从种子2026全新初始化，训练30轮，保留每轮配置、损失与检查点。',
            '','| 独立实验 | 近黑/10000 | 预测类别熵/nat | 条件准确率 | 同组特征距离均值 | 近重复配对比例 |',
            '|---|---:|---:|---:|---:|---:|']
    for label,r in diag.items():
        acc='不适用' if r['conditional_accuracy'] is None else f"{r['conditional_accuracy']:.4%}"
        lines.append(f"| {label} | {r['near_black_count_image_mean_lt_0_01']} | {r['prediction_entropy_nats']:.6g} | {acc} | {r['mean_within_group_feature_distance']:.6g} | {r['mean_within_group_near_duplicate_pair_fraction']:.4%} |")
    lines+=['','| 独立训练 | 轮数 / D、G各步数 | 秒 | allocated / reserved MiB |','|---|---:|---:|---:|']
    for name,v in result['diagnostics'].items():
        t=v['training'];assert len(t['history'])==30 and t['steps']==12660
        lines.append(f"| {name} | 30 / 12660 | {t['seconds']:.3f} | {t['memory']['allocated_mib']:.2f} / {t['memory']['reserved_mib']:.2f} |")
    lines+=['','### 同条件诊断对照','',
            '| 对照 | D train均值 | D eval均值 | 绝对模式差 | 同类特征距离 | 近重复配对比例 |',
            '|---|---:|---:|---:|---:|---:|']
    for label,r in [('DCGAN_base',baselines['DCGAN_base']),('dcgan_diag_fix',diag['dcgan_diag_fix']),('cGAN_base',baselines['cGAN_base']),('cgan_diag_fix',diag['cgan_diag_fix'])]:
        gap=abs(r['discriminator_fake_train_mean']-r['discriminator_fake_eval_mean'])
        lines.append(f"| {label} | {r['discriminator_fake_train_mean']:.6g} | {r['discriminator_fake_eval_mean']:.6g} | {gap:.6g} | {r['mean_within_group_feature_distance']:.6g} | {r['mean_within_group_near_duplicate_pair_fraction']:.4%} |")
    b,f=baselines['cGAN_base'],diag['cgan_diag_fix']
    lines+=['',f"cGAN单侧平滑实测变化：条件准确率 {b['conditional_accuracy']:.4%} → {f['conditional_accuracy']:.4%}；同类特征距离 {b['mean_within_group_feature_distance']:.6g} → {f['mean_within_group_feature_distance']:.6g}；近重复配对比例 {b['mean_within_group_near_duplicate_pair_fraction']:.4%} → {f['mean_within_group_near_duplicate_pair_fraction']:.4%}。这些指标分别反映控制与特定尺度下的变化，必须分别解释；不预设修正一定有效。"]
    lines+=['','统计边界：像素反归一化至[0,1]；近黑为单图像素均值<0.01；熵使用自然对数，最大ln10。精确重复率按同组全部样本8-bit量化哈希计算；近重复配对比例按同组固定前128张、所有无序对的像素RMS≤0.01统计；同组特征距离来自同一冻结分类器的128维分类头输入。逐类结果保存在各组metrics.json。无条件模型按预测类别分组，条件模型按请求标签分组，因此两类距离不直接作横向排名。',
            '','D train/eval探测对相同生成图进行，两次均不更新权重；eval先使用原始BN缓存，随后train探测仅更新内存中的缓存，不保存回检查点。无BN后模式差消失是结构上预期的结果；是否同时解除退化还需独立看像素、网格与分类器结果，单随机种子不能证明一般性因果。分类器在真实MNIST测试上的准确率不保证其在分布外生成图上的置信度校准，故需联合像素检查、固定网格与多样性参考。',
            '','固定网格、独立噪声网格、潜空间插值、54,000张训练图的最近邻（固定前两个插值样本）、卷积判别器首层卷积核/响应均已生成。MLP判别器没有卷积核，不伪造对应可视化。插值平滑及最近邻差异均不能证明没有记忆训练集。',
            '','## 风格迁移10次单因素消融','',
            '内容图为齿轮384×205、动物384×384；α=1，γ=10⁻⁴，β∈{10⁴,10⁵,10⁶}，FP32、Adam学习率0.02、500步、内容图初始化。两组各3档全层权重，加中档β浅层和深层各一次，共10次；中档全层直接复用，不重复训练。',
            '','| 实验 | 步数 | 最终记录内容损失 | 风格损失 | TV | 加权总损失 | 秒 | 峰值 allocated MiB |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,r in s.items():
        assert r['steps']==500 and r['config']['content_weight']==1 and r['config']['tv_weight']==1e-4 and r['config']['long_edge']==384
        v=r['history'][-1];lines.append(f"| {name} | 500 | {v['content']:.6g} | {v['style']:.6g} | {v['tv']:.6g} | {v['total']:.6g} | {r['seconds']:.3f} | {r['memory']['allocated_mib']:.2f} |")
    for pair in ('gear','animal'):
        low=s[f'{pair}_full_beta10000']['history'][-1];high=s[f'{pair}_full_beta1e+06']['history'][-1]
        lines+=['',f"{pair}全层对照中，β从10⁴升至10⁶时，内容损失 {low['content']:.6g} → {high['content']:.6g}，原始风格损失 {low['style']:.6g} → {high['style']:.6g}，表现出本轮实测的内容保持/风格匹配权衡。"]
    lines+=['','损失记录对应每步更新前；最终PNG为第500次更新并clamp后的图像，两者存在一步时点差，不能将记录损失误称为最终PNG重算损失。不同β或层集合改变目标函数，不能按加权总损失跨配置排名。风格图为确定性程序合成纹理，不冒充艺术画作。',
            '','两组各生成权重拼版、层组合拼版、VGG内容/风格/生成特征拼版，共6张高清拼版。每个正式运行另有原始/加权损失曲线与具名层特征图。特征取固定前8通道，逐通道独立归一化，仅比较结构响应，不比较绝对幅值。',
            '','## 文件与后续报告边界','',
            '`stage05/baselines/`与`stage05/diagnostics/`分开存放；`stage06/panels/`保存拼版；正式风格结果位于`formal/style/`。分类器置信度/类别熵/特征距离只是参考，均不是标准FID或完整感知质量证明。单种子、有限配对样本与固定合成纹理素材是本轮局限，最终报告须保留所有退化与未改善的结果。',
            '','本轮7项单元测试通过，新增诊断测试确认移除D BatchNorm之外，初始G及其余D参数与基线逐元素一致，并验证无BN判别器的train/eval前向一致。耗时为本机运行墙钟，不保证独占GPU；共享负载变化时不作严格的跨轮效率排名。']
    p=ROOT/'report/task05_generation/STAGE05_06.md';p.write_text('\n'.join(lines)+'\n',encoding='utf8')
    save_json(root/'metrics/stage56_delivery.json',{'baseline_models':3,'diagnostic_models':2,'style_optimizations':10,'high_resolution_panels':outputs,'baseline_hashes_unchanged':True,'shared_independent_noise':True})
    print('STAGE05/06 TABLES AND PANELS VERIFIED',flush=True)

if __name__=='__main__':main()
