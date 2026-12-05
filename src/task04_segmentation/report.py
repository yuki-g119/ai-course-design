"""阶段⑤报告素材索引与真实结果汇总；不生成新的实验指标。"""
import json
import numpy as np
from .common import ROOT,settings,save

def main():
    _,paths=settings();out=paths['results_root']/'final';summary=json.loads((out/'summary.json').read_text(encoding='utf8'));benchmark=json.loads((out/'benchmark.json').read_text(encoding='utf8'))
    models=summary['models'];names=json.loads((paths['results_root']/'audit/classes_frozen.json').read_text(encoding='utf8'))['classes']
    lines=['# 任务四阶段⑤：冻结方案测试结果与报告素材','',
           '固定500/72/143划分，143张测试图一次性模型预测后保持方案不变。四组监督检查点均为阶段③验证mIoU最佳点。',
           '监督模型仅RGB输入；SAM框/点输入携带GT连通区域几何与类别先验，信息条件不同。自动SAM不进入语义指标表。','',
           '| 模型 | 信息条件 | mIoU | Pixel Accuracy | Mean Pixel Accuracy | Macro Dice |',
           '|---|---|---:|---:|---:|---:|']
    for r in models:
        condition='GT派生几何+类别先验' if r['model'].startswith('SAM') else 'RGB；监督训练'
        lines.append(f"| {r['model']} | {condition} | {r['miou']:.6f} | {r['pixel_accuracy']:.6f} | {r['mean_pixel_accuracy']:.6f} | {r['macro_dice']:.6f} |")
    lines+=['','## 逐类测试IoU','', '| 模型 | '+' | '.join(names)+' |','|---|'+'---:|'*8]
    for r in models:lines.append('| '+r['model']+' | '+' | '.join(f'{x:.6f}' if x is not None else '—' for x in r['per_class_iou'])+' |')
    lines+=['','逐类Dice同样存于各模型JSON，均从数据集累计矩阵计算；没有平均逐图mIoU。',
            'GT255忽略；预测255保留在8×9矩阵拒识列并作为对应GT类别的漏检，不剔除这些像素。','',
            '## SAM区域与自动模式统计','']
    samrows=[json.loads(p.read_text(encoding='utf8')) for p in sorted((out/'sam').glob('*/result.json'))]
    for r in models:
        if r['model'].startswith('SAM'):
            lines.append(f"- {r['model']}: 区域数{r['region_count']}，逐区域宏IoU={r['region_macro_iou']:.6f}，宏Dice={r['region_macro_dice']:.6f}；有效GT上的未覆盖率={r['valid_gt_uncovered_fraction']:.6%}。")
    counts=[r['automatic']['count'] for r in samrows];areas=[a for r in samrows for a in r['automatic']['areas']]
    lines+=[f"- 自动模式143图，掩码总数{sum(counts)}；单图数量min/P50/max={min(counts)}/{np.median(counts):.1f}/{max(counts)}。",
            f"- 自动掩码面积min/P50/P90/max（像素）={np.percentile(areas,[0,50,90,100]).tolist()}；单图未覆盖率算术均值={np.mean([r['automatic']['uncovered_fraction'] for r in samrows]):.6%}（不是按像素加权）。",
            '- 区域指标针对每个GT组件对应的SAM所选掩码，在融合前计算；GT255排除。区域宏平均给予小组件同等权重，与数据集语义mIoU不等价。','',
            '## 监督模型性能基准：纯GPU前向','',
            '| 模型 | batch | mean ms/batch | P95 ms/batch | 吞吐images/s | allocated/reserved MiB |',
            '|---|---:|---:|---:|---:|---:|']
    for r in benchmark['supervised']:
        lines.append(f"| {r['model']} | {r['batch']} | {r['mean_ms']:.3f} | {r['p95_ms']:.3f} | {r['images_per_second']:.2f} | {r['allocated_mib']:.2f}/{r['reserved_mib']:.2f} |")
    lines+=['','固定验证图0000059，输入512×384，FP32，预热10次、测量30次，CUDA Event计时。输入已在GPU上；不含缩放、H2D、原尺寸恢复和D2H。',
            '','## SAM性能基准：同步墙钟分阶段','',
            '| 阶段 | mean ms | allocated/reserved MiB |','|---|---:|---:|']
    for r in benchmark['sam']:lines.append(f"| {r['stage']} | {r['mean_ms']:.3f} | {r['allocated_mib']:.2f}/{r['reserved_mib']:.2f} |")
    lines+=['','同一固定验证图、原图尺寸，SAM内部编码长边1024，FP32；预热2次、测量5次。',
            '编码含预处理和设备传输；提示解码含坐标变换、GPU解码、CPU掩码出口，复用编码，不含GT组件构造和语义融合；自动模式含重新编码、网格解码、筛选和NMS。',
            '上述SAM墙钟与监督纯GPU计时不可混排。测试逐图开发耗时另在sam/*/result.json，不冒充统一基准。','',
            '## 误差分析与素材','',
            '- error_cases.json公开错例规则：固定首两图，加U2的mountain/foreground逐图IoU最低样本，平分按ID；属于事后描述，不作为方案选择。',
            '- figures/comparison_*.png：原图、GT、U2、D1、SAM框、SAM点、U2错误图。U2/D1按先前验证结果作为两架构代表，未按测试成绩重选。',
            '- figures/automatic_*.png：无语义掩码粒度；其颜色不代表八类语义。',
            '- figures/per_class_iou.png、confusion_*.png：逐类对照、行归一化混淆矩阵。',
            '- figures/encoder_pca_*.png：首张固定测试图的编码器空间特征PCA，分别拟合，各模型颜色不可直接比较，不能当作因果解释。',
            '- 6000117/6000324为测试集重复RGB且标签不同，按冻结协议全部保留；不因测试结果删图。',
            '- 单随机种子；GT提示SAM不能与无GT推理模型宣称等条件胜负。测试分数不用于更新训练配置、检查点或SAM规则。','',
            '阶段⑥素材已就绪；本阶段不撰写最终LaTeX报告。','']
    lines+=['## 监督端到端补充（独立口径）','',
            'CPU内存原始RGB起点，含缩放归一化、H2D、FP32前向、去padding、原尺寸恢复、argmax、D2H；不含读盘和模型加载。batch=1，预热5次、测量10次。','']
    for r in benchmark.get('supervised_end_to_end',[]):lines.append(f"- {r['model']}: {r['mean_ms']:.3f} ms/image，allocated/reserved={r['allocated_mib']:.2f}/{r['reserved_mib']:.2f} MiB。")
    lines+=['','视觉核对：0101434中的GT山体被U2/D1主要预测为tree；5000126中GT未标foreground，模型将部分栏杆预测为foreground，属于假阳性案例。','']
    (ROOT/'report/task04_segmentation/STAGE05_RESULTS.md').write_text('\n'.join(lines),encoding='utf8')
    save(out/'artifacts.json',{'figures':[str(p.relative_to(ROOT)) for p in sorted((out/'figures').glob('*.png'))],
                             'models':[r['model'] for r in models],'test_images':143,'report':'report/task04_segmentation/STAGE05_RESULTS.md'})
    print('COMPLETE report materials')

if __name__=='__main__':main()
