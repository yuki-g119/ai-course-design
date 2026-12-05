"""阶段④汇总与冻结完整性审查，绝不读取测试图像或标签。"""
import json
import numpy as np
from PIL import Image
from .common import ROOT,settings,save,sha
from .dataset import protocol

def main():
    paths,split,_=protocol();out=paths['results_root']/'stage04'
    frozen=json.loads((out/'sam_rules_frozen.json').read_text(encoding='utf8'))
    assert frozen['mapping_sha256']==sha(paths['results_root']/'audit/classes_frozen.json')
    assert frozen['split_sha256']==sha(paths['results_root']/'splits/split.json')
    assert frozen['checkpoint_sha256']==sha(paths['sam_checkpoint'])
    assert frozen['config_sha256']==sha(ROOT/'configs/task04_segmentation/sam.yaml')
    data=json.loads((out/'development_results.json').read_text(encoding='utf8'));rows=data['results']
    assert len(rows)==6 and not data['test_accessed']
    lines=['# 任务四阶段④：SAM规则冻结与开发实测','',
           '固定验证集按ID字典序首6图。FP32，单次CUDA同步墙钟探测，包含主机传输与后处理；不是正式纯GPU推理基准。',
           '增加编码显存记录及OOM恢复接口时保留run01/run02原始记录；最终实测见development_results.json。三次均非质量调参。','',
           '| ID | 组件提示数 | 自动掩码数 | 自动面积min/P50/P90/max（像素） | 自动未覆盖% | 框未覆盖% | 点未覆盖% |',
           '|---|---:|---:|---|---:|---:|---:|']
    for r in rows:
        assert split['assignments'][r['id']]['split']=='validation'
        for mode in ['box','point']:
            mask=np.asarray(Image.open(out/r['id']/f'{mode}_semantic.png'))
            assert set(np.unique(mask))<=set(range(8))|{255}
            assert not r[mode]['oom_retries']
        a=r['automatic'];q='/'.join(f'{x:.1f}' for x in a['area_quantiles'])
        lines.append(f"| {r['id']} | {r['prompt_components']} | {a['count']} | {q} | {a['uncovered_fraction']*100:.3f} | {r['box']['uncovered_fraction']*100:.3f} | {r['point']['uncovered_fraction']*100:.3f} |")
    lines+=['','上表未覆盖率分母为整幅图；有效GT分母下的未覆盖率另存各模式valid_gt_uncovered_fraction。','',
            '| ID | 自动总耗时/s | 提示编码/s | 框解码/s | 点解码/s | 编码allocated/reserved MiB | 框解码allocated/reserved MiB | 点解码allocated/reserved MiB |',
            '|---|---:|---:|---:|---:|---|---|---|']
    for r in rows:
        b=r['box'];p=r['point']
        lines.append(f"| {r['id']} | {r['automatic']['seconds']:.4f} | {r['prompt_encoding_seconds']:.4f} | {b['decode_seconds']:.4f} | {p['decode_seconds']:.4f} | {r['prompt_encoding_allocated_mib']:.2f}/{r['prompt_encoding_reserved_mib']:.2f} | {b['allocated_mib']:.2f}/{b['reserved_mib']:.2f} | {p['allocated_mib']:.2f}/{p['reserved_mib']:.2f} |")
    lines+=['','## 冻结规则','',
        '- SAM vit_b、FP32、inference_mode；自动网格16×16，points_per_batch=8，无裁剪层，IoU预测阈值0.88、稳定性阈值0.95、框NMS阈值0.7、最小区域过滤0。',
        '- GT全部0—7类的4连通区域都生成提示，最小面积1像素，不按测试表现筛选组件。框为xyxy、右下上界exclusive；点为补零距离变换最大值，平分按行优先。',
        '- 框和点分别输出；点仅一个正点，不追加GT负点。SAM多候选按自身预测质量argmax选择，平分保留首候选，不用GT IoU选掩码。',
        '- 单图只编码一次供框/点复用；提示解码batch=8。OOM记录后依次减半至1，不降网格密度、不跳图；1仍失败则停止并保留failure.json。',
        '- 按SAM预测质量降序、再按组件ID升序融合，先占优先；没有GT范围裁切、没有GT标签补洞。未覆盖输出255。',
        '- 真值255不计分；有效真值上的预测255计为漏检。semantic_prompt_metrics使用8×9含拒识列矩阵，防止将预测255忽略而虚高指标。',
        '- 自动模式仅输出无语义区域与覆盖率，不进入8类语义mIoU表。GT提示模式携带真值组件、位置与类别先验，必须与无先验监督模型分栏陈述。',
        '- SAM mask_threshold为官方vit_b默认0，编码长边1024，输入原始RGB；依赖版本沿用阶段②记录。',
        '','## 阶段③逐类观察','',
        'mountain是四组最弱类别（IoU 0.3595—0.5844），foreground object为0.6739—0.6870；sky和road整体较高。',
        'U-Net加Dice后mountain由0.4462升至0.5844，water由0.7142降至0.7076；DeepLabv3+加Dice后mountain由0.4865降至0.3595。',
        '这些仅为单种子验证观察，不能声称显著性或借此查看测试集案例。','',
        '## 就绪与边界','',
        '冻结文件：results/task04_segmentation/stage04/sam_rules_frozen.json；配置：configs/task04_segmentation/sam.yaml。',
        '本轮不接入可选Torchvision完整分割预训练参考模型，避免直接把VOC语义头当8类输出；该参考项未训练、无指标。',
        'SAM规则和监督最佳检查点均已就绪；阶段⑤仍须在用户确认后冻结统一评测清单并执行一次性测试。当前测试143图未推理。','']
    (ROOT/'report/task04_segmentation/STAGE04_RESULTS.md').write_text('\n'.join(lines),encoding='utf8')
    save(out/'verification.json',{'passed':True,'validation_images':len(rows),'test_accessed':False,'mapping_split_checkpoint_config_hashes_match':True,'actual_prompt_batch':8,'oom_observed':False,'rules_frozen_sha256':sha(out/'sam_rules_frozen.json'),'source_sha256':{name:sha(ROOT/'src/task04_segmentation'/name) for name in ['sam_infer.py','sam_develop.py']}})
    print('PASS: six validation outputs and frozen protocol verified; report generated')

if __name__=='__main__':main()
