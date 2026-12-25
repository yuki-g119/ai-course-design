"""全部计算完成后生成统一交付索引，任何缺项都不能标记完成。"""
import json
import re
import statistics
import csv
from .splits import ROOT, dump, sha, verify_source
from .train import RESULT, ORDER, now, atomic
from .evaluate import EVAL

def main():
    base = ROOT / 'results/task03_detection'
    lock = json.loads((EVAL / 'evaluation_lock.json').read_text(encoding='utf-8'))
    tested = json.loads((EVAL / 'test_results.json').read_text(encoding='utf-8'))
    bench = json.loads((base / 'benchmark/summary.json').read_text(encoding='utf-8'))
    assert len(bench) == 8 and set(tested) == set(ORDER)
    assert (base / 'errors/selected_cases.json').exists() and (base / 'features/metadata.json').exists()
    states = {k: json.loads((RESULT / k / 'status.json').read_text(encoding='utf-8')) for k in ORDER}
    for key, state in states.items():
        assert state['status'] == 'completed' and state['last_completed_epoch'] == 100
        assert sha(ROOT / state['best_checkpoint']) == lock['checkpoint_sha256'][key]
        assert state['best_sha256'] == lock['checkpoint_sha256'][key]
        assert (base / f'curves/{key}_training.png').exists()
        folder = EVAL / 'test' / key
        assert list((folder / 'framework').glob('*PR_curve.png')), f'{key} 缺少 PR 曲线'
        assert (folder / 'confusion_matrix_count.png').exists()
        assert (folder / 'confusion_matrix_normalized.png').exists()
    with (EVAL / 'test_comparison.csv').open(encoding='utf-8-sig') as f:
        assert len(list(csv.DictReader(f))) == 4
    with (EVAL / 'test_per_class.csv').open(encoding='utf-8-sig') as f:
        assert len(list(csv.DictReader(f))) == 16
    verify_source()
    anomalies = []
    for p in RESULT.glob('*/attempts/*.json'):
        a = json.loads(p.read_text(encoding='utf-8'))
        if a.get('status') != 'completed':
            anomalies.append(dict(record=str(p.relative_to(ROOT)), status=a.get('status'), error=a.get('error')))
    histories = {k: {r['epoch']: r for r in [json.loads(s) for s in
                 (RESULT / k / 'epochs.jsonl').read_text(encoding='utf-8').splitlines()]} for k in ['B1', 'A1']}
    differences = [abs(histories['B1'][e][g][k] - histories['A1'][e][g][k])
                   for e in range(1,81) for g in ['losses', 'metrics'] for k in histories['B1'][e][g]]
    prefix = dict(epochs_compared=80, max_absolute_record_difference=max(differences),
                  exact_record_matches=sum(all(histories['B1'][e][g] == histories['A1'][e][g]
                                              for g in ['losses', 'metrics', 'learning_rates']) for e in range(1,81)),
                  note='仅比较落盘的指标与损失，不据此声称参数逐位相同；A1 第81轮开始关闭 Mosaic。')
    prefix['post_intervention_validation'] = {
        k: {f'{lo}-{hi}': dict(mean_map50_95=statistics.mean(histories[k][e]['metrics']['metrics/mAP50-95(B)'] for e in range(lo,hi+1)),
                               max_map50_95=max(histories[k][e]['metrics']['metrics/mAP50-95(B)'] for e in range(lo,hi+1)))
            for lo,hi in [(81,90),(91,100)]} for k in ['B1','A1']}
    prefix['A1_best_checkpoint_before_intervention'] = states['A1']['best_epoch'] < 81
    dump(RESULT / 'ablation_analysis.json', prefix)
    warnings = []
    pattern = re.compile(r'warning|\bNaN\b|\bInf\b|out of memory|NMS time limit|Traceback', re.I)
    for p in sorted(RESULT.rglob('*.log')):
        for line_number, line in enumerate(p.read_text(encoding='utf-8', errors='replace').splitlines(), 1):
            if pattern.search(line):
                warnings.append(dict(log=str(p.relative_to(ROOT)), line=line_number, message=line[:1000]))
    summary = dict(status='completed', completed_utc=now(), experiments=states, test=tested,
                   benchmarks=bench, anomalies=anomalies, source_unchanged=True,
                   frozen_representative=lock['representative'], no_test_retuning=True,
                   controlled_ablation_prefix=prefix, log_warnings=warnings)
    atomic(base / 'FINAL_SUMMARY.json', summary)
    lines = ['# 任务三正式实验最终汇总', '',
             '四组均从原始预训练权重独立微调 100 轮；仅依据 val mAP50-95 选模。',
             '测试 Precision/Recall 使用 val 冻结阈值；test 评价结果不再反馈模型选择。', '',
             '|组别|最佳轮次|val mAP50-95|test mAP50|test mAP50-95|test P|test R|训练总分钟|allocated MiB|reserved MiB|',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for key in ORDER:
        s, t = states[key], tested[key]
        lines.append(f"|{key}|{s['best_epoch']}|{s['best_validation']['metrics/mAP50-95(B)']:.4f}|"
                     f"{t['map50']:.4f}|{t['map50_95']:.4f}|{t['operating_point']['precision']:.4f}|"
                     f"{t['operating_point']['recall']:.4f}|{s['actual_total_wall_seconds']/60:.2f}|"
                     f"{s['peak_allocated_mib']:.1f}|{s['peak_reserved_mib']:.1f}|")
    lines += ['', f"代表模型（在 test 前按 val 锁定）：{lock['representative']}。", '',
              f"消融控制核对：B1/A1 前80轮中 {prefix['exact_record_matches']}/80 轮记录完全一致，"
              f"损失与指标最大记录差异 {prefix['max_absolute_record_difference']:.8g}；不等同于参数逐位比较。", '',
              'A1 的最佳检查点在第81轮干预前产生；本次单种子运行中，提前关闭 Mosaic 后未刷新最佳 val mAP50-95。'
              if prefix['A1_best_checkpoint_before_intervention'] else 'A1 的最佳检查点位于提前关闭 Mosaic 生效后。', '',
              '## 异常日志', '', '未发现失败训练尝试。' if not anomalies else json.dumps(anomalies, ensure_ascii=False, indent=2),
              f'日志关键词扫描共 {len(warnings)} 条警告/异常行，完整位置与内容见 FINAL_SUMMARY.json。',
              '', 'FP16 GradScaler 自适应降尺度记录在逐轮 JSON 中，不将有限损失等同于梯度从未溢出。', '',
              '## 产物', '',
              '- evaluation/：冻结方案、总指标/逐类 AP、PR、两种固定阈值混淆矩阵与原始预测缓存。',
              '- benchmark/：FP32/FP16 CUDA Event 纯前向延迟与吞吐。',
              '- curves/：四组完整训练损失、验证指标及学习率曲线。',
              '- errors/：按固定顺序选取的 FP/FN 对照图。',
              '- features/：中间层通道与空间响应；只作描述性展示，不证明因果或排除背景捷径。',
              '', '局限：单随机种子；固定官方划分；test 内原有同划分重复按确认政策保留。']
    (base / 'FINAL_RESULTS.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')

if __name__ == '__main__':
    main()
