"""先锁定全部检查点及 val 阈值，再对 test 做一次统一评价并缓存预测。"""
import csv
import json
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect.val import DetectionValidator
from .splits import ROOT, OUT, AUDIT, NAMES, dump, sha, verify_source
from .train import RESULT, ORDER, atomic, now, protocol
from .analysis_core import ground_truth, operating_metrics, confusion, plot_confusion

EVAL = ROOT / 'results/task03_detection/evaluation'
THRESHOLDS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]

class CaptureValidator(DetectionValidator):
    """同一次 val 前向同时导出原始精度预测，不二次重跑测试推理。"""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.captured = []

    def update_metrics(self, preds, batch):
        for si, pred in enumerate(preds):
            prepared = self._prepare_batch(si, batch)
            scaled = self.scale_preds(self._prepare_pred(pred), prepared)
            h, w = prepared['ori_shape']
            boxes = scaled['bboxes'].detach().float().cpu().numpy() / np.array([w, h, w, h])
            scores = scaled['conf'].detach().float().cpu().numpy()
            classes = scaled['cls'].detach().int().cpu().numpy()
            image = str(prepared['im_file'])
            self.captured.append(dict(image=image, ground_truth=ground_truth(image),
                                     predictions=[[*b.tolist(), float(s), int(c)]
                                                  for b, s, c in zip(boxes, scores, classes)]))
        super().update_metrics(preds, batch)

def evaluate_once(key, split, checkpoint, config):
    folder = EVAL / split / key
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / 'state.json'
    if marker.exists():
        state = json.loads(marker.read_text(encoding='utf-8'))
        assert state['checkpoint_sha256'] == sha(checkpoint)
        if state['status'] == 'completed':
            return json.loads((folder / 'metrics.json').read_text(encoding='utf-8'))
        if split == 'test':
            raise RuntimeError(f'{split}/{key} 曾开始但未完成；保留记录，禁止自动重复 test 评价')
    atomic(marker, dict(status='started', started_utc=now(), checkpoint_sha256=sha(checkpoint)))
    try:
        class Writer(CaptureValidator):
            def finalize_metrics(self):
                super().finalize_metrics()
                # 全量预测在指标分析前就落盘，后续错例分析只读取此文件。
                dump(folder / 'predictions.json', sorted(self.captured, key=lambda r: r['image']))
        model = YOLO(str(checkpoint))
        result = model.val(validator=Writer, data=str(OUT / 'frozen.yaml'), split=split,
                           imgsz=config['imgsz'], batch=16, workers=4, device=0,
                           half=True, conf=0.001, iou=0.7, max_det=300,
                           augment=False, plots=True, save_json=False,
                           project=str(folder), name='framework', exist_ok=False, verbose=False)
        records = json.loads((folder / 'predictions.json').read_text(encoding='utf-8'))
        assert len(records) == (222 if split == 'val' else 227)
        expected = json.loads((AUDIT / 'frozen_summary.json').read_text(encoding='utf-8'))['splits'][split]
        support = Counter(int(g[4]) for r in records for g in r['ground_truth'])
        assert sum(support.values()) == expected['instances']
        assert {name: support[c] for c, name in enumerate(NAMES)} == expected['class_instances']
        metrics = dict(model=key, split=split, images=len(records),
                       instances=sum(support.values()), class_support={name: support[c] for c, name in enumerate(NAMES)},
                       map50=float(result.box.map50), map50_95=float(result.box.map),
                       per_class=[dict(name=NAMES[int(c)], ap50=float(result.box.ap50[i]),
                                       ap50_95=float(result.box.ap[i]))
                                  for i, c in enumerate(result.box.ap_class_index)],
                       framework_curve_precision=float(result.box.mp),
                       framework_curve_recall=float(result.box.mr),
                       curve_precision_recall_note='曲线摘要，不作为冻结阈值的部署 Precision/Recall',
                       evaluation_settings=dict(conf=0.001, nms_iou=0.7, max_det=300, half=True))
        dump(folder / 'metrics.json', metrics)
        atomic(marker, dict(status='completed', checkpoint_sha256=sha(checkpoint), completed_utc=now()))
        return metrics
    except BaseException as exc:
        atomic(marker, dict(status='failed', checkpoint_sha256=sha(checkpoint), error=repr(exc)))
        raise

def write_tables(results, selections):
    with (EVAL / 'test_comparison.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=['experiment', 'map50', 'map50_95', 'precision', 'recall', 'f1', 'confidence',
                                               'best_epoch', 'train_wall_seconds', 'peak_allocated_mib', 'peak_reserved_mib'])
        writer.writeheader()
        for key in ORDER:
            r = results[key]; op = r['operating_point']
            training = json.loads((RESULT / key / 'status.json').read_text(encoding='utf-8'))
            writer.writerow(dict(experiment=key, map50=r['map50'], map50_95=r['map50_95'],
                                 precision=op['precision'], recall=op['recall'], f1=op['f1'],
                                 confidence=selections[key]['confidence'], best_epoch=training['best_epoch'],
                                 train_wall_seconds=training['actual_total_wall_seconds'],
                                 peak_allocated_mib=training['peak_allocated_mib'],
                                 peak_reserved_mib=training['peak_reserved_mib']))
    with (EVAL / 'test_per_class.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=['experiment', 'class', 'ap50', 'ap50_95', 'precision', 'recall', 'f1'])
        writer.writeheader()
        for key, r in results.items():
            for c in r['per_class']:
                op = r['operating_point']['per_class'][c['name']]
                writer.writerow(dict(experiment=key, **{'class': c['name']}, ap50=c['ap50'],
                                     ap50_95=c['ap50_95'], precision=op['precision'], recall=op['recall'], f1=op['f1']))
    lines = ['# 四组冻结方案最终测试评价', '',
             'P/R/F1 使用 val 选定的置信度及同类 IoU≥0.5 匹配；AP 是完整置信度曲线积分。', '',
             '|实验|mAP@0.5|mAP@0.5:0.95|Precision|Recall|F1|val 置信度|',
             '|---|---:|---:|---:|---:|---:|---:|']
    for key in ORDER:
        r = results[key]; op = r['operating_point']
        lines.append(f"|{key}|{r['map50']:.4f}|{r['map50_95']:.4f}|{op['precision']:.4f}|"
                     f"{op['recall']:.4f}|{op['f1']:.4f}|{selections[key]['confidence']:.2f}|")
    lines += ['', '框架自动生成的混淆矩阵使用其默认处理规则，仅供补充；模型目录根部的混淆矩阵使用冻结 val 阈值。',
              '单随机种子；test 全部 227 张保留，其中原有同划分重复按授权政策保留。测试分数不再反馈选模或训练设置。']
    (EVAL / 'FINAL_RESULTS.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')

def main():
    cfg, _ = protocol()
    EVAL.mkdir(parents=True, exist_ok=True)
    states = {key: json.loads((RESULT / key / 'status.json').read_text(encoding='utf-8')) for key in ORDER}
    assert all(s['status'] == 'completed' for s in states.values()), '四组未全部完成，禁止 test'
    checkpoints = {key: ROOT / states[key]['best_checkpoint'] for key in ORDER}
    for key in ORDER:
        assert sha(checkpoints[key]) == states[key]['best_sha256']
    lock_path = EVAL / 'evaluation_lock.json'
    if lock_path.exists():
        lock = json.loads(lock_path.read_text(encoding='utf-8'))
        assert lock['checkpoint_sha256'] == {k: sha(p) for k, p in checkpoints.items()}
    else:
        selections = {}
        for key in ORDER:
            evaluate_once(key, 'val', checkpoints[key], cfg['experiments'][key])
            rows = json.loads((EVAL / 'val' / key / 'predictions.json').read_text(encoding='utf-8'))
            scores = [operating_metrics(rows, t) for t in THRESHOLDS]
            best = max(scores, key=lambda r: (r['f1'], r['threshold']))
            selections[key] = dict(confidence=best['threshold'], validation=best, grid=scores)
        representative = max(ORDER, key=lambda k: states[k]['best_validation']['metrics/mAP50-95(B)'])
        lock = dict(locked_utc=now(), checkpoint_sha256={k: sha(p) for k, p in checkpoints.items()},
                    confidence_policy='val micro-F1 at IoU=.5; fixed grid; highest threshold on exact tie',
                    thresholds=THRESHOLDS, selections=selections, representative=representative,
                    representative_policy='highest training val mAP50-95; B0/B1/A1/R1 order breaks ties',
                    error_selection='lexicographic test image path; first 8 images containing FP or FN',
                    no_test_retuning=True)
        atomic(lock_path, lock)  # 首次 test 模型评价前写入；此前只读数据审计不属于模型评价。
    results = {}
    for key in ORDER:
        r = evaluate_once(key, 'test', checkpoints[key], cfg['experiments'][key])
        rows = json.loads((EVAL / 'test' / key / 'predictions.json').read_text(encoding='utf-8'))
        threshold = lock['selections'][key]['confidence']
        r['operating_point'] = operating_metrics(rows, threshold)
        folder = EVAL / 'test' / key
        matrix = confusion(rows, threshold)
        dump(folder / 'confusion_matrix.json', matrix.tolist())
        plot_confusion(matrix, folder / 'confusion_matrix_count.png')
        plot_confusion(matrix, folder / 'confusion_matrix_normalized.png', normalized=True)
        dump(folder / 'final_metrics.json', r)
        results[key] = r
    dump(EVAL / 'test_results.json', results)
    write_tables(results, lock['selections'])
    verify_source()

if __name__ == '__main__':
    main()
