"""CUDA Event 纯 GPU 前向基准；不含分词/图像处理、传输、NMS 与文件 IO。"""
import csv
import json
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops
from .splits import ROOT, dump, sha, verify_source
from .train import RESULT, ORDER, protocol
from .evaluate import EVAL

def measure(module, size, batch, precision, iterations, warmup):
    module = module.half() if precision == 'FP16' else module.float()
    x = torch.zeros(batch, 3, size, size, device='cuda',
                    dtype=torch.float16 if precision == 'FP16' else torch.float32)
    with torch.inference_mode():
        for _ in range(warmup):
            module(x)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                  for _ in range(iterations)]
        for start, end in events:
            start.record()
            module(x)
            end.record()
        torch.cuda.synchronize()
        times = np.array([s.elapsed_time(e) for s, e in events])
    return dict(batch=batch, iterations=iterations, warmup=warmup,
                batch_latency_ms_samples=times.tolist(),
                median_batch_ms=float(np.median(times)), p95_batch_ms=float(np.percentile(times, 95)),
                mean_batch_ms=float(times.mean()), images_per_second=float(batch*1000/times.mean()),
                peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)

def main():
    cfg, _ = protocol()
    lock = json.loads((EVAL / 'evaluation_lock.json').read_text(encoding='utf-8'))
    assert (EVAL / 'test_results.json').exists(), '先完成一次统一 test 评价'
    out = ROOT / 'results/task03_detection/benchmark'
    out.mkdir(parents=True, exist_ok=True)
    records = []
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for key in ORDER:
        state = json.loads((RESULT / key / 'status.json').read_text(encoding='utf-8'))
        checkpoint = ROOT / state['best_checkpoint']
        assert sha(checkpoint) == lock['checkpoint_sha256'][key]
        for precision in ['FP32', 'FP16']:
            path = out / f'{key}_{precision}.json'
            if path.exists():
                old = json.loads(path.read_text(encoding='utf-8'))
                assert old['checkpoint_sha256'] == sha(checkpoint)
                records.append(old)
                continue
            net = YOLO(str(checkpoint))
            size = cfg['experiments'][key]['imgsz']
            net.model.eval()
            parameters = sum(p.numel() for p in net.model.parameters())
            gflops = float(get_flops(net.model, imgsz=size))
            module = net.model.to('cuda').eval().fuse(verbose=False)
            row = dict(experiment=key, checkpoint_sha256=sha(checkpoint), precision=precision,
                       unfused_parameters=parameters, estimated_gflops=gflops if gflops > 0 else None,
                       flops_method='Ultralytics get_flops / THOP, 2*MACs, unfused model; None if unavailable',
                       imgsz=size, device=torch.cuda.get_device_name(), torch_version=torch.__version__,
                       latency=measure(module, size, 1, precision, 100, 20),
                       throughput=measure(module, size, 16, precision, 50, 10),
                       boundary='CUDA Event on default stream, final synchronize; preallocated zero tensor; '
                                'model forward includes detect head decode; excludes CPU preprocessing/H2D/NMS/IO',
                       fused=True, input_layout='NCHW', cudnn_benchmark=False, tf32=False)
            dump(path, row)
            records.append(row)
            del module, net
            torch.cuda.empty_cache()
    dump(out / 'summary.json', records)
    lines = ['# 纯 GPU 前向基准', '', '每模型对应分辨率；不包含预处理、H2D、NMS、文件 IO。', '',
             '|实验|精度|imgsz|batch=1 中位数/ms|P95/ms|batch=16 images/s|',
             '|---|---|---:|---:|---:|---:|']
    with (out / 'summary.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['experiment', 'precision', 'imgsz', 'median_ms_b1', 'p95_ms_b1', 'images_per_second_b16'])
        for r in records:
            values = [r['experiment'], r['precision'], r['imgsz'], r['latency']['median_batch_ms'],
                      r['latency']['p95_batch_ms'], r['throughput']['images_per_second']]
            writer.writerow(values)
            lines.append(f'|{values[0]}|{values[1]}|{values[2]}|{values[3]:.3f}|{values[4]:.3f}|{values[5]:.2f}|')
    (out / 'SUMMARY.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    verify_source()

if __name__ == '__main__':
    main()
