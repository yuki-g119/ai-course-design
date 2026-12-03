"""独立GPU前向计时；输入已驻留GPU，不含读取、预处理与传输。"""
import argparse,json
import numpy as np
import torch
from .models import build
from .train import ROOT

def main():
    p=argparse.ArgumentParser(); p.add_argument('--experiment',required=True); p.add_argument('--model',required=True); p.add_argument('--batch-size',type=int,default=1); p.add_argument('--warmup',type=int,default=30); p.add_argument('--repeats',type=int,default=100); p.add_argument('--fp16',action='store_true'); args=p.parse_args()
    if min(args.batch_size,args.warmup,args.repeats)<1: raise ValueError('计时参数必须为正整数')
    torch.set_num_threads(4)
    model=build(args.model,False).cuda().eval()
    model.load_state_dict(torch.load(ROOT/'runs/task01'/args.experiment/'best.pth',weights_only=True,map_location='cuda'))
    x=torch.randn(args.batch_size,3,224,224,device='cuda')
    times=[]
    with torch.inference_mode(),torch.autocast('cuda',enabled=args.fp16,dtype=torch.float16):
        for _ in range(args.warmup): model(x)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        for _ in range(args.repeats):
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record(); model(x); end.record(); end.synchronize(); times.append(start.elapsed_time(end))
    result={'experiment':args.experiment,'protocol':'GPU forward only; resident synthetic input; eager; batch latency','batch_size':args.batch_size,'resolution':[224,224],'precision':'AMP-fp16' if args.fp16 else 'fp32','warmup':args.warmup,'repeats':args.repeats,'median_batch_ms':float(np.median(times)),'p95_batch_ms':float(np.percentile(times,95)),'images_per_second':1000*args.batch_size/float(np.mean(times)),'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,'gpu':torch.cuda.get_device_name(0),'torch':torch.__version__}
    dest=ROOT/'results/task01_classification/metrics'/f'benchmark_{args.experiment}_b{args.batch_size}_{result["precision"]}.json'
    dest.write_text(json.dumps(result,indent=2),encoding='utf-8'); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
