"""单卡空闲后才允许执行；少量优化步骤仅用于工程测量，不做正式训练。"""
import argparse
import contextlib
import itertools
import json
import subprocess
import time
import torch
from .common import RESULTS,write
from .episodes import EpisodeSampler
from .data import load_episode
from .models.maml import MAML
from .models.siamese import Siamese
from .models.protonet import ProtoNet

def idle_status():
    # 两次闸门：训练命令行与显存/利用率；不终止任何其他进程。
    command="Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | Where-Object {$_.CommandLine -match 'task03_detection[.]train|task05_generation.*train|task05_generation.*stage'} | Select-Object -ExpandProperty ProcessId"
    proc=subprocess.run(['powershell','-NoProfile','-Command',command],capture_output=True,text=True)
    gpu=subprocess.run(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True)
    if proc.returncode or gpu.returncode:return False,{'reason':'无法可靠检查占用，安全跳过'}
    lines=gpu.stdout.strip().splitlines()
    if not lines:return False,{'reason':'没有可核验 GPU'}
    memory,util=[int(x.strip()) for x in lines[0].split(',')]
    info={'existing_training_pids':proc.stdout.strip().splitlines(),'memory_used_mib':memory,'utilization_percent':util}
    return not proc.stdout.strip() and memory<512 and util<5,info

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--repeats',type=int,default=3)
    args=parser.parse_args();assert args.repeats>=1
    idle,info=idle_status()
    if not idle:
        write(RESULTS/'probe/status.json',dict(status='deferred_gpu_busy',occupancy=info))
        print('GPU 忙或检查不可靠；未启动探测。',info);return
    assert torch.cuda.is_available()
    torch.set_num_threads(2);torch.manual_seed(2026)
    sampler=EpisodeSampler(seed=2026)
    # 仅使用内部训练图；计时排除图像读取与 CPU->GPU 拷贝。
    cpu_tasks=[load_episode(sampler.sample(i),3) for i in range(4)]
    tasks=[tuple(x.cuda() for x in t) for t in cpu_tasks]
    rows=[]
    for cls in [Siamese,ProtoNet,MAML]:
        for mb,steps,precision in itertools.product([1,2,4],[1,3,5] if cls==MAML else [0],['fp32','amp_bf16']):
            m=None
            row={'algorithm':cls.__name__,'shot':3,'meta_batch':mb,'inner_steps':steps,
                 'precision':precision,'channels':32,'repeats':args.repeats,'engineering_only':True}
            row['warmup_steps']=1
            try:
                if precision=='amp_bf16' and not torch.cuda.is_bf16_supported():
                    row['status']='unsupported_bf16';continue
                m=cls(channels=32).cuda()
                optimizer=torch.optim.Adam(m.parameters(),lr=0.001)
                row['optimizer']='Adam (engineering only, lr=0.001)'
                row['timing_boundary']='预加载 3-shot episode；含内外循环前后向和 Adam.step，不含读图与传输'
                def step():
                    optimizer.zero_grad(set_to_none=True)
                    for t in tasks[:mb]:
                        ctx=torch.autocast('cuda',dtype=torch.bfloat16) if precision=='amp_bf16' else contextlib.nullcontext()
                        with ctx:
                            loss=m.loss(*t,steps=steps) if cls==MAML else m.loss(*t)
                            loss=loss/mb
                        assert torch.isfinite(loss)
                        loss.backward()
                    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
                    optimizer.step()
                step();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                begin=time.perf_counter()
                for _ in range(args.repeats):step()
                torch.cuda.synchronize();elapsed=time.perf_counter()-begin
                row.update(status='passed',seconds_per_task=elapsed/(mb*args.repeats),
                    peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                    peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
            except Exception as exc:
                row.update(status='failed',error=repr(exc))
            finally:
                rows.append(row);write(RESULTS/'probe/results.json',rows)
                if m is not None:del m
                if 'optimizer' in locals():del optimizer
                torch.cuda.empty_cache()
    write(RESULTS/'probe/status.json',dict(status='completed',initial_occupancy=info,cases=len(rows)))
    print(json.dumps(rows,indent=2))

if __name__=='__main__':main()
