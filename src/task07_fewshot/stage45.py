"""阶段④全部训练完成 -> 冻结 -> 阶段⑤统一盲测/基准/可视化。

任一步出错即保留错误并停止，不绕过冻结闸门、不静默修改参数。
"""
import time
import traceback
import torch
from .common import RESULTS
from .train import atomic_json,run_one
from .cache import DevelopmentCache
from .safety import gpu_idle
from .freeze import ADDITIONAL,create,verify,PATH

def main():
    path=RESULTS/'stage45_status.json'
    if PATH.exists():
        # 冻结后只允许跳过已完成训练并恢复评价，不允许重新启动新增训练。
        from .common import read
        verify()
        for family,shot,seed in ADDITIONAL:
            saved=read(RESULTS/'metrics'/f'{family}_{shot}shot_seed{seed}'/'summary.json')
            assert saved['status']=='completed' and saved['updates_completed']==3000
    idle,occupancy=gpu_idle()
    if not idle:
        atomic_json(path,dict(status='deferred_gpu_busy',occupancy=occupancy))
        print('GPU busy: no training or evaluation started',occupancy,flush=True);return
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    state=dict(status='stage04_training',initial_occupancy=occupancy,completed_additional_runs=[],meta_test_started=False)
    atomic_json(path,state);begin=time.perf_counter()
    try:
        cache=DevelopmentCache()
        for family,shot,seed in ADDITIONAL:
            state['current_run']=f'{family}_{shot}shot_seed{seed}';atomic_json(path,state)
            result=run_one(cache,family,shot)
            state['completed_additional_runs'].append(dict(name=result['run'],best_accuracy=result['best_accuracy'],
                best_step=result['best_step'],wall_seconds=result['wall_seconds'],
                peak_allocated_mib=result['peak_allocated_mib'],peak_reserved_mib=result['peak_reserved_mib']))
            atomic_json(path,state);torch.cuda.empty_cache()
        atomic_json(RESULTS/'metrics/STAGE04_RESULTS.json',state['completed_additional_runs'])
        del cache;torch.cuda.empty_cache()
        create()  # 冻结成功前，下面模块不生成/读取最终 episode。
        state.update(status='stage05_evaluating',meta_test_started=True);atomic_json(path,state)
        from .test_protocol import TestCache
        from .evaluate import run as evaluate
        cache=TestCache();evaluate(cache)
        state['status']='stage05_benchmark';atomic_json(path,state)
        from .benchmark import run as benchmark
        benchmark(cache)
        state['status']='stage05_visualizing';atomic_json(path,state)
        from .visualize import run as visualize
        visualize(cache)
        verify()
        from .final_summary import run as summarize
        summarize()
        state.update(status='completed',wall_seconds=time.perf_counter()-begin)
        atomic_json(path,state)
        print('STAGE04_AND_05_COMPLETED',flush=True)
    except BaseException as exc:
        state.update(status='failed',error=repr(exc),elapsed_seconds=time.perf_counter()-begin)
        atomic_json(path,state)
        (RESULTS/'stage45_failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
        raise

if __name__=='__main__':main()
