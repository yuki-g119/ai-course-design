"""全部新增实验完成后才能冻结；此模块不读取 meta-test 数据。"""
from datetime import datetime,timezone
from .common import ROOT,RESULTS,read,sha
from .train import atomic_json

CORE=[(a,s,2026) for a in ['protonet','siamese','maml'] for s in [1,3]]
ADDITIONAL=[(a,s,2027 if a=='protonet_repeat' else 2026)
            for a in ['fomaml','protonet_cosine','protonet_repeat'] for s in [1,3]]
PATH=RESULTS/'freeze/stage05_manifest.json'

def verify():
    frozen=read(PATH)
    assert len(frozen['models'])==12
    for item in frozen['models']:
        assert sha(ROOT/item['checkpoint'])==item['checkpoint_sha256'],'冻结权重发生变化'
    return frozen

def create():
    models=[]
    accepted={r['run']:r['best_checkpoint_sha256'] for r in read(RESULTS/'metrics/STAGE03_RESULTS.json')['records']}
    for family,shot,seed in CORE+ADDITIONAL:
        name=f'{family}_{shot}shot_seed{seed}'
        summary=read(RESULTS/'metrics'/name/'summary.json')
        assert summary['status']=='completed' and summary['updates_completed']==3000
        assert len(summary['val_history'])==12
        path=ROOT/summary['model_checkpoint']
        if name in accepted:
            assert sha(path)==accepted[name],'阶段③已验收权重发生变化'
        models.append(dict(name=name,family=family,shot=shot,seed=seed,
            checkpoint=path.relative_to(ROOT).as_posix(),checkpoint_sha256=sha(path),
            config=summary['config'],best_step=summary['best_step'],
            meta_val_accuracy=summary['best_accuracy'],training_wall_seconds=summary['wall_seconds'],
            peak_allocated_mib=summary['peak_allocated_mib'],peak_reserved_mib=summary['peak_reserved_mib']))
    if PATH.exists():
        frozen=verify()
        assert frozen['models']==models,'禁止最终评价后替换模型'
    else:
        atomic_json(PATH,dict(status='FROZEN_BEFORE_META_TEST',frozen_at_utc=datetime.now(timezone.utc).isoformat(),
                             selection='best fixed internal meta-val accuracy only',models=models,
                             final_protocol=dict(episodes=1000,ways=5,shots=[1,3],queries_per_class=15,
                                 episode_seed=2026,bootstrap_seed=2026,bootstrap_resamples=10000,
                                 benchmark_warmup=10,benchmark_repeats=100,benchmark_precision='fp32',
                                 visualization_episode=0,first_error_episodes_per_model=2)))
    return verify()
