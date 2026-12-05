"""Refit baseline/tuned choices on full development, freeze before any test score."""
import gc,json,time
import numpy as np
import torch
from .common import ROOT,RESULTS,save,sha
from .monthly import settings,development,seed,model_for,forward
from .data import PrefixScaler,windows

def main():
    cfg=settings();out=RESULTS/'monthly';out.mkdir(parents=True,exist_ok=True)
    if (out/'frozen_manifest.json').exists():print('Monthly manifest already frozen');return
    torch.set_num_threads(4);entries=[]
    for dataset in cfg['datasets']:
        frame,split,source=development(dataset)
        for name in cfg['models']:
            base_path=ROOT/f'runs/task06_forecasting/monthly/baseline/{dataset}/{name}/result.json'
            tuning=json.loads((RESULTS/f'tuning/monthly/{dataset}/{name}/result.json').read_text())
            for variant,path in [('baseline',base_path),('tuned',ROOT/tuning['selected_run'])]:
                selected=json.loads(path.read_text());params=selected['parameters'];steps=selected['best_step']
                assert sha(source)==selected['source_sha256'],'Monthly source changed since selection'
                directory=ROOT/f'runs/task06_forecasting/monthly/refit/{variant}/{dataset}/{name}';directory.mkdir(parents=True,exist_ok=True)
                checkpoint=directory/'model.pt';record=directory/'result.json'
                if record.exists():
                    entries.append(json.loads(record.read_text()));continue
                seed(cfg['seed']);scaler=PrefixScaler.fit(frame.y.to_numpy());x,y,bounds=windows(scaler.transform(frame.y),params['input_size'],12,params['input_size'],len(frame))
                x=torch.tensor(x,device='cuda');y=torch.tensor(y,device='cuda');model,kwargs=model_for(name,params)
                optimizer=torch.optim.AdamW(model.parameters(),lr=params['learning_rate'],weight_decay=cfg['weight_decay'],fused=True)
                torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
                for step in range(steps):
                    model.train();ids=torch.randint(len(x),(cfg['windows_batch_size'],),device='cuda');optimizer.zero_grad(set_to_none=True)
                    loss=torch.nn.functional.l1_loss(forward(model,x[ids]),y[ids])
                    if not torch.isfinite(loss):raise ValueError('Nonfinite refit loss')
                    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
                torch.cuda.synchronize();seconds=time.perf_counter()-start
                torch.save({'state_dict':model.state_dict(),'scaler':scaler.__dict__,'params':params,'kwargs':kwargs},checkpoint)
                r={'dataset':dataset,'class':name,'course_name':cfg['course_names'][name],'variant':variant,'params':params,'refit_steps':steps,
                   'selection_validation_mae':selected['validation_mae'],'checkpoint':str(checkpoint.relative_to(ROOT)),
                   'checkpoint_sha256':sha(checkpoint),'source_sha256':sha(source),'development_n':len(frame),
                   'mase_scale':float(np.abs(frame.y.to_numpy()[12:]-frame.y.to_numpy()[:-12]).mean()),'refit_seconds':seconds,
                   'refit_peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,'refit_peak_reserved_mib':torch.cuda.max_memory_reserved()/2**20,
                   'selected_from':str(path.relative_to(ROOT)),'test_used_for_selection':False}
                save(record,r);entries.append(r);print('REFIT',dataset,name,variant,steps,flush=True)
                del model,optimizer,x,y;gc.collect();torch.cuda.empty_cache()
    manifest={'entries':entries,'statistical_baselines':['Naive','SeasonalNaive'],'seasonal_period':12,
              'rolling_protocol':'origins every month with complete 12-step horizon; metrics pooled over origin-target pairs',
              'fixed_protocol':'one fixed initial origin, recursive 12-step blocks using predictions only; not a direct 250-output head',
              'all_hyperparameters_frozen_before_test':True,'final_evaluation_batch':64,'seed':2026}
    save(out/'frozen_manifest.json',manifest);(out/'manifest.sha256').write_text(sha(out/'frozen_manifest.json'))
if __name__=='__main__':main()
