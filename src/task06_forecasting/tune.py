"""Five-trial bounded Optuna studies; internal validation only."""
import argparse,gc,json,time,traceback
import optuna,torch
from optuna.distributions import CategoricalDistribution,FloatDistribution
from .common import ROOT,RESULTS,save
from .monthly import settings
from .train import fit

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--dataset');parser.add_argument('--model');args=parser.parse_args()
    torch.set_num_threads(4);cfg=settings();search=cfg['search'];out=RESULTS/'tuning/monthly';out.mkdir(parents=True,exist_ok=True)
    expected=[ROOT/f'runs/task06_forecasting/monthly/baseline/{d}/{n}/result.json' for d in cfg['datasets'] for n in cfg['models']]
    if not all(p.exists() for p in expected):raise RuntimeError('All 18 baselines must finish before any search')
    for dataset in cfg['datasets']:
        if args.dataset and dataset!=args.dataset:continue
        for name in cfg['models']:
            if args.model and args.model!=name:continue
            directory=out/dataset/name;directory.mkdir(parents=True,exist_ok=True)
            if (directory/'result.json').exists():continue
            baseline=json.loads((ROOT/f'runs/task06_forecasting/monthly/baseline/{dataset}/{name}/result.json').read_text())
            distributions={'input_size':CategoricalDistribution(search['input_sizes']),
                'learning_rate':FloatDistribution(search['learning_rate_low'],search['learning_rate_high'],log=True)}
            if name!='DLinear':distributions['hidden_size']=CategoricalDistribution(search['hidden_sizes'])
            storage='sqlite:///'+str((directory/'study.sqlite3').resolve()).replace('\\','/')
            study=optuna.create_study(study_name=dataset+'_'+name,direction='minimize',storage=storage,load_if_exists=True,
                sampler=optuna.samplers.TPESampler(seed=cfg['seed']),
                pruner=optuna.pruners.MedianPruner(n_startup_trials=search['pruner_startup_trials'],n_warmup_steps=search['pruner_warmup_steps']))
            if not study.trials:
                # Explicitly reuse the measured baseline as trial 0, not a new training run.
                study.add_trial(optuna.trial.create_trial(params={k:baseline['parameters'][k] for k in distributions},distributions=distributions,
                    value=baseline['validation_mae'],intermediate_values={r['step']:r['validation_mae'] for r in baseline['history']},
                    user_attrs={'source':'reused_baseline_no_new_training','run_tag':'baseline','best_step':baseline['best_step']}))
            previous=sum(t.duration.total_seconds() for t in study.trials if t.duration is not None and t.number!=0)
            remaining=max(0,search['study_seconds']-previous);started=time.monotonic()
            def objective(trial):
                params={'input_size':trial.suggest_categorical('input_size',search['input_sizes']),
                        'learning_rate':trial.suggest_float('learning_rate',search['learning_rate_low'],search['learning_rate_high'],log=True),
                        'hidden_size':trial.suggest_categorical('hidden_size',search['hidden_sizes']) if name!='DLinear' else 64}
                tag=f'tuning/trial_{trial.number}';trial.set_user_attr('run_tag',tag)
                deadline=min(started+remaining,time.monotonic()+search['trial_seconds'])
                try:
                    r=fit(dataset,name,params,tag,trial=trial,deadline=deadline)
                    trial.set_user_attr('best_step',r['best_step']);return r['validation_mae']
                except optuna.TrialPruned:raise
                except Exception:
                    text=traceback.format_exc();trial.set_user_attr('failure',text)
                    save(directory/f'trial_{trial.number}_failure.json',{'traceback':text});raise
                finally:gc.collect();torch.cuda.empty_cache()
            study.optimize(objective,n_trials=max(0,search['max_trials']-len(study.trials)),timeout=remaining,
                           catch=(ValueError,RuntimeError),gc_after_trial=True)
            best=study.best_trial
            selected_tag=best.user_attrs['run_tag'];selected=ROOT/f'runs/task06_forecasting/monthly/{selected_tag}/{dataset}/{name}/result.json'
            result={'dataset':dataset,'class':name,'course_name':cfg['course_names'][name],'best_trial':best.number,
                    'best_params':{**best.params,'hidden_size':best.params.get('hidden_size',64)},'validation_mae':best.value,
                    'selected_run':str(selected.relative_to(ROOT)),'max_trials':search['max_trials'],'study_seconds_limit':search['study_seconds'],
                    'trial_seconds_limit':search['trial_seconds'],'baseline_reused_as_trial_zero':True,'test_used':False,
                    'search_space':{k:optuna.distributions.distribution_to_json(v) for k,v in distributions.items()},
                    'trials':[{'number':t.number,'state':t.state.name,'value':t.value,'params':t.params,
                               'seconds':t.duration.total_seconds() if t.duration else 0.,'user_attrs':t.user_attrs,
                               'intermediate_validation_mae':t.intermediate_values} for t in study.trials]}
            save(directory/'result.json',result);print('STUDY COMPLETE',dataset,name,best.number,best.value,flush=True)
if __name__=='__main__':main()
