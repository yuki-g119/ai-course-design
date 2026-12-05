"""Independent checks from sealed predictions and the one-read truth snapshot."""
import argparse,json
from datetime import datetime,timezone
import numpy as np
import pandas as pd
from .common import ROOT,save,sha
from .electricity import OUT,require_sealed,historical
from .blind_electricity import verify_history,independent_metrics

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--pre-blind',action='store_true');args=parser.parse_args()
    m=require_sealed();verify_history();frame,split,source=historical();assert sha(source)==m['source_sha256']
    selection=json.loads((OUT/'selection.json').read_text(encoding='utf8'))
    timesnet=next(r for r in selection['results'] if r['class']=='TimesNet');assert timesnet['timesnet_rolling_origin_batch']==1
    checkpoints=0
    for stage in ['training','historical_refits']:
        for row in selection[stage].values():
            assert sha(ROOT/row['checkpoint'])==row['checkpoint_sha256'];checkpoints+=1
    assert all(e['extreme_count']==0 for e in m['entries']),'Flagged future extremes need disclosure before scoring, never clipping'
    r={'utc':datetime.now(timezone.utc).isoformat(),'manifest_sha256':sha(OUT/'future_manifest.json'),
       'prediction_files':len(m['entries']),'rows_each':4416,'historical_checkpoint_hashes_verified':checkpoints,
       'final_checkpoint_hashes_verified':sum(bool(e['checkpoint']) for e in m['entries']),
       'historical_metrics_recomputed':True,'source_hash_unchanged':True,'timesnet_origin_batch':1,
       'code_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'src/task06_forecasting/forecast.py',ROOT/'src/task06_forecasting/electricity.py',ROOT/'configs/task06_forecasting/electricity/formal.yaml']}}
    if args.pre_blind:
        assert not (OUT/'blind_read_started.json').exists()
        figures=json.loads((OUT/'historical_figures_seal.json').read_text())
        for f in figures['files']:assert sha(ROOT/f['path'])==f['sha256']
        r.update(answer_read=False,historical_figures_verified=len(figures['files']))
        save(OUT/'preblind_verification.json',r)
    else:
        b=json.loads((OUT/'blind_results.json').read_text(encoding='utf8'));snapshot=OUT/'blind_truth_snapshot.csv';assert sha(snapshot)==b['truth_snapshot_sha256']
        truth=pd.read_csv(snapshot)
        for e in m['entries']:
            f=pd.read_csv(ROOT/e['prediction']);assert f.ds.tolist()==truth.ds.tolist()
            recomputed=independent_metrics(truth.truth,f.prediction,m['mase_scale']);saved=next(x for x in b['results'] if x['class']==e['class'])
            for key,value in recomputed.items():np.testing.assert_allclose(value,saved[key],rtol=1e-10,atol=1e-8)
        prior=json.loads((OUT/'preblind_verification.json').read_text())
        for path,digest in prior['code_sha256'].items():assert sha(ROOT/path)==digest,'Model/config changed after blind read'
        r.update(blind_metrics_recomputed=True,independent_answer_reopened=False,representative_unchanged=b['representative']==selection['representative'])
        save(OUT/'final_verification.json',r)
    print(json.dumps(r,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()
