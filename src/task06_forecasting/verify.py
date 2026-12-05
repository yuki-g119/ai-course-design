"""Independent saved-prediction checks. Reads no target answer workbook."""
import json
import numpy as np
import pandas as pd
from .common import ROOT,RESULTS,save,sha
from .smoke import scores
def main():
    hashes=json.loads((RESULTS/'audit/original_hashes.json').read_text(encoding='utf8'))
    for p,digest in hashes.items():assert sha(ROOT/p)==digest
    recorded=json.loads((RESULTS/'metrics/smoke.json').read_text())
    checks={}
    for dataset,result in recorded.items():
        pred=pd.read_csv(RESULTS/f'predictions/smoke_{dataset}.csv');observed=pred.observed.astype(bool)
        split=json.loads((RESULTS/f'splits/{dataset}.json').read_text())
        assert pd.Timestamp(result['forecast_origin'])==pd.Timestamp(split['validation_first'])
        assert result['scaler']['fitted_rows']==split['internal_train_n']
        assert pd.Timestamp(result['last_train_time'])<pd.to_datetime(pred.ds).min()
        assert pd.to_datetime(pred.ds).max()<pd.Timestamp(split['test_first'])
        assert len(pred)==result['horizon'] and pred.ds.is_unique
        for model in ['naive','dlinear_smoke']:
            recomputed=scores(pred.loc[observed,'truth'],pred.loc[observed,model])
            for metric,value in recomputed.items():assert np.isclose(value,result['metrics_recomputed_from_saved_predictions'][model][metric],rtol=1e-10,atol=1e-10)
        checks[dataset]={'predictions_aligned':True,'test_scored':False,'metric_recomputation_passed':True,'original_unchanged':True}
    interfaces=json.loads((RESULTS/'metrics/interface_smoke.json').read_text())
    assert len(interfaces)==9 and all(r['status']=='passed' and r['save_reload_equal'] for r in interfaces.values())
    save(RESULTS/'audit/smoke_verification.json',{'datasets':checks,'interface_cases_passed':len(interfaces),'answer_values_used':False})
    print('Verified 4 prediction files, 9 interfaces and all original CSV hashes.')
if __name__=='__main__':main()
