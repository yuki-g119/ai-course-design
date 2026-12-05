"""One-shot independent evaluator. Reader imports occur only after seal checks."""
import json
from datetime import datetime,timezone
import numpy as np
import pandas as pd
from .common import ROOT,save,sha
from .electricity import OUT,require_sealed

def independent_metrics(y,p,scale):
    y=np.asarray(y,float);p=np.asarray(p,float)
    assert len(y)==len(p) and len(y)>0 and np.isfinite(y).all() and np.isfinite(p).all()
    residual=p-y;absolute=np.abs(residual)
    return {'mae':float(np.mean(absolute)),'rmse':float(np.sqrt(np.mean(residual**2))),
            'smape_percent':float(np.mean(200*absolute/np.maximum(np.abs(y)+np.abs(p),1e-8))),
            'mase':float(np.mean(absolute)/scale)}

def verify_history():
    selection=json.loads((OUT/'selection.json').read_text(encoding='utf8'));checked=0
    for row in selection['results']:
        for protocol in ['rolling','fixed']:
            path=OUT/f"historical/{row['class']}/{protocol}.csv";assert sha(path)==row[protocol]['sha256']
            frame=pd.read_csv(path);valid=frame.observed.to_numpy(bool)
            m=independent_metrics(frame.truth.to_numpy()[valid],frame.prediction.to_numpy()[valid],row['mase_scale'])
            for key,value in m.items():np.testing.assert_allclose(value,row[protocol][key],rtol=1e-10,atol=1e-8)
            checked+=1
    save(OUT/'historical_verification.json',{'files':checked,'metrics_recomputed':True,'answer_read':False})

def main():
    manifest=require_sealed()  # must fail before any reader or answer path access
    result_path=OUT/'blind_results.json'
    if result_path.exists():
        prior=json.loads(result_path.read_text(encoding='utf8'))
        assert prior['manifest_sha256']==sha(OUT/'future_manifest.json')
        print('Blind results already sealed; reusing without reopening answers.',flush=True);return
    verify_history()
    precheck=json.loads((OUT/'preblind_verification.json').read_text())
    assert precheck['manifest_sha256']==sha(OUT/'future_manifest.json') and precheck['answer_read'] is False
    figures=json.loads((OUT/'historical_figures_seal.json').read_text())
    for item in figures['files']:assert sha(ROOT/item['path'])==item['sha256']
    # Exclusive persistent marker: an interrupted blind read may not be silently retried.
    lock=OUT/'blind_read_started.json'
    with lock.open('x',encoding='utf8') as file:
        json.dump({'manifest_sha256':sha(OUT/'future_manifest.json'),'status':'single_read_started','utc':datetime.now(timezone.utc).isoformat()},file)
    from openpyxl import load_workbook
    answer=ROOT/'数据/决赛答案.xlsx'
    answer_hash=sha(answer);book=load_workbook(answer,read_only=True,data_only=True)
    try:
        rows=book[book.sheetnames[0]].iter_rows(values_only=True);header=next(rows)
        ti=header.index('Datetime');yi=header.index('Electricity_consumption');pairs=[];blank=0
        for row in rows:
            if row[ti] is None:blank+=1;continue
            stamp=pd.Timestamp(row[ti])
            if pd.Timestamp(manifest['config']['future_start'])<=stamp<=pd.Timestamp(manifest['config']['future_end']):
                pairs.append((stamp,float(row[yi])))
    finally:book.close()
    truth=pd.DataFrame(pairs,columns=['ds','truth']).sort_values('ds').reset_index(drop=True)
    expected=pd.date_range(manifest['config']['future_start'],manifest['config']['future_end'],freq='h')
    assert pd.DatetimeIndex(truth.ds).equals(expected) and len(truth)==4416 and np.isfinite(truth.truth).all()
    # Save the one-read truth snapshot for labelled post-blind visualizations/recomputation.
    truth_path=OUT/'blind_truth_snapshot.csv';truth.to_csv(truth_path,index=False)
    results=[]
    for entry in manifest['entries']:
        pred=pd.read_csv(ROOT/entry['prediction']);assert pd.DatetimeIndex(pd.to_datetime(pred.ds)).equals(expected)
        score=independent_metrics(truth.truth,pred.prediction,manifest['mase_scale'])
        results.append({'class':entry['class'],'representative':entry['representative'],**score,'prediction_sha256':entry['prediction_sha256']})
    result={'status':'completed_single_blind_read','manifest_sha256':sha(OUT/'future_manifest.json'),
            'answer_sha256':answer_hash,'truth_snapshot_sha256':sha(truth_path),'blank_timestamp_rows_skipped':blank,
            'rows':4416,'start':str(expected[0]),'end':str(expected[-1]),'mase_period':168,'mase_scale':manifest['mase_scale'],
            'results':results,'selection_changed_after_blind':False,'representative':manifest['representative']}
    save(result_path,result);save(OUT/'blind_read_completed.json',{'results_sha256':sha(result_path)})
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()
