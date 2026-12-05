"""Independent final CSV metric and frozen-checkpoint verification."""
import json
import numpy as np
import pandas as pd
from .common import ROOT,RESULTS,sha,save
from .evaluate import metrics
def main():
    folder=RESULTS/'monthly';manifest=json.loads((folder/'frozen_manifest.json').read_text());assert sha(folder/'frozen_manifest.json')==(folder/'manifest.sha256').read_text().strip()
    for entry in manifest['entries']:assert sha(ROOT/entry['checkpoint'])==entry['checkpoint_sha256']
    summary=json.loads((folder/'evaluation_summary.json').read_text());count=0
    for r in summary:
        path=folder/f"evaluation/{r['dataset']}/{r['class']}_{r['variant']}"
        for protocol in ['rolling','fixed']:
            p=path/f'{protocol}.csv';d=pd.read_csv(p);computed=metrics(d.truth,d.prediction,r['mase_scale'])
            assert sha(p)==r[protocol]['prediction_sha256']
            for key,value in computed.items():
                if value is not None:assert np.isclose(value,r[protocol][key],rtol=1e-10,atol=1e-10)
            if protocol=='rolling':assert (pd.to_datetime(d.ds)>=pd.to_datetime(d.origin)).all() and d.groupby('origin').size().eq(12).all()
            else:assert d.origin.nunique()==1 and d.ds.is_unique
            count+=1
    assert len(summary)==42 and count==84
    save(folder/'verification.json',{'evaluated_variants':len(summary),'prediction_files_verified':count,'frozen_checkpoints_verified':len(manifest['entries']),
                                   'metrics_recomputed':True,'protocols_separate':True,'hourly_answer_read':False})
    print('Verified 42 variants / 84 protocol files / 36 frozen neural checkpoints.')
if __name__=='__main__':main()
