"""Leakage/sealing boundaries; no real independent answer is ever opened."""
import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from src.task06_forecasting.common import sha
from src.task06_forecasting.electricity import recursive,seasonal_scale,require_sealed,rolling_batch_size
from src.task06_forecasting.blind_electricity import independent_metrics

class HourlyBoundaries(unittest.TestCase):
    def test_timesnet_cannot_mix_chronological_origins(self):
        cfg={'batch_by_model':{'TimesNet':256,'Informer':512}}
        self.assertEqual(rolling_batch_size('TimesNet',cfg),1)
        self.assertEqual(rolling_batch_size('Informer',cfg),512)
    def test_recursive_only_appends_predictions(self):
        calls=[]
        def fake(model,history,stamps,scaler,cfg,observed):
            calls.append(list(history));return np.full(24,len(calls)*100.)
        with patch('src.task06_forecasting.electricity.infer',side_effect=fake):
            p=recursive(None,np.arange(168),'2010-05-01',50,None,{'input_size':168,'horizon':24})
        self.assertEqual(len(p),50);self.assertEqual(calls[1][-24:],[100.]*24);self.assertEqual(calls[2][-24:],[200.]*24)
    def test_mase_excludes_imputed_pairs(self):
        y=np.arange(20,dtype=float);y[10]=1000;o=np.ones(20,bool);o[10]=False
        self.assertEqual(seasonal_scale(y,o,2),2.)
    def test_blind_reader_not_called_without_seal(self):
        from src.task06_forecasting.blind_electricity import main
        with patch('src.task06_forecasting.blind_electricity.require_sealed',side_effect=ValueError('not sealed')),patch('openpyxl.load_workbook') as reader:
            with self.assertRaises(ValueError):main()
            reader.assert_not_called()
    def test_corrupt_seal_fails_before_prediction_access(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'future_manifest.json';path.write_text(json.dumps({'status':'predictions_sealed'}))
            (path.parent/'future_manifest.sha256').write_text('bad hash')
            with self.assertRaises(ValueError):require_sealed(path)
    def test_independent_metrics(self):
        m=independent_metrics([1,2],[2,4],2);self.assertEqual(m['mae'],1.5);self.assertEqual(m['mase'],.75)
    def test_future_timestamp_contract(self):
        idx=pd.date_range('2010-05-01','2010-10-31 23:00',freq='h')
        self.assertEqual(len(idx),4416);self.assertIsNone(idx.tz);self.assertFalse(idx.has_duplicates)

if __name__=='__main__':unittest.main()
