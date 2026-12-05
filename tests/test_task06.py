"""Boundary tests focus on future leakage, gaps and timestamp alignment."""
import unittest
import numpy as np
import pandas as pd
import torch
from src.task06_forecasting.data import PrefixScaler,causal_hourly,windows,calendar_features
from src.task06_forecasting.splits import boundary,count_windows
from src.task06_forecasting.models import DLinearSmoke

class TimeSeriesBoundaries(unittest.TestCase):
    def test_fixed_origin_uses_predictions_not_future_truth(self):
        from src.task06_forecasting.evaluate import recursive_blocks,seasonal_naive
        history=np.arange(24,dtype=float)
        result=recursive_blocks(history,29,12,seasonal_naive)
        np.testing.assert_array_equal(result,np.resize(history[-12:],29))
        self.assertEqual(len(result),29)
    def test_native_library_window_contract(self):
        from src.task06_forecasting.monthly import window_batch
        b=window_batch(torch.ones(3,24))
        self.assertEqual(b['insample_y'].shape,(3,24,1))
        self.assertNotIn('outsample_y',b)
        self.assertIsNone(b['futr_exog'])
    def test_seasonal_mase_and_protocol_pair_count(self):
        from src.task06_forecasting.evaluate import metrics
        r=metrics([1,2],[2,4],2.)
        self.assertAlmostEqual(r['mae'],1.5);self.assertAlmostEqual(r['mase'],.75)
        self.assertEqual(len(range(115,144-12+1))*12,216)
        self.assertEqual(len(range(260,325-12+1))*12,648)
        self.assertEqual(len(range(1000,1250-12+1))*12,2868)
    def test_monthly_counts(self):
        self.assertEqual([boundary(n) for n in [144,325,1250]],[115,260,1000])
    def test_window_labels_do_not_cross_boundary(self):
        x,y,bounds=windows(np.arange(40),8,4,8,30)
        self.assertEqual(len(x),count_windows(30,8,4))
        self.assertTrue(all(b<=30 for a,b in bounds));self.assertEqual(y[-1,-1],29)
        with self.assertRaises(ValueError):windows(np.arange(8),8,4,0,8)
    def test_causal_gap_fill_not_future_interpolation(self):
        d=pd.DataFrame({'ds':pd.to_datetime(['2020-01-01 01:00','2020-01-01 03:00']),'y':[10.,100.]})
        x=causal_hourly(d)
        self.assertEqual(x.ds.min(),d.ds.min());self.assertEqual(x.y.iloc[1],10.);self.assertFalse(x.observed.iloc[1])
        d.loc[d.index[-1],'y']=9999.;self.assertEqual(causal_hourly(d).y.iloc[1],10.)
    def test_scaler_prefix_and_inverse(self):
        x=np.array([1.,2.,3.,10000.]);s=PrefixScaler.fit(x[:3]);self.assertEqual(s.mean,2.)
        np.testing.assert_allclose(s.inverse(s.transform(x)),x)
    def test_model_backward_shape_and_calendar(self):
        model=DLinearSmoke(24,12);x=torch.randn(4,24);y=model(x);self.assertEqual(y.shape,(4,12));y.square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        f=calendar_features(pd.date_range('2010-05-01',periods=4416,freq='h'));self.assertEqual(f.shape,(4416,6));self.assertTrue(np.isfinite(f).all())
if __name__=='__main__':unittest.main()
