"""最终评测累计矩阵与拒识口径的独立合成校验。"""
import unittest
import numpy as np
from src.task04_segmentation.evaluate import summarize_reject
from src.task04_segmentation.sam_infer import semantic_prompt_metrics

class FinalMetrics(unittest.TestCase):
    def test_reject_is_false_negative_not_ignore(self):
        t=np.array([[0,0,1,255]]);p=np.array([[0,255,1,7]])
        a=semantic_prompt_metrics(p,t);b=summarize_reject(a['confusion_with_reject'])
        self.assertAlmostEqual(b['pixel_accuracy'],2/3)
        self.assertAlmostEqual(b['miou'],.75)
        self.assertEqual(b['valid_pixels'],3)
        self.assertEqual(b['per_class_iou'][:2],[.5,1.])
    def test_accumulate_before_ratios(self):
        a=np.zeros((8,9),dtype=int);a[0,0]=1
        b=np.zeros((8,9),dtype=int);b[0,8]=9
        d=summarize_reject(a+b)
        self.assertAlmostEqual(d['miou'],.1);self.assertAlmostEqual(d['macro_dice'],2/11)
        self.assertAlmostEqual(d['valid_gt_uncovered_fraction'],.9)
    def test_invalid_prediction_rejected(self):
        with self.assertRaises(ValueError):semantic_prompt_metrics(np.array([[8]]),np.array([[0]]))

if __name__=='__main__':unittest.main()
