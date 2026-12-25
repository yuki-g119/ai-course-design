"""重复标注匹配与坐标统计边界，不涉及训练或测试集性能。"""
import unittest
import numpy as np
from src.task03_detection.review_duplicates import iou,match_boxes,severity

class DuplicateReviewTest(unittest.TestCase):
    def test_iou_identity_disjoint(self):
        b=np.array([.5,.5,.2,.2])
        self.assertAlmostEqual(iou(b,b),1.)
        self.assertEqual(iou(b,np.array([.1,.1,.05,.05])),0.)
    def test_reordered_same_class_instances(self):
        rows=[(0,np.array([.5,.5,.2,.2])),(0,np.array([.2,.2,.1,.1]))]
        matches=match_boxes(rows,rows[::-1])
        self.assertEqual([r['row_b'] for r in matches],[2,1])
        self.assertTrue(all(r['iou']==1 and r['max_abs_delta']==0 for r in matches))
    def test_class_mismatch_rejected(self):
        with self.assertRaises(ValueError):match_boxes([(0,np.array([.5,.5,.2,.2]))],[(1,np.array([.5,.5,.2,.2]))])
    def test_rmse_and_thresholds(self):
        a=np.array([.5,.5,.2,.2]);b=a+np.array([.01,0,0,0])
        match=match_boxes([(0,a)],[(0,b)])[0]
        self.assertAlmostEqual(match['max_abs_delta'],.01)
        self.assertAlmostEqual(match['rmse_xywh'],.005)
        self.assertEqual(severity(0,1),'rounding_like')
        self.assertEqual(severity(.04,.95),'review_required')
if __name__=='__main__':unittest.main()
