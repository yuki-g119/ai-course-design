"""固定阈值匹配边界，防止重复预测/类别混淆导致错误计数。"""
import unittest
from src.task03_detection.analysis_core import match, operating_metrics, confusion

class DetectionAnalysisTest(unittest.TestCase):
    def test_duplicate_predictions(self):
        r = dict(ground_truth=[[0,0,1,1,0]], predictions=[[0,0,1,1,.9,0], [0,0,1,1,.8,0]])
        m = operating_metrics([r], .25)
        self.assertEqual((m['tp'], m['fp'], m['fn']), (1,1,0))

    def test_wrong_class(self):
        r = dict(ground_truth=[[0,0,1,1,0]], predictions=[[0,0,1,1,.9,1]])
        m = operating_metrics([r], .25)
        self.assertEqual((m['tp'], m['fp'], m['fn']), (0,1,1))
        self.assertEqual(confusion([r], .25)[0,1], 1)

    def test_empty_and_threshold_boundary(self):
        r = dict(ground_truth=[[0,0,1,1,0]], predictions=[[0,0,1,1,.25,0]])
        self.assertEqual(operating_metrics([r], .25)['tp'], 1)
        self.assertEqual(operating_metrics([r], .3)['fn'], 1)
        empty = dict(ground_truth=[], predictions=[[0,0,1,1,.9,1]])
        self.assertEqual(operating_metrics([empty], .25)['fp'], 1)
        self.assertEqual(confusion([empty], .25)[4,1], 1)

if __name__ == '__main__':
    unittest.main()
