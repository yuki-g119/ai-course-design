"""验证本任务的数据隔离和类别标签，避免无效模型比较。"""
import unittest
from pathlib import Path
import yaml
from src.task01_classification.data import collect,split
from src.task01_classification.train import ROOT

class DataProtocolTest(unittest.TestCase):
    def test_partition(self):
        p=yaml.safe_load((ROOT/'configs/paths.local.yaml').read_text(encoding='utf-8'))
        samples,test=collect(Path(p['legacy_parts_root']))
        tr,va=split(samples,2026)
        self.assertFalse(set(tr)&set(va))
        self.assertEqual(len(set(tr)|set(va)),len(samples))
        self.assertEqual({samples[i][1] for i in tr},set(range(14)))
        self.assertEqual({samples[i][1] for i in va},set(range(14)))
        self.assertEqual([int(p.stem) for p in test],list(range(360)))
        self.assertEqual(list(tr),list(split(samples,2026)[0]))

if __name__=='__main__': unittest.main()
