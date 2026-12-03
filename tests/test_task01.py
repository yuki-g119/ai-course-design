"""验证本任务的数据隔离和类别标签，避免无效模型比较。"""
import unittest
from pathlib import Path
import yaml
import tempfile,csv
import torch
from torch.utils.data import DataLoader,TensorDataset
from src.task01_classification.appendix_core import fit_core
from src.task01_classification.submission import validate
from src.task01_classification.data import Letterbox
from PIL import Image
from src.task01_classification.data import collect,split
from src.task01_classification.train import ROOT

class DataProtocolTest(unittest.TestCase):
    def test_appendix_core_is_executable(self):
        # 合成数据只作代码测试，不写入任何课程实验指标。
        torch.manual_seed(7)
        x=torch.randn(28,4); y=torch.arange(14).repeat(2)
        loader=DataLoader(TensorDataset(x,y,torch.arange(28)),batch_size=14)
        model=torch.nn.Linear(4,14)
        trained,score=fit_core(model,loader,loader,[2]*14,epochs=1)
        self.assertIs(trained,model)
        self.assertTrue(0<=score<=1)
        self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))
    def test_letterbox_preserves_geometry(self):
        # 2:1红色矩形应居中变为224x112，不能被拉伸为正方形。
        result=Letterbox()(Image.new('RGB',(400,200),'red'))
        self.assertEqual(result.size,(224,224))
        self.assertEqual(result.getpixel((112,112)),(255,0,0))
        self.assertEqual(result.getpixel((112,0)),(124,116,104))
        self.assertEqual(result.getpixel((0,56)),(255,0,0))
    def test_submission_rejects_invalid_labels_and_order(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'test.csv'
            p.write_text('number,label\n0,13\n1,0\n',encoding='utf-8')
            self.assertTrue(validate(p,range(2))['valid'])
            for text in ['number,label\n1,0\n0,13\n','number,label\n0,14\n1,0\n','number,label,true_label\n0,1,1\n']:
                p.write_text(text,encoding='utf-8')
                with self.assertRaises(ValueError): validate(p,range(2))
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
