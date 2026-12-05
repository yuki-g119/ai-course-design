"""只使用临时/合成数据验证标签与划分边界，不生成课程实验指标。"""
import tempfile,unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
from PIL import Image
from src.task04_segmentation.common import map_labels,read_mask,resize_pad
from src.task04_segmentation.splits import allocate,check_split

class SegmentationStageOne(unittest.TestCase):
    def test_sam_bf16_numpy_adapter(self):
        import torch
        from unittest.mock import MagicMock
        from src.task04_segmentation.sam_infer import predict_numpy
        predictor=MagicMock();predictor.is_image_set=True;predictor.device=torch.device('cpu');predictor.original_size=(12,16)
        predictor.transform.apply_boxes.side_effect=lambda x,size:x
        predictor.predict_torch.return_value=(torch.zeros(1,3,12,16,dtype=torch.bool),
                                              torch.ones(1,3,dtype=torch.bfloat16),torch.zeros(1,3,4,4,dtype=torch.bfloat16))
        masks,scores,low=predict_numpy(predictor,box=np.array([0,0,10,10]))
        self.assertEqual(scores.dtype,np.float32);self.assertEqual(low.dtype,np.float32);self.assertEqual(masks.shape,(3,12,16))
        with self.assertRaises(ValueError):predict_numpy(predictor,point_coords=np.array([[1,2]]))
    def test_torchvision_reference_eight_class_interface(self):
        from src.task04_segmentation.models import torchvision_reference
        model=torchvision_reference(pretrained=False)
        self.assertEqual(model.classifier[-1].out_channels,8)
    def test_ignore_gradients_and_all_ignore_loss(self):
        import torch
        from src.task04_segmentation.losses import segmentation_loss
        for weight in [0.,1.]:
            logits=torch.randn(1,8,3,4,requires_grad=True);target=torch.zeros(1,3,4,dtype=torch.long);target[:,:,2:]=255
            loss=segmentation_loss(logits,target,weight);loss.backward()
            self.assertTrue(torch.all(logits.grad[:,:,:,2:]==0));self.assertTrue(torch.isfinite(logits.grad).all())
            empty=torch.randn(1,8,2,2,requires_grad=True);segmentation_loss(empty,torch.full((1,2,2),255),weight).backward()
            self.assertTrue(torch.all(empty.grad==0))
    def test_metrics_ignore_predictions_outside_valid_region(self):
        from src.task04_segmentation.metrics import confusion,summarize
        target=np.array([[0,255],[1,255]]);a=np.array([[0,7],[1,6]]);b=np.array([[0,3],[1,2]])
        np.testing.assert_array_equal(confusion(a,target),confusion(b,target))
        result=summarize(confusion(a,target));self.assertEqual(result['valid_pixels'],2);self.assertEqual(result['miou'],1.)
    def test_original_size_restore_discards_padding(self):
        import torch
        from src.task04_segmentation.dataset import preprocess,restore_logits
        image=Image.new('RGB',(31,19),'red');raw=np.zeros((19,31),dtype=np.int16)
        for mode in ['letterbox','stretch']:
            x,y,meta=preprocess(image,raw,(64,64),mode)
            logits=torch.zeros(1,8,64,64);logits[:,2]=2
            logits[:,7]=torch.where(y==255,torch.tensor(100.),torch.tensor(0.))
            restored=restore_logits(logits,meta)
            self.assertEqual(tuple(restored.shape),(1,8,19,31));self.assertTrue(torch.all(restored.argmax(1)==2))
    def test_stage_two_dataset_refuses_test(self):
        from src.task04_segmentation.dataset import StanfordBackground
        with self.assertRaises(ValueError):StanfordBackground('test')
    def test_synthetic_audit_split_and_explicit_freeze(self):
        """完整走通临时小数据流程，不读取真实715张数据。"""
        import json,yaml
        from src.task04_segmentation import audit,splits
        from src.task04_segmentation.common import ROOT
        cfg=yaml.safe_load((ROOT/'configs/task04_segmentation/audit.yaml').read_text(encoding='utf8'))
        cfg.update(expected_images=20,targets={'train':14,'validation':2,'test':4},overlay_examples_per_class=1)
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory);data=base/'data';(data/'images').mkdir(parents=True);(data/'labels').mkdir()
            rng=np.random.default_rng(1)
            for i in range(20):
                Image.fromarray(rng.integers(0,256,(12,16,3),dtype=np.uint8)).save(data/f'images/{i:03}.jpg')
                mask=rng.integers(0,8,(12,16));mask[0,0]=-1
                np.savetxt(data/f'labels/{i:03}.regions.txt',mask,fmt='%d')
            paths={'dataset_root':data,'results_root':base/'results'}
            with patch.object(audit,'settings',return_value=(cfg,paths)),patch('sys.argv',['audit']):audit.main()
            self.assertFalse((paths['results_root']/'audit/classes_frozen.json').exists())
            report=json.loads((paths['results_root']/'audit/audit.json').read_text(encoding='utf8'))
            self.assertEqual(report['errors'],[]);self.assertEqual(len(report['records']),20)
            with patch.object(splits,'settings',return_value=(cfg,paths)):splits.main()
            check=json.loads((paths['results_root']/'splits/boundary_checks.json').read_text(encoding='utf8'))
            self.assertTrue(check['passed'])
            with patch.object(audit,'settings',return_value=(cfg,paths)),patch('sys.argv',['audit','--confirm-mapping']):audit.main()
            self.assertTrue((paths['results_root']/'audit/classes_frozen.json').exists())
    def test_zero_is_valid_and_minus_one_is_ignore(self):
        np.testing.assert_array_equal(map_labels(np.array([[-1,0,7]])),[[255,0,7]])
        with self.assertRaises(ValueError):map_labels(np.array([[8]]))
    def test_masks_reject_fractional_nonfinite_and_wrapped_values(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x.regions.txt'
            for value in ['0 0.5','0 nan','0 65536','0 8']:
                p.write_text(value)
                with self.assertRaises(ValueError):read_mask(p)
    def test_padding_and_nearest_preserve_class_ids(self):
        image=Image.new('RGB',(4,2),'red');mask=np.array([[0,0,7,7],[0,0,7,-1]])
        _,target=resize_pad(image,mask,(8,8))
        self.assertEqual(set(np.unique(target)),{0,7,255})
        self.assertTrue(np.all(target[:2]==255));self.assertEqual(target[2,0],0)
    def test_grouped_split_is_deterministic_complete_and_disjoint(self):
        records=[{'id':str(i),'pixel_counts':[int((i+c)%3!=0) for c in range(8)],
                  'image_sha256':str(i),'decoded_rgb_sha256':str(i)} for i in range(20)]
        duplicate=[{'ids':['0','1']}];near=[{'ids':['1','2']}];targets={'train':14,'validation':2,'test':4}
        a=allocate(records,duplicate,near,targets,2026);b=allocate(list(reversed(records)),duplicate,near,targets,2026)
        self.assertEqual(a,b);self.assertEqual(a['0']['split'],a['2']['split']);self.assertTrue(check_split(records,a))
        bad={k:dict(v) for k,v in a.items()};bad['0']['split']='invalid'
        with self.assertRaises(ValueError):check_split(records,bad)
    def test_exact_targets_without_groups(self):
        rows=[{'id':str(i),'pixel_counts':[1]*8,'image_sha256':str(i),'decoded_rgb_sha256':str(i)} for i in range(20)]
        a=allocate(rows,[],[],{'train':14,'validation':2,'test':4},2026)
        self.assertEqual([sum(v['split']==s for v in a.values()) for s in ['train','validation','test']],[14,2,4])
    def test_core_cache_refuses_final_test_before_io(self):
        from src.task04_segmentation.train import make_cache
        with self.assertRaises(ValueError):make_cache('test',{})

    def test_dataset_metrics_are_accumulated_not_image_averaged(self):
        from src.task04_segmentation.metrics import confusion,summarize
        first=confusion(np.zeros((1,1),dtype=int),np.zeros((1,1),dtype=int))
        second=confusion(np.zeros((1,9),dtype=int),np.ones((1,9),dtype=int))
        combined=summarize(first+second)
        self.assertAlmostEqual(combined['pixel_accuracy'],.1)
        self.assertAlmostEqual(combined['miou'],.05)
        self.assertEqual(combined['valid_pixels'],10)

if __name__=='__main__':unittest.main()
