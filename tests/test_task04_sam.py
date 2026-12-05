"""SAM提示/融合规则的合成边界检查，不读取真实测试集。"""
import unittest
import numpy as np
from src.task04_segmentation.sam_infer import component_prompts,fuse_candidates

class SamRules(unittest.TestCase):
    def test_automatic_oom_reduces_batch_not_grid(self):
        from unittest.mock import patch
        import torch
        from src.task04_segmentation.sam_infer import generate_automatic
        calls=[]
        class Fake:
            def __init__(self,model,**kwargs):self.kwargs=kwargs;calls.append(kwargs)
            def generate(self,image):
                if self.kwargs['points_per_batch']==8:raise torch.cuda.OutOfMemoryError('synthetic')
                return []
        with patch('src.task04_segmentation.sam_infer.SamAutomaticMaskGenerator',Fake):
            _,info=generate_automatic(None,None,{'points_per_side':16,'points_per_batch':8})
        self.assertEqual(info['actual_points_per_batch'],4)
        self.assertEqual(len(info['oom_retries']),1)
        self.assertEqual([c['points_per_side'] for c in calls],[16,16])
    def test_uncovered_prediction_is_false_negative(self):
        from src.task04_segmentation.sam_infer import semantic_prompt_metrics
        d=semantic_prompt_metrics(np.array([[0,255,7]]),np.array([[0,0,255]]))
        self.assertEqual(d['pixel_accuracy'],.5);self.assertEqual(d['miou'],.5)
        self.assertEqual(d['valid_gt_uncovered_fraction'],.5)
    def test_points_inside_concave_regions_and_zero_valid(self):
        mask=np.full((7,7),255);mask[1:6,1]=0;mask[5,1:6]=0;mask[0,6]=7
        prompts=component_prompts(mask)
        self.assertEqual(len(prompts),2)
        for p in prompts:
            x,y=p['point'];self.assertEqual(mask[y,x],p['class_id'])
            a,b,c,d=p['box'];self.assertTrue(a<=x<c and b<=y<d)
        self.assertEqual(prompts[0]['class_id'],0)
    def test_four_connectivity_and_ignore(self):
        mask=np.full((3,3),255);mask[0,0]=2;mask[1,1]=2
        self.assertEqual(len(component_prompts(mask)),2)
        self.assertEqual(component_prompts(np.full((2,2),255)),[])
    def test_score_order_tie_and_uncovered(self):
        prompts=[{'id':0,'class_id':0},{'id':1,'class_id':7}]
        a=np.array([[True,True],[False,False]]);b=np.array([[False,True],[True,False]])
        x=fuse_candidates([a,b],[.1,.9],prompts,a.shape)
        np.testing.assert_array_equal(x,[[0,7],[7,255]])
        y=fuse_candidates([a,b],[.9,.9],prompts,a.shape)
        np.testing.assert_array_equal(y,[[0,0],[7,255]])

if __name__=='__main__':unittest.main()
