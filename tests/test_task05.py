"""Engineering boundaries; no trained-quality claims."""
import unittest
import torch
from src.task05_generation.models import build
from src.task05_generation.checks import images, finite_gradients
from src.task05_generation.style.losses import gram, tv
from src.task05_generation.latent import interpolate
from src.task05_generation.data import datasets,ResidentLoader

class Task05Tests(unittest.TestCase):
    def test_models_backward(self):
        torch.set_num_threads(4)
        for name in ('vanilla','dcgan','cgan'):
            with self.subTest(model=name):
                g,d=build(name); y=torch.tensor([0,9]); x=g(torch.randn(2,100),y)
                self.assertEqual(tuple(x.shape),(2,1,28,28)); images(x)
                logits=d(x,y); self.assertEqual(logits.numel(),2)
                logits.sum().backward(); self.assertTrue(finite_gradients(g)); self.assertTrue(finite_gradients(d))
                if name=='cgan':
                    for model in (g,d):
                        embedding=next(m for m in model.modules() if isinstance(m,torch.nn.Embedding))
                        self.assertGreater(float(embedding.weight.grad.abs().sum()),0)

    def test_image_checks(self):
        self.assertEqual(images(torch.zeros(2,1,28,28))['degenerate_count'],2)
        for value in (float('nan'),float('inf'),2.):
            with self.assertRaises(ValueError):images(torch.full((1,1,2,2),value))

    def test_gram_and_tv_gradients(self):
        x=torch.rand(2,3,8,8,requires_grad=True)
        torch.testing.assert_close(gram(x),gram(x.repeat_interleave(2,2).repeat_interleave(2,3)))
        (gram(x).square().sum()+tv(x)).backward()
        self.assertTrue(torch.isfinite(x.grad).all()); self.assertGreater(float(x.grad.norm()),0)

    def test_interpolation_endpoints(self):
        a,b=torch.randn(1,100),torch.randn(1,100); z=interpolate(a,b)
        torch.testing.assert_close(z[:1],a);torch.testing.assert_close(z[-1:],b)

    def test_fixed_split(self):
        train,val=datasets(); self.assertEqual((len(train),len(val)),(54000,6000))
        self.assertFalse(set(train.indices)&set(val.indices))
        self.assertEqual(len(set(train.indices)|set(val.indices)),60000)

    def test_resident_loader_preserves_values(self):
        from types import SimpleNamespace
        from src.task05_generation.data import Digits
        raw=SimpleNamespace(data=torch.arange(4*28*28).remainder(256).to(torch.uint8).reshape(4,28,28),targets=torch.tensor([2,5,1,9]))
        ds=Digits(raw,[3,0,2]);dl=ResidentLoader(ds,2,torch.device('cpu'))
        batches=list(dl);self.assertEqual(len(batches),2)
        torch.testing.assert_close(torch.cat([b[0] for b in batches]),torch.stack([ds[i][0] for i in range(3)]))
        self.assertEqual(torch.cat([b[1] for b in batches]).tolist(),[9,2,1])

    def test_single_variable_dcgan_diagnostic(self):
        torch.manual_seed(2026);g0,d0=build('dcgan')
        torch.manual_seed(2026);g1,d1=build('dcgan_diag_fix')
        self.assertFalse(any(isinstance(m,torch.nn.BatchNorm2d) for m in d1.modules()))
        for key,value in g0.state_dict().items():torch.testing.assert_close(value,g1.state_dict()[key],rtol=0,atol=0)
        for key,value in d1.state_dict().items():torch.testing.assert_close(value,d0.state_dict()[key],rtol=0,atol=0)
        x=torch.randn(4,1,28,28);d1.train();a=d1(x);d1.eval();b=d1(x)
        torch.testing.assert_close(a,b,rtol=0,atol=0)

if __name__=='__main__':unittest.main()
