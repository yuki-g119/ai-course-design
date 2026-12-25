"""Fail on nonfinite/range errors; record degenerate images without hiding them."""
import torch
from PIL import Image
def finite_gradients(module):
    gradients=[p.grad for p in module.parameters() if p.requires_grad and p.grad is not None]
    if not gradients or not torch.stack([torch.isfinite(g).all() for g in gradients]).all():raise ValueError('Missing or nonfinite gradients')
    return True
def images(tensor,low=-1.,high=1.,min_variance=1e-6):
    x=tensor.detach()
    if x.ndim!=4 or not torch.isfinite(x).all():raise ValueError('Invalid image shape or NaN/Inf')
    if x.min()<low-1e-5 or x.max()>high+1e-5:raise ValueError('Image outside expected range')
    variance=x.flatten(1).var(1,unbiased=False)
    return {'finite':True,'min':float(x.min()),'max':float(x.max()),'mean_variance':float(variance.mean()),
            'degenerate_count':int((variance<min_variance).sum()),'saturated_fraction':float(((x<=low+.01)|(x>=high-.01)).float().mean())}
def readable_image(path):
    with Image.open(path) as image:image.load();return {'size':list(image.size),'mode':image.mode}
