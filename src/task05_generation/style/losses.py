"""Loss normalization is part of the experimental protocol."""
import torch
from torch.nn import functional as F
def gram(features):
    b,c,h,w=features.shape;x=features.reshape(b,c,h*w)
    return torch.bmm(x,x.transpose(1,2))/(c*h*w)
def tv(image):return (image[:,:,1:,:]-image[:,:,:-1,:]).abs().mean()+(image[:,:,:,1:]-image[:,:,:,:-1]).abs().mean()
def terms(features,content_target,style_targets,image,content_layer,style_layers):
    return {'content':F.mse_loss(features[content_layer],content_target),
            'style':torch.stack([F.mse_loss(gram(features[name]),style_targets[name]) for name in style_layers]).mean(),
            'tv':tv(image)}
def gradient_stats(losses,image,weights):
    result={}
    for name,loss in losses.items():
        gradient=torch.autograd.grad(loss,image,retain_graph=True)[0]
        if not torch.isfinite(gradient).all():raise ValueError('Nonfinite style-term gradient')
        norm=float(gradient.norm());result[name]={'raw_loss':float(loss.detach()),'gradient_l2':norm,
            'gradient_rms':norm/(gradient.numel()**.5),'weighted_gradient_l2':norm*weights[name]}
    return result
