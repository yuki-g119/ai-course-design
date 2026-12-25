"""Actual torchvision VGG19 layers mapped by block/conv; no hardcoded indices."""
import gc
import torch
from torch import nn
from torchvision.models import vgg19
from ..common import paths

class VGGFeatures(nn.Module):
    def __init__(self,layers):
        super().__init__();checkpoint=paths()['vgg19_checkpoint']
        if checkpoint=='MISSING':raise FileNotFoundError('VGG19 checkpoint is MISSING; run prepare_assets')
        features=vgg19(weights=None).features
        state=torch.load(checkpoint,map_location='cpu',weights_only=True)
        features.load_state_dict({k[len('features.'):]:v for k,v in state.items() if k.startswith('features.')});del state;gc.collect()
        self.layers=set(layers);mapping={};block=1;conv=0
        for index,module in enumerate(features):
            if isinstance(module,nn.Conv2d):conv+=1;name=f'conv{block}_{conv}'
            elif isinstance(module,nn.ReLU):module.inplace=False;name=f'relu{block}_{conv}'
            elif isinstance(module,nn.MaxPool2d):name=f'pool{block}';block+=1;conv=0
            else:name=f'layer{index}'
            mapping[name]=index
        if not self.layers<=mapping.keys():raise ValueError('Unknown VGG named layer')
        self.mapping=mapping;self.features=features[:max(mapping[name] for name in layers)+1]
        self.reverse={i:n for n,i in mapping.items()};self.eval().requires_grad_(False)
        self.register_buffer('mean',torch.tensor([.485,.456,.406]).view(1,3,1,1));self.register_buffer('std',torch.tensor([.229,.224,.225]).view(1,3,1,1))
    def forward(self,x):
        h=(x-self.mean)/self.std;result={}
        for i,module in enumerate(self.features):
            h=module(h);name=self.reverse[i]
            if name in self.layers:result[name]=h
        return result
