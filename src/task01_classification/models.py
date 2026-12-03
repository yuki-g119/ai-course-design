"""ImageNet迁移学习模型；不加载上学期已见测试结果的权重。"""
import torch.nn as nn
from torchvision import models

def build(name,pretrained=True):
    if name=='resnet18':
        m=models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        m.fc=nn.Linear(m.fc.in_features,14)
    elif name=='convnext_tiny':
        m=models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None)
        m.classifier[-1]=nn.Linear(m.classifier[-1].in_features,14)
    else: raise ValueError(name)
    return m
