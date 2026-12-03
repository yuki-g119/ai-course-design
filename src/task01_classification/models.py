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
    elif name=='swin_t':
        m=models.swin_t(weights=models.Swin_T_Weights.DEFAULT if pretrained else None)
        m.head=nn.Linear(m.head.in_features,14)
    elif name=='vit_b_16':
        m=models.vit_b_16(weights=models.ViT_B_16_Weights.DEFAULT if pretrained else None)
        m.heads.head=nn.Linear(m.heads.head.in_features,14)
    else: raise ValueError(name)
    return m

def head_parameters(model,name):
    """分类头单独分组，允许较小骨干学习率。"""
    head = model.fc if name=='resnet18' else model.classifier if name=='convnext_tiny' else model.head if name=='swin_t' else model.heads
    return list(head.parameters())
