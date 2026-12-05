"""SMP预训练编码器＋新解码器；与完整分割预训练严格区分。"""
from pathlib import Path
import torch
import segmentation_models_pytorch as smp

def build(kind,pretrained_encoder=True):
    constructors={'unet':smp.Unet,'deeplabv3plus':smp.DeepLabV3Plus}
    if kind not in constructors:raise ValueError(kind)
    # 显式从本地官方Torchvision权重初始化，避免SMP偷偷联网/随机回退。
    model=constructors[kind](encoder_name='resnet34',encoder_weights=None,in_channels=3,classes=8,activation=None)
    if pretrained_encoder:
        path=Path(torch.hub.get_dir())/'checkpoints/resnet34-b627a593.pth'
        if not path.exists():raise FileNotFoundError('缺少预训练编码器，请先运行prepare_weights')
        state=torch.load(path,map_location='cpu',weights_only=True)
        state.pop('fc.weight',None);state.pop('fc.bias',None)
        model.encoder.load_state_dict(state,strict=True)
    return model

def torchvision_reference(pretrained=True):
    """预留完整COCO/VOC分割预训练接口；本阶段不下载或训练该参考模型。"""
    from torchvision.models.segmentation import deeplabv3_resnet50,DeepLabV3_ResNet50_Weights
    model=deeplabv3_resnet50(weights=DeepLabV3_ResNet50_Weights.DEFAULT if pretrained else None,weights_backbone=None)
    model.classifier[-1]=torch.nn.Conv2d(model.classifier[-1].in_channels,8,1)
    if model.aux_classifier is not None:model.aux_classifier[-1]=torch.nn.Conv2d(model.aux_classifier[-1].in_channels,8,1)
    return model
