"""方案编号、显示名称及配色的唯一来源。"""
ORDER=['resnet_basic','resnet_aug_only','resnet_weight_only','resnet_improved','convnext_improved','swin_t_pilot','resnet_padding']
IDS=dict(zip(ORDER,['R00','R10','R01','R11','C11','ST','RP']))
NAMES=dict(zip(ORDER,['ResNet-18 基础','ResNet-18 仅增强','ResNet-18 仅加权','ResNet-18 增强加权','ConvNeXt-Tiny 增强加权','Swin-T 适配','ResNet-18 等比例填充']))
COLORS=dict(zip(ORDER,['#4477AA','#EE6677','#228833','#CCBB44','#66CCEE','#AA3377','#777777']))
