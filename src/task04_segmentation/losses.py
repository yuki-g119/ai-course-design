"""ignore=255的CE与CE+Dice；全忽略批次返回可反传的零。"""
import torch
import torch.nn.functional as F

def segmentation_loss(logits,target,dice_weight=0.):
    if logits.ndim!=4 or target.shape!=(logits.shape[0],*logits.shape[2:]):raise ValueError('输入/标签形状不一致')
    valid=target!=255
    if not torch.all((target[valid]>=0)&(target[valid]<logits.shape[1])):raise ValueError('非法有效标签')
    if not torch.any(valid):return logits.sum()*0
    ce=F.cross_entropy(logits.float().movedim(1,-1)[valid],target[valid])
    if dice_weight==0:return ce
    safe=target.masked_fill(~valid,0)
    truth=F.one_hot(safe,num_classes=logits.shape[1]).permute(0,3,1,2).float()
    mask=valid[:,None].float();prob=logits.float().softmax(1)*mask;truth=truth*mask
    dims=(0,2,3);intersection=(prob*truth).sum(dims);mass=prob.sum(dims)+truth.sum(dims)
    present=truth.sum(dims)>0
    # Dice只平均本批GT出现的类；CE仍约束所有类别概率。
    dice=((2*intersection+1e-6)/(mass+1e-6))[present].mean()
    return ce+dice_weight*(1-dice)
