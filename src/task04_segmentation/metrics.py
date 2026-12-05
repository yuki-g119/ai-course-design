"""累计混淆矩阵；忽略255，缺失类显式None，不伪填0。"""
import numpy as np

def confusion(prediction,target,classes=8):
    p=np.asarray(prediction);t=np.asarray(target)
    if p.shape!=t.shape:raise ValueError('预测标签尺寸不同')
    valid=t!=255;p=p[valid].astype(np.int64);t=t[valid].astype(np.int64)
    if np.any((t<0)|(t>=classes)|(p<0)|(p>=classes)):raise ValueError('有效区域类别越界')
    return np.bincount(t*classes+p,minlength=classes*classes).reshape(classes,classes)

def summarize(matrix):
    m=np.asarray(matrix,dtype=float);tp=np.diag(m);gt=m.sum(1);pred=m.sum(0);union=gt+pred-tp
    def values(numerator,denominator):return [float(n/d) if d>0 else None for n,d in zip(numerator,denominator)]
    def mean(v):v=[x for x in v if x is not None];return float(np.mean(v)) if v else None
    iou=values(tp,union);recall=values(tp,gt);dice=values(2*tp,gt+pred)
    return {'miou':mean(iou),'pixel_accuracy':float(tp.sum()/gt.sum()) if gt.sum() else None,
            'mean_pixel_accuracy':mean(recall),'macro_dice':mean(dice),'per_class_iou':iou,'per_class_dice':dice,
            'valid_pixels':int(gt.sum()),'absent_policy':'IoU/Dice omit only zero denominator; mean recall omits absent GT'}
