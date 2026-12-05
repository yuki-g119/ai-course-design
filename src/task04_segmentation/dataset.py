"""冻结协议下的整图加载；阶段二默认禁止读取测试样本。"""
import json
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from .common import settings,sha,read_mask,map_labels,resize_pad

def protocol():
    cfg,paths=settings();out=paths['results_root'];audit_path=out/'audit/audit.json'
    frozen=json.loads((out/'audit/classes_frozen.json').read_text(encoding='utf8'))
    split=json.loads((out/'splits/split.json').read_text(encoding='utf8'))
    audit=json.loads(audit_path.read_text(encoding='utf8'))
    if frozen['audit_sha256']!=sha(audit_path) or split['audit_sha256']!=sha(audit_path):raise ValueError('冻结映射/划分与审计不一致')
    if frozen['ignore_index']!=255 or frozen['raw_to_train']!={str(c):c for c in range(8)}:raise ValueError('非预期标签映射')
    return paths,split,{r['id']:r for r in audit['records']}

def preprocess(image,raw_mask,size=(320,256),mode='letterbox'):
    """size为宽、高；返回ImageNet归一化图、long标签及可逆几何信息。"""
    width,height=size;original=(image.height,image.width)
    if raw_mask.shape!=original:raise ValueError('图像与语义标签不匹配')
    if mode=='letterbox':
        scale=min(width/image.width,height/image.height)
        w,h=max(1,round(image.width*scale)),max(1,round(image.height*scale))
        left,top=(width-w)//2,(height-h)//2
        image,mask=resize_pad(image,raw_mask,size)
    elif mode=='stretch':
        image=image.resize(size,Image.Resampling.BILINEAR)
        mask=np.asarray(Image.fromarray(map_labels(raw_mask)).resize(size,Image.Resampling.NEAREST))
        w,h=width,height;left=top=0
    else:raise ValueError(mode)
    x=torch.from_numpy(np.asarray(image).copy()).permute(2,0,1).float()/255
    x=(x-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
    return x,torch.from_numpy(mask.copy()).long(),{'original_hw':original,'scaled_hw':(h,w),'offset_xy':(left,top),'input_hw':(height,width),'mode':mode}

def restore_logits(logits,meta):
    """先去padding，再双线性恢复logits；最后argmax，禁止插值类别编号。"""
    if logits.ndim!=4:raise ValueError('logits需要NCHW')
    if tuple(logits.shape[-2:])!=tuple(meta['input_hw']):logits=F.interpolate(logits,size=meta['input_hw'],mode='bilinear',align_corners=False)
    left,top=meta['offset_xy'];h,w=meta['scaled_hw']
    cropped=logits[:,:,top:top+h,left:left+w]
    return F.interpolate(cropped,size=meta['original_hw'],mode='bilinear',align_corners=False)

class StanfordBackground(Dataset):
    def __init__(self,role='train',size=(320,256),mode='letterbox',limit=None,allow_test=False):
        if role=='test' and not allow_test:raise ValueError('测试集隔离：阶段二不允许读取test')
        if role not in ['train','validation','test']:raise ValueError('未知集合')
        self.paths,split,records=protocol();self.ids=sorted(k for k,v in split['assignments'].items() if v['split']==role)
        if limit is not None:self.ids=self.ids[:limit]
        self.records,self.size,self.mode=records,size,mode
    def __len__(self):return len(self.ids)
    def __getitem__(self,index):
        key=self.ids[index];r=self.records[key];root=self.paths['dataset_root']
        # 每次读取都验证哈希，避免冻结后文件被静默替换。
        if sha(root/r['image'])!=r['image_sha256'] or sha(root/r['mask'])!=r['mask_sha256']:raise ValueError('原始数据已变化')
        with Image.open(root/r['image']) as image:rgb=image.convert('RGB')
        x,y,meta=preprocess(rgb,read_mask(root/r['mask']),self.size,self.mode)
        return x,y,meta,key
