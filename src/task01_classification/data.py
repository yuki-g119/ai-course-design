"""数据审计、固定分层划分和图像预处理。"""
from pathlib import Path
import hashlib
import numpy as np
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import transforms as T

def collect(root):
    samples=[]
    hashes={}
    duplicates=[]
    for folder in sorted((root/'train').iterdir()):
        if not folder.is_dir() or not folder.name.isdigit(): continue
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() not in {'.jpg','.jpeg','.png','.bmp'}: continue
            with Image.open(p) as im: im.verify()
            h=hashlib.sha256(p.read_bytes()).hexdigest()
            if h in hashes: duplicates.append([str(hashes[h]),str(p)])
            hashes[h]=p
            samples.append((str(p),int(folder.name)))
    test=sorted([p for p in (root/'test').iterdir() if p.stem.isdigit()],key=lambda p:int(p.stem))
    overlaps=[]
    for p in test:
        with Image.open(p) as im: im.verify()
        if hashlib.sha256(p.read_bytes()).hexdigest() in hashes: overlaps.append(str(p))
    if duplicates or overlaps: raise ValueError(f'Exact duplicates: {duplicates}, overlaps: {overlaps}')
    return samples,test

def split(samples,seed):
    # 每类保留20%验证样本；所有模型共用同一划分。
    return train_test_split(np.arange(len(samples)),test_size=.2,random_state=seed,stratify=[y for _,y in samples])

class Letterbox:
    """等比例缩放并居中补边，保留完整工件轮廓。"""
    def __call__(self,image):
        resized=ImageOps.contain(image,(224,224))
        canvas=Image.new('RGB',(224,224),(124,116,104))
        canvas.paste(resized,((224-resized.width)//2,(224-resized.height)//2))
        return canvas

def transform(augment=False,padding=False):
    ops=[Letterbox() if padding else T.Resize((224,224))]
    if augment: ops += [T.RandomHorizontalFlip(),T.RandomRotation(10),T.ColorJitter(.15,.15,.1)]
    return T.Compose(ops+[T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])])

class PartsDataset(Dataset):
    def __init__(self,samples,augment=False,padding=False): self.samples,self.tf=samples,transform(augment,padding)
    def __len__(self): return len(self.samples)
    def __getitem__(self,i):
        path,label=self.samples[i]
        with Image.open(path) as im: x=self.tf(ImageOps.exif_transpose(im).convert('RGB'))
        return x,label,path
