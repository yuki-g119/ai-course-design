"""Official MNIST train-only GAN/assessor development with immutable split."""
import hashlib,json
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader
from torchvision.datasets import MNIST
from sklearn.model_selection import train_test_split
from .common import ROOT,paths,save_json

class Digits(Dataset):
    def __init__(self,data,indices):self.data=data;self.indices=list(map(int,indices))
    def __len__(self):return len(self.indices)
    def __getitem__(self,i):
        index=self.indices[i]
        return self.data.data[index].unsqueeze(0).float()/127.5-1,int(self.data.targets[index])
def datasets(seed=2026):
    data=MNIST(paths()['mnist_root'],train=True,download=False)
    train,val=train_test_split(np.arange(len(data)),test_size=.1,stratify=data.targets.numpy(),random_state=seed)
    record={'seed':seed,'train':train.tolist(),'validation':val.tolist(),'source':'official_train_only','test_used':False}
    p=ROOT/'results/task05_generation/audit/mnist_split.json'
    if p.exists() and json.loads(p.read_text())!=record:raise ValueError('Existing MNIST split differs')
    if not p.exists():save_json(p,record)
    return Digits(data,train),Digits(data,val)
def loader(batch_size=128,seed=2026,smoke=False):
    train,val=datasets(seed)
    if smoke:train=Digits(train.data,train.indices[:2*batch_size])
    generator=torch.Generator().manual_seed(seed)
    return DataLoader(train,batch_size=batch_size,shuffle=True,num_workers=0,pin_memory=torch.cuda.is_available(),generator=generator),val,generator

class ResidentLoader:
    """Normalize once on GPU; preserve fixed split and CPU-seeded epoch permutations."""
    def __init__(self,dataset,batch_size,device,shuffle=False,generator=None):
        indices=torch.tensor(dataset.indices)
        self.x=dataset.data.data[indices].unsqueeze(1).to(device).float().div_(127.5).sub_(1)
        self.y=dataset.data.targets[indices].to(device)
        self.batch_size=batch_size;self.shuffle=shuffle;self.generator=generator
    def __len__(self):return (len(self.y)+self.batch_size-1)//self.batch_size
    def __iter__(self):
        order=(torch.randperm(len(self.y),generator=self.generator) if self.shuffle else torch.arange(len(self.y))).to(self.y.device)
        for idx in order.split(self.batch_size):yield self.x[idx],self.y[idx]
