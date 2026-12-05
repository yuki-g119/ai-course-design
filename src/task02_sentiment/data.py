"""Stage 2 uses train records only; final records are never returned."""
import json
from pathlib import Path
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer
from .audit import ROOT

NAMES={'bert':'google-bert/bert-base-uncased','gpt2':'openai-community/gpt2'}

def tokenizer_for(kind, offline=True):
    tokenizer=AutoTokenizer.from_pretrained(NAMES[kind],cache_dir=str(ROOT/'weights/huggingface'),local_files_only=offline)
    tokenizer.padding_side='right'
    if kind=='gpt2': tokenizer.pad_token=tokenizer.eos_token
    return tokenizer

def train_sample(path, limit=32):
    records=[]
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            row=json.loads(line)
            if row['role']=='train':
                if row['label'] not in (0,1): raise ValueError('Invalid label')
                records.append(row)
                if len(records)>=limit: break
    if not records: raise ValueError('No train records')
    return records

class SentimentDataset(Dataset):
    def __init__(self, records): self.records=records
    def __len__(self): return len(self.records)
    def __getitem__(self,index):
        r=self.records[index]
        return {'text':r['text'],'label':r['label'],'id':r['id']}

class DynamicCollator:
    def __init__(self,tokenizer,max_length):
        if tokenizer.padding_side!='right': raise ValueError('Right padding required')
        self.tokenizer,self.max_length=tokenizer,max_length
    def __call__(self,rows):
        encoded=self.tokenizer([r['text'] for r in rows],padding=True,truncation=True,
                               max_length=self.max_length,return_tensors='pt')
        encoded['labels']=torch.tensor([r['label'] for r in rows],dtype=torch.long)
        return dict(encoded)
