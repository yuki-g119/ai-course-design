"""本地 FastAPI 情感分类服务：加载冻结的 BERT-512 与 GPT-2-512 权重并提供单条/批量推理接口。"""
import json
from threading import Lock
from typing import Annotated, Literal
import torch
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, AfterValidator
from transformers import AutoTokenizer
from ...models import build
from ...freeze import sha
from ..data import ROOT

# 仅允许已冻结的两个本地微调模型标识
Model = Literal['bert','gpt2']


def check_text(text):
    """拒绝纯空白输入，避免无意义前向计算。"""
    if not text.strip():
        raise ValueError('Empty review')
    return text


# 严格字符串类型，单条长度限制 1~50,000 字符
Review = Annotated[str, Field(strict=True,min_length=1,max_length=50000),AfterValidator(check_text)]


class Single(BaseModel):
    """单条推理请求体：禁止额外字段（防止传入评分或路径等泄漏字段）。"""
    model_config=ConfigDict(extra='forbid')
    text: Review


class Batch(BaseModel):
    """批量推理请求体：每批 1~16 条，禁止额外字段。"""
    model_config=ConfigDict(extra='forbid')
    texts: list[Review] = Field(min_length=1,max_length=16)


def verified():
    """启动前校验冻结清单及权重/分词器 SHA-256，确保与实验一完全一致。"""
    base=ROOT/'results/task02_sentiment/final'
    f=base/'frozen_manifest.json'
    if sha(f)!=(base/'manifest.sha256').read_text().strip():
        raise ValueError('Manifest mismatch')
    entries={}
    for e in json.loads(f.read_bytes())['entries']:
        if e['id'] not in ('imdb_bert_512','imdb_gpt2_512'):
            continue
        if e['strategy']!='head' or e['length']!=512:
            raise ValueError('Unexpected input policy')
        for path,h in e['hashes'].items():
            if sha(ROOT/path)!=h:
                raise ValueError('Checkpoint mismatch')
        entries[e['model']]=e
    if set(entries)!={'bert','gpt2'}:
        raise ValueError('Missing frozen model')
    return entries


class Engine:
    """双模型常驻 GPU 推理引擎（FP32 + SDPA + 右侧动态填充 + 互斥锁串行访问）。"""
    def __init__(self):
        self.lock=Lock()
        self.models={}
        for name,e in verified().items():
            path=ROOT/e['checkpoint']
            tok=AutoTokenizer.from_pretrained(str(path),local_files_only=True)
            # 统一右侧填充与右侧截断，与训练/最终评价口径一致
            tok.padding_side='right'
            tok.truncation_side='right'
            if name=='gpt2':
                # GPT-2 无原生 pad_token，显式复用 EOS 并靠 attention_mask 定位末有效 token
                tok.pad_token=tok.eos_token
            net=build(name,tok,offline=True,checkpoint=path,pooling=e['pooling'],
                      attention='sdpa').float().cuda().eval()
            self.models[name]=(tok,net)

    @torch.inference_mode()
    def predict(self,name,texts):
        """线程安全推理：返回模型名、二分类标签（0/1）及正面类别概率。"""
        with self.lock:
            tok,net=self.models[name]
            tokens=tok(texts,padding=True,truncation=True,max_length=512,return_tensors='pt')
            logits=net(**tokens.to('cuda')).logits
            probs=logits.softmax(-1)[:,1].cpu().tolist()
            return [dict(model=name,label=int(p>=.5),positive_probability=p) for p in probs]


def create(engine):
    """构建 FastAPI 应用实例，注册健康检查、模型元信息与单条/批量预测路由。"""
    app=FastAPI(title='IMDB · Task 02',version='1.0',docs_url=None,redoc_url=None)

    @app.get('/health')
    def health():
        return {'status':'ready','gpu':torch.cuda.get_device_name()}

    @app.get('/models')
    def models():
        return dict(models=list(engine.models),max_tokens=512,max_batch=16,precision='FP32')

    @app.post('/predict/{model}')
    def predict(model:Model,body:Single):
        return engine.predict(model,[body.text])[0]

    @app.post('/batch/{model}')
    def batch(model:Model,body:Batch):
        return engine.predict(model,body.texts)

    return app
