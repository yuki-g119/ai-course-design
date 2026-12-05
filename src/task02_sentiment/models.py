"""Mask-based GPT2 pooling keeps causal attention; no final data dependencies."""
import torch
from torch import nn
from transformers import AutoModelForSequenceClassification,GPT2ForSequenceClassification
from transformers.modeling_outputs import SequenceClassifierOutput
from .data import NAMES
from .audit import ROOT

def last_positions(mask):
    if mask.ndim!=2 or not torch.all(mask.sum(1)>0): raise ValueError('Nonempty 2D attention mask required')
    positions=torch.arange(mask.shape[1],device=mask.device).expand_as(mask)
    return positions.masked_fill(mask==0,-1).max(1).values

def pool_hidden(hidden,mask,mode):
    positions=last_positions(mask)
    if mode=='last': return hidden[torch.arange(hidden.shape[0],device=hidden.device),positions]
    if mode=='mean':
        weights=mask.to(hidden.dtype).unsqueeze(-1)
        return (hidden*weights).sum(1)/weights.sum(1)
    raise ValueError(mode)

class GPT2Sentiment(GPT2ForSequenceClassification):
    def forward(self,input_ids=None,attention_mask=None,labels=None,**kwargs):
        if attention_mask is None: raise ValueError('Explicit attention_mask required')
        outputs=self.transformer(input_ids=input_ids,attention_mask=attention_mask,
                                 use_cache=False,return_dict=True)
        features=pool_hidden(outputs.last_hidden_state,attention_mask,
                             getattr(self.config,'sentiment_pooling','last'))
        logits=self.score(features)
        loss=nn.functional.cross_entropy(logits,labels) if labels is not None else None
        return SequenceClassifierOutput(loss=loss,logits=logits)

def build(kind,tokenizer,offline=False,checkpoint=None,pooling='last',attention='eager'):
    source=str(checkpoint) if checkpoint else NAMES[kind]
    cls=GPT2Sentiment if kind=='gpt2' else AutoModelForSequenceClassification
    model=cls.from_pretrained(source,num_labels=2,cache_dir=str(ROOT/'weights/huggingface'),
                             local_files_only=offline,attn_implementation=attention)
    model.config.pad_token_id=tokenizer.pad_token_id
    if kind=='gpt2':
        model.config.sentiment_pooling=pooling
        model.config.use_cache=False
    return model
