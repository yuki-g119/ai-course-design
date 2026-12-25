"""报告数值单一来源、附录数学逻辑及已编译PDF的回归校验。"""
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call
from src.task07_fewshot.common import ROOT,RESULTS,read,sha
from src.task07_fewshot.appendix_core import split_alphabets,paired_episode,maml_adapt,proto_logits

REPORT=ROOT/'report/task07_fewshot'

def test_sources_unchanged():
    audit=read(REPORT/'numeric_audit.json')
    assert all(sha(ROOT/p)==h for p,h in audit['source_sha256'].items())
    frozen=read(RESULTS/'freeze/stage05_manifest.json')
    assert all(sha(ROOT/r['checkpoint'])==r['checkpoint_sha256'] for r in frozen['models'])

def test_displayed_accuracy_and_ci_from_original_values():
    text=(REPORT/'generated/accuracy.tex').read_text(encoding='utf-8')
    for row in read(RESULTS/'FINAL_RESULTS.json')['stage05']:
        assert f"{row['accuracy']*100:.4f}" in text
        assert r'$['+f"{row['bootstrap95'][0]*100:.4f}"+r',\,'+f"{row['bootstrap95'][1]*100:.4f}"+r']$' in text
        assert f"{row['episode_sd']*100:.4f}" in text

def test_appendix_alphabet_grouping():
    names=[f'alphabet{i:02d}' for i in range(30)]
    a,b=split_alphabets(names)
    assert len(a)==24 and len(b)==6 and not a&b
    assert (a,b)==split_alphabets(names)

def test_appendix_pairing():
    classes={str(c):[{'sha256':f'{c}/{i}'} for i in range(20)] for c in range(8)}
    episode=paired_episode(classes,random.Random(2026))
    assert len(episode)==5
    for row in episode:
        assert row['support1']==row['support3'][:1]
        assert len(row['query'])==15
        assert len({r['sha256'] for r in row['support3']+row['query']})==18

def test_appendix_second_order_chain():
    torch.set_num_threads(2);torch.manual_seed(2026)
    model=nn.Linear(2,5);s=torch.randn(5,2);y=torch.arange(5);q=torch.randn(5,2)
    before={k:p.clone() for k,p in model.state_dict().items()}
    fast,buffers=maml_adapt(model,s,y)
    F.cross_entropy(functional_call(model,(fast,buffers),(q,)),y).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert all(torch.equal(v,model.state_dict()[k]) for k,v in before.items())

def test_appendix_prototype_formula():
    s=torch.tensor([[0.,0.],[1.,0.],[0.,1.],[1.,1.],[2.,2.]])
    q=torch.tensor([[.1,.1]])
    logits=proto_logits(nn.Identity(),s,torch.arange(5),q)
    assert torch.allclose(logits,-(q[:,None]-s[None]).square().sum(-1))

def test_pdf_rows_and_layout_checks():
    review=read(REPORT/'page_review.json')
    assert review['pdf_sha256']==sha(REPORT/'main.pdf')
    assert len(review['pages'])==21 and not review['latex_layout_warnings']
    assert len(review['numeric_rows_checked'])==12 and len(review['paired_rows_checked'])==18
