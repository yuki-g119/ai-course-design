"""Frozen assessor references: probabilities are not sufficient image-quality proof."""
import argparse
import numpy as np
import torch
from torch.nn import functional as F
from .common import ROOT,device,seed_all,save_json
from .models import build
from .classifier import MNISTClassifier
from .checks import images

def evaluate(name,smoke=False,n=10000):
    seed_all(8127);dev=device();stage='smoke' if smoke else 'formal';base=ROOT/'runs/task05'/stage
    checkpoint=torch.load(base/name/'checkpoint.pt',map_location=dev,weights_only=False)
    assessor_state=torch.load(base/'classifier/best.pt',map_location=dev,weights_only=False)
    if not smoke and (checkpoint['smoke'] or assessor_state['smoke']):raise ValueError('Smoke weights cannot produce formal metrics')
    g,_=build(name);g.load_state_dict(checkpoint['generator']);g.to(dev).eval();classifier=MNISTClassifier().to(dev);classifier.load_state_dict(assessor_state['state_dict']);classifier.eval()
    targets=[];predictions=[];conf=[];features=[];checks=[]
    with torch.inference_mode():
        for start in range(0,n,128):
            count=min(128,n-start);y=torch.arange(start,start+count,device=dev)%10;x=g(torch.randn(count,100,device=dev),y)
            logits,h=classifier(x,True);checks.append(images(x));predictions.extend(logits.argmax(1).cpu().tolist());targets.extend(y.cpu().tolist());conf.extend(logits.softmax(1).max(1).values.cpu().tolist());features.append(h.cpu())
    counts=np.bincount(predictions,minlength=10);p=counts/counts.sum();h=torch.cat(features);diversity={}
    for label in range(10):
        index=torch.tensor([i for i,v in enumerate(targets if name=='cgan' else predictions) if v==label][:128])
        diversity[str(label)]=float(torch.pdist(h[index]).mean()) if len(index)>1 else None
    result={'smoke':smoke,'purpose':'engineering_only_untrained_assessor' if smoke else 'frozen_assessor_reference','n':n,'predicted_class_counts':counts.tolist(),
            'class_entropy':float(-(p[p>0]*np.log(p[p>0])).sum()),'confidence_quantiles':np.percentile(conf,[10,50,90]).tolist(),
            'conditional_accuracy':float(np.mean(np.array(targets)==np.array(predictions))) if name=='cgan' else None,
            'feature_pairwise_distance':diversity,'image_checks':checks,'limitation':'assessor confidence/diversity are references, not standalone quality measures or standard Inception FID'}
    save_json(ROOT/'results/task05_generation'/stage/name/'assessor_reference.json',result);return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--smoke-test',action='store_true');a=p.parse_args();evaluate(a.model,a.smoke_test,100 if a.smoke_test else 10000)
