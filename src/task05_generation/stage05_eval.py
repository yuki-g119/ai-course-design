"""Paired independent noise, fixed assessor, explicit collapse diagnostics."""
import hashlib,json,math
import numpy as np
import torch
from .common import ROOT,device,seed_all,save_json,digest
from .models import build
from .classifier import MNISTClassifier
from .plots import grid
from .latent import run as latent
from .features import run as features

def evaluate(name,alias,group,n=10000):
    seed_all(8127);dev=device();out=ROOT/f'results/task05_generation/stage05/{group}/{alias}'
    out.mkdir(parents=True,exist_ok=True)
    if (out/'metrics.json').exists():raise FileExistsError('Refusing to overwrite evaluation')
    path=ROOT/f'runs/task05/formal/{name}/checkpoint.pt';before=digest(path)
    frozen=json.loads((ROOT/'results/task05_generation/metrics/classifier_eval.json').read_text(encoding='utf8'))
    assert digest(frozen['checkpoint'])==frozen['checkpoint_sha256']
    state=torch.load(path,map_location=dev,weights_only=False);assert not state['smoke'] and state['epoch']==30
    g,d=build(name);g.to(dev).load_state_dict(state['generator']);d.to(dev).load_state_dict(state['discriminator']);g.eval();d.eval()
    assessor=MNISTClassifier().to(dev);assessor.load_state_dict(torch.load(frozen['checkpoint'],map_location=dev,weights_only=False)['state_dict']);assessor.eval().requires_grad_(False)
    generator=torch.Generator().manual_seed(8127);all_z=torch.randn(n,100,generator=generator)
    xs=[];hs=[];probs=[];eval_d=[]
    with torch.inference_mode():
        for start in range(0,n,128):
            z=all_z[start:start+128].to(dev);y=torch.arange(start,start+len(z),device=dev)%10;x=g(z,y)
            logits,h=assessor(x,True);xs.append(x.cpu());hs.append(h.cpu());probs.append(logits.softmax(1).cpu());eval_d.append(d(x,y).sigmoid().cpu())
        images=torch.cat(xs);h=torch.cat(hs);p=torch.cat(probs);pred=p.argmax(1);targets=torch.arange(n)%10
        train_d=[];d.train()
        for start in range(0,n,128):train_d.append(d(images[start:start+128].to(dev),targets[start:start+128].to(dev)).sigmoid().cpu())
        train_d=torch.cat(train_d);d.eval()
    pixels=(images+1)/2;means=pixels.flatten(1).mean(1);variances=pixels.flatten(1).var(1,unbiased=False)
    conditional=name.startswith('cgan');labels=targets if conditional else pred
    counts=torch.bincount(pred,minlength=10);distribution=counts.double()/n
    entropy=float(-(distribution[distribution>0]*distribution[distribution>0].log()).sum())
    per_class={};quantized=(pixels*255).round().clamp(0,255).to(torch.uint8)
    for label in range(10):
        idx=(labels==label).nonzero().flatten();chosen=idx[:128];count=len(idx)
        hashes=[hashlib.sha256(quantized[i].numpy().tobytes()).hexdigest() for i in idx]
        if len(chosen)>1:
            distances=torch.pdist(h[chosen]);pixel_rms=torch.pdist(pixels[chosen].flatten(1))/(28.)
            row={'feature_pair_distance_mean':float(distances.mean()),'pixel_pair_rms_mean':float(pixel_rms.mean()),
                 'near_duplicate_pair_fraction_rms_le_0_01':float((pixel_rms<=.01).float().mean())}
        else:row={'feature_pair_distance_mean':None,'pixel_pair_rms_mean':None,'near_duplicate_pair_fraction_rms_le_0_01':None}
        conditional_counts=torch.bincount(pred[idx],minlength=10).double();q=conditional_counts/max(count,1)
        row.update(samples=count,pairwise_subset_count=len(chosen),exact_duplicate_fraction_8bit=1-len(set(hashes))/count if count else None,
                   prediction_entropy=float(-(q[q>0]*q[q>0].log()).sum()),conditional_accuracy=float((pred[idx]==label).float().mean()) if conditional and count else None)
        per_class[str(label)]=row
    result={'name':name,'alias':alias,'group':group,'n':n,'evaluation_noise_seed':8127,'noise_sha256':hashlib.sha256(all_z.numpy().tobytes()).hexdigest(),
            'generator_checkpoint_sha256':before,'assessor_sha256':frozen['checkpoint_sha256'],
            'predicted_class_counts':counts.tolist(),'prediction_entropy_nats':entropy,'prediction_entropy_normalized':entropy/math.log(10),
            'conditional_accuracy':float((pred==targets).float().mean()) if conditional else None,
            'pixel_mean':float(pixels.mean()),'pixel_global_variance':float(pixels.double().var(unbiased=False)),
            'mean_within_image_variance':float(variances.mean()),'near_black_count_image_mean_lt_0_01':int((means<.01).sum()),
            'pixel_mean_quantiles':np.percentile(means.numpy(),[0,10,50,90,100]).tolist(),
            'discriminator_fake_train_mean':float(train_d.double().mean()),'discriminator_fake_eval_mean':float(torch.cat(eval_d).double().mean()),
            'discriminator_fake_train_std':float(train_d.double().std(unbiased=False)),'discriminator_fake_eval_std':float(torch.cat(eval_d).double().std(unbiased=False)),
            'class_group_basis':'requested label' if conditional else 'assessor predicted label','per_class':per_class,
            'mean_within_group_feature_distance':float(np.mean([v['feature_pair_distance_mean'] for v in per_class.values() if v['feature_pair_distance_mean'] is not None])),
            'mean_within_group_near_duplicate_pair_fraction':float(np.mean([v['near_duplicate_pair_fraction_rms_le_0_01'] for v in per_class.values() if v['near_duplicate_pair_fraction_rms_le_0_01'] is not None])),
            'limits':'Not FID; confidence and class entropy do not establish quality; conditional entropy can also reflect label errors. Pair statistics use first 128 samples per group; exact duplicates use all group samples after 8-bit quantization. Train/eval probe uses same generated images and unchanged weights; local BN buffers updated only after eval probe and never saved.'}
    grid(state['fixed_output'].cpu(),out/'fixed_noise.png');grid(images[:100],out/'independent_noise.png')
    torch.save({'features':h,'predictions':pred,'targets':targets,'class_probabilities':p,'image_mean':means,'image_variance':variances},out/'evaluation_samples.pt')
    latent(name,output=out)
    if name!='vanilla':features(name,output=out)
    assert digest(path)==before and digest(frozen['checkpoint'])==frozen['checkpoint_sha256']
    save_json(out/'metrics.json',result);print('EVALUATED',alias,'entropy',entropy,'conditional',result['conditional_accuracy'],'near_black',result['near_black_count_image_mean_lt_0_01'],flush=True)
    return result
