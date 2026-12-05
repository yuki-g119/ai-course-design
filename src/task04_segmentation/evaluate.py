"""阶段⑤一次性测试；已完成的模型/图像从持久化输出恢复，不重新选模。"""
import gc,json,time,traceback
import numpy as np
import torch
from PIL import Image
from segment_anything import SamPredictor
from .common import ROOT,save,sha,read_mask,map_labels
from .dataset import protocol,StanfordBackground,restore_logits
from .models import build
from .metrics import confusion,summarize
from .sam_infer import load_sam,component_prompts,decode_components,fuse_candidates,generate_automatic,semantic_prompt_metrics

def summarize_reject(matrix):
    m=np.asarray(matrix);tp=np.diag(m[:,:8]);gt=m.sum(1);pred=m[:,:8].sum(0)
    def ratios(n,d):return [float(a/b) if b else None for a,b in zip(n,d)]
    def mean(v):v=[a for a in v if a is not None];return float(np.mean(v)) if v else None
    iou=ratios(tp,gt+pred-tp);dice=ratios(2*tp,gt+pred)
    return {'miou':mean(iou),'pixel_accuracy':float(tp.sum()/gt.sum()),'mean_pixel_accuracy':mean(ratios(tp,gt)),
            'macro_dice':mean(dice),'per_class_iou':iou,'per_class_dice':dice,'valid_pixels':int(gt.sum()),
            'valid_gt_uncovered_fraction':float(m[:,8].sum()/gt.sum()),'confusion_with_reject':m.tolist()}

def freeze(paths):
    out=paths['results_root']/'final';out.mkdir(exist_ok=True)
    frozen=json.loads((paths['results_root']/'stage04/sam_rules_frozen.json').read_text(encoding='utf8'))
    assert frozen['mapping_sha256']==sha(paths['results_root']/'audit/classes_frozen.json')
    assert frozen['split_sha256']==sha(paths['results_root']/'splits/split.json')
    assert frozen['checkpoint_sha256']==sha(paths['sam_checkpoint'])
    checkpoints={n:sha(paths['runs_root']/f'core/{n}/best.pt') for n in ['U1','D1','U2','D2']}
    manifest={'mapping_sha256':frozen['mapping_sha256'],'split_sha256':frozen['split_sha256'],
              'sam_rules_sha256':sha(paths['results_root']/'stage04/sam_rules_frozen.json'),'checkpoints':checkpoints,
              'supervised_precision':'fp32','supervised_size_wh':[512,384],'supervised_batch':1,
              'sam_precision':'fp32','sam_rules':frozen['rules'],'evaluation':'original size; accumulated confusion; prediction reject counts FN',
              'test_count':143,'selection':'four stage03 validation-best checkpoints; no test-dependent changes',
              'region_metric':'selected mask vs corresponding GT 4-connected component, ignoring GT255; macro across all components'}
    target=out/'evaluation_frozen.json'
    if target.exists():assert json.loads(target.read_text(encoding='utf8'))==manifest,'冻结方案改变，拒绝评测'
    else:save(target,manifest)
    return out,frozen

def clock():torch.cuda.synchronize();return time.perf_counter()

@torch.inference_mode()
def main():
    torch.set_num_threads(4);paths,split,records=protocol();out,frozen=freeze(paths)
    if (out/'summary.json').exists():print('Final evaluation already complete; refusing rerun');return
    ids=sorted(k for k,v in split['assignments'].items() if v['split']=='test');assert len(ids)==143
    dataset=StanfordBackground('test',(512,384),'letterbox',allow_test=True)
    for name in ['U1','D1','U2','D2']:
        if (out/f'{name}.json').exists():continue
        state=torch.load(paths['runs_root']/f'core/{name}/best.pt',map_location='cpu',weights_only=False)
        model=build(state['config']['experiment']['architecture'],False).cuda().eval();model.load_state_dict(state['model']);del state
        cm=np.zeros((8,8),dtype=np.int64);per_image=[]
        for i,key in enumerate(ids):
            destination=out/'predictions'/name/f'{key}.png';destination.parent.mkdir(parents=True,exist_ok=True)
            gt=map_labels(read_mask(paths['dataset_root']/records[key]['mask']))
            if destination.exists():p=np.asarray(Image.open(destination))
            else:
                x,_,meta,sample_id=dataset[i];assert sample_id==key
                p=restore_logits(model(x[None].cuda()),meta).argmax(1)[0].cpu().numpy().astype(np.uint8)
                Image.fromarray(p).save(destination)
            m=confusion(p,gt);cm+=m;per_image.append({'id':key,**summarize(m)})
        save(out/f'{name}.json',{'model':name,'information':'RGB only at inference; supervised training labels','test_images':143,**summarize(cm),'confusion_matrix':cm.tolist(),'per_image':per_image})
        print('COMPLETE',name,flush=True);del model;gc.collect();torch.cuda.empty_cache()
    model=load_sam(paths['sam_checkpoint']);predictor=SamPredictor(model);rules=frozen['rules']
    for index,key in enumerate(ids):
        folder=out/'sam'/key;folder.mkdir(parents=True,exist_ok=True)
        if (folder/'result.json').exists():continue
        r=records[key];assert sha(paths['dataset_root']/r['image'])==r['image_sha256'] and sha(paths['dataset_root']/r['mask'])==r['mask_sha256']
        image=np.asarray(Image.open(paths['dataset_root']/r['image']).convert('RGB'));gt=map_labels(read_mask(paths['dataset_root']/r['mask']))
        prompts=component_prompts(gt);save(folder/'prompts.json',prompts);row={'id':key,'components':len(prompts)}
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();start=clock();predictor.set_image(image)
        row['encoding']={'seconds':clock()-start,'allocated_mib':torch.cuda.max_memory_allocated()/2**20,'reserved_mib':torch.cuda.max_memory_reserved()/2**20}
        for mode in ['box','point']:
            torch.cuda.reset_peak_memory_stats();start=clock();masks,scores,execution=decode_components(predictor,prompts,mode,rules['prompt_batch'])
            seconds=clock()-start;prediction=fuse_candidates(masks,scores,prompts,gt.shape)
            Image.fromarray(prediction).save(folder/f'{mode}.png');regions=[]
            from scipy.ndimage import label
            components={c:label(gt==c)[0] for c in range(8)};counters={c:0 for c in range(8)}
            for prompt,mask,score in zip(prompts,masks,scores):
                c=prompt['class_id'];counters[c]+=1;t=components[c]==counters[c];p=mask & (gt!=255)
                intersection=int((p&t).sum());union=int((p|t).sum());mass=int(p.sum()+t.sum())
                regions.append({'component_id':prompt['id'],'class_id':c,'area':prompt['area'],'sam_quality':float(score),'iou':intersection/union,'dice':2*intersection/mass})
            row[mode]={'metrics':semantic_prompt_metrics(prediction,gt),'regions':regions,'uncovered_fraction':float((prediction==255).mean()),
                       'decode_seconds':seconds,'allocated_mib':torch.cuda.max_memory_allocated()/2**20,'reserved_mib':torch.cuda.max_memory_reserved()/2**20,**execution}
        predictor.reset_image();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();start=clock()
        masks,execution=generate_automatic(model,image,rules['automatic']);seconds=clock()-start;covered=np.zeros(gt.shape,dtype=bool)
        for item in masks:covered|=item['segmentation']
        np.savez_compressed(folder/'automatic.npz',masks=np.stack([m['segmentation'] for m in masks]) if masks else np.empty((0,*gt.shape),bool))
        row['automatic']={'count':len(masks),'areas':[int(m['area']) for m in masks],'uncovered_fraction':float((~covered).mean()),'seconds':seconds,
                          'allocated_mib':torch.cuda.max_memory_allocated()/2**20,'reserved_mib':torch.cuda.max_memory_reserved()/2**20,**execution}
        save(folder/'result.json',row);print('SAM',index+1,'/143',key,flush=True)
    rows=[json.loads((out/'sam'/key/'result.json').read_text(encoding='utf8')) for key in ids]
    for mode in ['box','point']:
        cm=sum((np.array(r[mode]['metrics']['confusion_with_reject'],dtype=np.int64) for r in rows),np.zeros((8,9),np.int64))
        regions=[region for r in rows for region in r[mode]['regions']]
        save(out/f'SAM_{mode}.json',{'model':f'SAM_{mode}','information':'GT-derived component geometry and class prior; not automatic semantic segmentation','test_images':143,
                                   **summarize_reject(cm),'region_count':len(regions),'region_macro_iou':float(np.mean([r['iou'] for r in regions])),
                                   'region_macro_dice':float(np.mean([r['dice'] for r in regions]))})
    names=['U1','D1','U2','D2','SAM_box','SAM_point']
    save(out/'summary.json',{'completed':True,'test_images':143,'models':[json.loads((out/f'{n}.json').read_text(encoding='utf8')) for n in names],
                             'automatic_class_agnostic_only':True,'frozen_manifest_sha256':sha(out/'evaluation_frozen.json')})

if __name__=='__main__':
    try:main()
    except Exception:
        from .common import settings
        _,paths=settings();save(paths['results_root']/'final/failure.json',{'time':time.time(),'traceback':traceback.format_exc()});raise
