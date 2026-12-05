"""阶段④仅验证集固定首6图：实测后冻结SAM规则，不访问测试像素。"""
import json,time,random
import numpy as np
import torch,yaml
from PIL import Image
from segment_anything import SamPredictor,SamAutomaticMaskGenerator
from .common import ROOT,save,sha,read_mask,map_labels
from .dataset import protocol
from .sam_infer import load_sam,component_prompts,decode_components,fuse_candidates,generate_automatic

def sync_time():
    torch.cuda.synchronize();return time.perf_counter()

def main():
    cfg=yaml.safe_load((ROOT/'configs/task04_segmentation/sam.yaml').read_text(encoding='utf8'))
    paths,split,records=protocol();out=paths['results_root']/'stage04';out.mkdir(parents=True,exist_ok=True)
    frozen_path=out/'sam_rules_frozen.json'
    if frozen_path.exists():
        previous=json.loads(frozen_path.read_text(encoding='utf8'))
        if previous['config_sha256']!=sha(ROOT/'configs/task04_segmentation/sam.yaml'):
            raise ValueError('SAM规则已冻结，拒绝静默改变配置')
    random.seed(cfg['seed']);np.random.seed(cfg['seed']);torch.manual_seed(cfg['seed'])
    ids=sorted(k for k,v in split['assignments'].items() if v['split']==cfg['development_role'])[:cfg['development_count']]
    assert cfg['development_role']=='validation' and len(ids)==6
    model=load_sam(paths['sam_checkpoint']);predictor=SamPredictor(model);results=[]
    with torch.inference_mode():
        for key in ids:
            r=records[key]
            assert sha(paths['dataset_root']/r['image'])==r['image_sha256'] and sha(paths['dataset_root']/r['mask'])==r['mask_sha256']
            image=np.asarray(Image.open(paths['dataset_root']/r['image']).convert('RGB'));gt=map_labels(read_mask(paths['dataset_root']/r['mask']))
            folder=out/key;folder.mkdir(exist_ok=True);prompts=component_prompts(gt);save(folder/'prompts.json',prompts)
            torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();start=sync_time()
            automatic,automatic_execution=generate_automatic(model,image,cfg['automatic']);seconds=sync_time()-start
            coverage=np.zeros(gt.shape,dtype=bool);stack=[]
            for item in automatic:coverage|=item['segmentation'];stack.append(item['segmentation'])
            np.savez_compressed(folder/'automatic_masks.npz',masks=np.stack(stack) if stack else np.empty((0,*gt.shape),dtype=bool))
            areas=[int(a['area']) for a in automatic]
            row={'id':key,'prompt_components':len(prompts),'automatic':{'count':len(automatic),'areas':areas,'area_quantiles':np.percentile(areas,[0,50,90,100]).tolist() if areas else [],'uncovered_fraction':float((~coverage).mean()),'seconds':seconds,'allocated_mib':torch.cuda.max_memory_allocated()/2**20,'reserved_mib':torch.cuda.max_memory_reserved()/2**20}}
            row['automatic']['execution']=automatic_execution
            del automatic
            torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();start=sync_time();predictor.set_image(image);encode=sync_time()-start
            row['prompt_encoding_seconds']=encode
            row['prompt_encoding_allocated_mib']=torch.cuda.max_memory_allocated()/2**20
            row['prompt_encoding_reserved_mib']=torch.cuda.max_memory_reserved()/2**20
            for mode in ['box','point']:
                torch.cuda.reset_peak_memory_stats();start=sync_time()
                masks,scores,execution=decode_components(predictor,prompts,mode,cfg['prompt_batch']);decode=sync_time()-start
                semantic=fuse_candidates(masks,scores,prompts,gt.shape);Image.fromarray(semantic).save(folder/f'{mode}_semantic.png')
                np.savez_compressed(folder/f'{mode}_masks.npz',masks=np.stack(masks),scores=np.array(scores))
                row[mode]={'decode_seconds':decode,'uncovered_fraction':float((semantic==255).mean()),'valid_gt_uncovered_fraction':float(((semantic==255)&(gt!=255)).sum()/max(1,(gt!=255).sum())),'allocated_mib':torch.cuda.max_memory_allocated()/2**20,'reserved_mib':torch.cuda.max_memory_reserved()/2**20,**execution}
            predictor.reset_image();results.append(row);save(out/'development_results.json',{'scope':'six fixed validation images; single cold development runs, not formal benchmark','test_accessed':False,'results':results});print(key,json.dumps(row),flush=True)
            # 自动掩码随机色只表达实例片段，不赋语义；提示结果使用冻结语义颜色。
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            frozen=json.loads((paths['results_root']/'audit/classes_frozen.json').read_text(encoding='utf8'));colors=np.array(frozen['colors'],dtype=np.uint8)
            fig,axes=plt.subplots(1,4,figsize=(14,4),layout='constrained');axes[0].imshow(image);axes[0].set_title('Image')
            canvas=image.copy();rng=np.random.default_rng(cfg['seed'])
            for mask in stack:canvas[mask]=rng.integers(0,256,3)
            axes[1].imshow(canvas);axes[1].set_title('Automatic: class-agnostic')
            for ax,mode in zip(axes[2:],['box','point']):
                labels=np.asarray(Image.open(folder/f'{mode}_semantic.png'));rgb=np.full((*labels.shape,3),[255,0,255],dtype=np.uint8);valid=labels!=255;rgb[valid]=colors[labels[valid]];ax.imshow(rgb);ax.set_title(f'GT-derived {mode}; magenta=uncovered')
            for ax in axes:ax.axis('off')
            fig.savefig(folder/'comparison.png',dpi=160);plt.close(fig)
    save(out/'sam_rules_frozen.json',{'status':'frozen_after_engineering_verification','rules':cfg,'config_sha256':sha(ROOT/'configs/task04_segmentation/sam.yaml'),'mapping_sha256':sha(paths['results_root']/'audit/classes_frozen.json'),'split_sha256':sha(paths['results_root']/'splits/split.json'),'checkpoint_sha256':sha(paths['sam_checkpoint']),'development_ids':ids,'test_accessed':False,'prompt_prior':'GT class and connected components; not automatic semantic segmentation','timing':'CUDA synchronized wall time; cold single-image development probe, not pure GPU benchmark'})

if __name__=='__main__':
    try:main()
    except Exception:
        import traceback
        from .common import settings
        _,paths=settings();save(paths['results_root']/'stage04/failure.json',{'traceback':traceback.format_exc(),'time':time.time()})
        raise
