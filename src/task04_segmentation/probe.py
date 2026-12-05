"""阶段二真实工程探测：只读训练子样本，绝不形成正式实验指标。"""
import gc,importlib.metadata,json,time,traceback,random
import numpy as np
import torch,yaml
from PIL import Image
from .common import ROOT,settings,save,read_mask
from .dataset import StanfordBackground,restore_logits,protocol
from .models import build
from .losses import segmentation_loss
from .sam_infer import load_sam,gt_prompt,automatic_generator,predict_numpy

def main():
    _,paths=settings();cfg=yaml.safe_load((ROOT/'configs/task04_segmentation/probe.yaml').read_text())
    torch.set_num_threads(4);random.seed(cfg['seed']);np.random.seed(cfg['seed']);torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed'])
    torch.backends.cudnn.benchmark=False
    if not torch.cuda.is_bf16_supported():raise RuntimeError('当前方案需要BF16支持，不能静默切换')
    out=paths['results_root']/'stage02';result={'purpose':cfg['purpose'],'config':cfg,
        'environment':{name:importlib.metadata.version(name) for name in ['torch','torchvision','timm','segmentation-models-pytorch','segment-anything']},
        'gpu':torch.cuda.get_device_name(0),'total_memory_mib':torch.cuda.get_device_properties(0).total_memory/2**20,
        'segmentation':{},'sam':{},'final_test_accessed':False}
    def write():save(out/'probe_results.json',result)
    write()
    for kind in ['unet','deeplabv3plus']:
        info={'initialization':'ImageNet ResNet34 encoder + newly initialized segmentation decoder','probes':[]};result['segmentation'][kind]=info
        try:
            model=build(kind,True).cuda()
            for size in cfg['sizes_wh']:
                dataset=StanfordBackground('train',tuple(size),limit=max(cfg['micro_batches']))
                samples=[dataset[i] for i in range(len(dataset))]
                for micro in cfg['micro_batches']:
                    gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4)
                    row={'size_wh':size,'micro_batch':micro,'precision':'bf16','steps':cfg['steps'],'sample_ids':[s[3] for s in samples[:micro]]}
                    try:
                        x=torch.stack([s[0] for s in samples[:micro]]).cuda();y=torch.stack([s[1] for s in samples[:micro]]).cuda()
                        model.train();torch.cuda.synchronize();start=time.perf_counter()
                        for _ in range(cfg['steps']):
                            optimizer.zero_grad(set_to_none=True)
                            with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(x);loss=segmentation_loss(logits,y,dice_weight=1.)
                            if not torch.isfinite(loss):raise ValueError('非有限损失')
                            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
                        torch.cuda.synchronize();row.update(status='passed',training_wall_ms=(time.perf_counter()-start)*1000,
                            peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                            output_shape=list(logits.shape))
                        # 恢复每个原始尺寸，并检查无空间维错配；不计算正式mIoU。
                        restored=restore_logits(logits[:1].float(),samples[0][2]);assert restored.shape[-2:]==samples[0][2]['original_hw']
                        row['restored_hw']=list(restored.shape[-2:]);del restored
                    except torch.cuda.OutOfMemoryError:row['status']='oom'
                    finally:
                        optimizer.zero_grad(set_to_none=True);del optimizer
                        if 'x' in locals():del x
                        if 'y' in locals():del y
                        if 'logits' in locals():del logits
                        if 'loss' in locals():del loss
                        gc.collect();torch.cuda.empty_cache()
                    info['probes'].append(row);write();print(kind,row,flush=True)
            del model;gc.collect();torch.cuda.empty_cache()
        except Exception:info['error']=traceback.format_exc();write();print(info['error'],flush=True)
    try:
        paths,split,records=protocol();key=next(k for k in sorted(split['assignments']) if split['assignments'][k]['split']=='train' and records[k]['pixel_counts'][7]>0)
        record=records[key];image=np.asarray(Image.open(paths['dataset_root']/record['image']).convert('RGB'));mask=read_mask(paths['dataset_root']/record['mask']);prompt=gt_prompt(mask)
        result['sam'].update(sample_id=key,prompt_source=prompt['source'],model='vit_b',image_hw=list(image.shape[:2]))
        started=time.perf_counter();sam=load_sam(paths['sam_checkpoint']);torch.cuda.synchronize();result['sam']['load_seconds']=time.perf_counter()-started
        from segment_anything import SamPredictor
        masks={}
        for precision in ['fp32','bf16']:
            predictor=SamPredictor(sam);gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
            row={'precision':precision,'timing_boundary':'synchronized wall; set_image includes CPU resize/H2D/encoder; predict includes prompt transform/decoder/D2H'}
            try:
                with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16,enabled=precision=='bf16'):
                    torch.cuda.synchronize();start=time.perf_counter();predictor.set_image(image);torch.cuda.synchronize();row['set_image_ms']=(time.perf_counter()-start)*1000
                    start=time.perf_counter();box,scores,_=predict_numpy(predictor,box=prompt['box_xyxy'],multimask_output=True);torch.cuda.synchronize();row['cached_box_predict_ms']=(time.perf_counter()-start)*1000
                    start=time.perf_counter();point,point_scores,_=predict_numpy(predictor,point_coords=prompt['point_xy'],point_labels=prompt['point_labels'],multimask_output=True);torch.cuda.synchronize();row['cached_point_predict_ms']=(time.perf_counter()-start)*1000
                selected=box[np.argmax(scores)];assert selected.shape==mask.shape;assert point.shape[-2:]==mask.shape
                if precision=='fp32':
                    native_masks,native_scores,_=predictor.predict(box=prompt['box_xyxy'],multimask_output=True)
                    assert np.array_equal(box,native_masks) and np.allclose(scores,native_scores,atol=1e-6)
                    row['adapter_matches_official_fp32']=True
                masks[precision]=selected;row.update(status='passed',mask_shape=list(selected.shape),peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
            except Exception:row.update(status='failed',error=traceback.format_exc())
            finally:predictor.reset_image();del predictor;gc.collect();torch.cuda.empty_cache()
            result['sam'][precision]=row;write();print('sam',row,flush=True)
        if len(masks)==2:
            a,b=masks['fp32'],masks['bf16'];result['sam']['precision_mask_agreement_iou']=float((a&b).sum()/max(1,(a|b).sum()))
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            generator=automatic_generator(sam,cfg['sam_automatic_points_per_side'],cfg['sam_automatic_points_per_batch'])
            torch.cuda.synchronize();start=time.perf_counter();automatic=generator.generate(image);torch.cuda.synchronize()
        result['sam']['automatic']={'status':'passed','precision':'fp32','points_per_side':cfg['sam_automatic_points_per_side'],
            'points_per_batch':cfg['sam_automatic_points_per_batch'],'crop_layers':0,'mask_count':len(automatic),
            'wall_ms':(time.perf_counter()-start)*1000,'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,'peak_reserved_mib':torch.cuda.max_memory_reserved()/2**20,
            'scope':'class-agnostic engineering probe, not eight-class semantic mIoU'}
        # 保存实际掩码，供后续可视核查；不输出质量指标。
        np.savez_compressed(out/'sam_smoke_masks.npz',image=image,**masks)
        del sam;gc.collect();torch.cuda.empty_cache()
    except Exception:result['sam']['error']=traceback.format_exc();print(result['sam']['error'],flush=True)
    write();print('阶段二探测结束。正式训练未启动。',flush=True)
if __name__=='__main__':main()
