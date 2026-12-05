"""SAM代码接口：自动模式无语义，框/点提示来源必须随结果记录。"""
import numpy as np
import torch
from segment_anything import sam_model_registry,SamPredictor,SamAutomaticMaskGenerator
from scipy.ndimage import label,distance_transform_edt

def load_sam(checkpoint,device='cuda'):
    # 原始官方state_dict；SAM只做推理，不启用训练梯度。
    model=sam_model_registry['vit_b'](checkpoint=str(checkpoint)).to(device).eval()
    model.requires_grad_(False)
    return model

def gt_prompt(mask,preferred_class=7):
    """只用于标注先验提示评测；选首选类最大4连通块，点取内部最深处。"""
    classes=[preferred_class]+[c for c in range(8) if c!=preferred_class]
    for c in classes:
        components,n=label(mask==c)
        if not n:continue
        sizes=np.bincount(components.ravel());sizes[0]=0;region=components==sizes.argmax()
        ys,xs=np.where(region);distance=distance_transform_edt(np.pad(region,1))[1:-1,1:-1]
        y,x=np.unravel_index(np.argmax(distance),distance.shape)
        return {'class_id':c,'box_xyxy':np.array([xs.min(),ys.min(),xs.max()+1,ys.max()+1],dtype=np.float32),
                'point_xy':np.array([[x,y]],dtype=np.float32),'point_labels':np.array([1],dtype=np.int32),
                'source':'GT connected component; not automatic or no-prior semantic evaluation'}
    raise ValueError('没有有效提示区域')

@torch.inference_mode()
def predict_numpy(predictor,box=None,point_coords=None,point_labels=None,multimask_output=True):
    """兼容BF16的NumPy出口：只在适配层显式float转换，不修改官方包。"""
    if not predictor.is_image_set:raise ValueError('必须先set_image')
    device=predictor.device;coords=labels=boxes=None
    if point_coords is not None:
        if point_labels is None:raise ValueError('点坐标必须带正负标签')
        transformed=predictor.transform.apply_coords(point_coords,predictor.original_size)
        coords=torch.as_tensor(transformed,dtype=torch.float32,device=device)[None]
        labels=torch.as_tensor(point_labels,dtype=torch.int64,device=device)[None]
    if box is not None:
        transformed=predictor.transform.apply_boxes(np.asarray(box).reshape(1,4),predictor.original_size)
        boxes=torch.as_tensor(transformed,dtype=torch.float32,device=device)
    masks,scores,low_res=predictor.predict_torch(point_coords=coords,point_labels=labels,boxes=boxes,
                                               multimask_output=multimask_output,return_logits=False)
    return masks[0].cpu().numpy(),scores[0].float().cpu().numpy(),low_res[0].float().cpu().numpy()

@torch.inference_mode()
def prompt_masks(predictor,image,prompt):
    predictor.set_image(image)
    box_masks,box_scores,_=predict_numpy(predictor,box=prompt['box_xyxy'],multimask_output=True)
    point_masks,point_scores,_=predict_numpy(predictor,point_coords=prompt['point_xy'],point_labels=prompt['point_labels'],multimask_output=True)
    # 按模型自身质量选择，不用真值IoU选择多候选。
    return box_masks[np.argmax(box_scores)],point_masks[np.argmax(point_scores)]

def automatic_generator(model,points_per_side=8,points_per_batch=8):
    return SamAutomaticMaskGenerator(model,points_per_side=points_per_side,points_per_batch=points_per_batch,
                                     crop_n_layers=0,min_mask_region_area=0,output_mode='binary_mask')

@torch.inference_mode()
def generate_automatic(model,image,parameters):
    """OOM时记录并将网格点解码批量减半；不降低网格密度、不丢图。"""
    parameters=dict(parameters);failures=[]
    while True:
        generator=SamAutomaticMaskGenerator(model,**parameters,output_mode='binary_mask')
        try:
            masks=generator.generate(image)
            return masks,{'actual_points_per_batch':parameters['points_per_batch'],'oom_retries':failures}
        except torch.cuda.OutOfMemoryError as exc:
            failures.append({'batch':parameters['points_per_batch'],'error':str(exc)})
            if parameters['points_per_batch']==1:raise
            del generator;torch.cuda.empty_cache()
            parameters['points_per_batch']=max(1,parameters['points_per_batch']//2)

def component_prompts(mask):
    """全部有效类别的4连通区域；不筛掉小区域，顺序为类别、扫描组件编号。"""
    result=[]
    for c in range(8):
        components,n=label(mask==c)
        for k in range(1,n+1):
            region=components==k;ys,xs=np.where(region)
            distance=distance_transform_edt(np.pad(region,1))[1:-1,1:-1]
            y,x=np.unravel_index(np.argmax(distance),distance.shape)
            result.append({'id':len(result),'class_id':c,'area':len(xs),
                           'box':[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)],'point':[int(x),int(y)]})
    return result

def fuse_candidates(masks,scores,prompts,shape):
    """分数降序，平分按组件ID；先到先占，未覆盖255，不按GT裁切预测。"""
    result=np.full(shape,255,dtype=np.uint8)
    for i in sorted(range(len(prompts)),key=lambda i:(-float(scores[i]),prompts[i]['id'])):
        result[masks[i] & (result==255)]=prompts[i]['class_id']
    return result

def semantic_prompt_metrics(prediction,target):
    """预测255是拒识，不是真值ignore；8×9矩阵末列计未覆盖，避免虚高分。"""
    p=np.asarray(prediction);t=np.asarray(target)
    if p.shape!=t.shape:raise ValueError('形状不同')
    valid=t!=255;p=p[valid].astype(np.int64);t=t[valid].astype(np.int64)
    if not np.all((t>=0)&(t<8)) or not np.all(((p>=0)&(p<8))|(p==255)):raise ValueError('非法类别')
    p=np.where(p==255,8,p);matrix=np.bincount(t*9+p,minlength=72).reshape(8,9)
    tp=np.diag(matrix[:,:8]);gt=matrix.sum(1);pred=matrix[:,:8].sum(0)
    def mean(n,d):return float(np.mean(n[d>0]/d[d>0])) if np.any(d>0) else None
    return {'confusion_with_reject':matrix.tolist(),'miou':mean(tp,gt+pred-tp),
            'macro_dice':mean(2*tp,gt+pred),'mean_pixel_accuracy':mean(tp,gt),
            'pixel_accuracy':float(tp.sum()/gt.sum()) if gt.sum() else None,
            'valid_gt_uncovered_fraction':float(matrix[:,8].sum()/gt.sum()) if gt.sum() else None}

@torch.inference_mode()
def decode_components(predictor,prompts,mode,batch_size=8):
    """复用set_image编码；批量提示按模型分数选候选，不用GT IoU。"""
    masks=[];scores=[];offset=0;failures=[]
    while offset<len(prompts):
        chunk=prompts[offset:offset+batch_size]
        try:
            boxes=coords=labels=None
            if mode=='box':
                boxes=torch.as_tensor(predictor.transform.apply_boxes(np.array([p['box'] for p in chunk]),predictor.original_size),dtype=torch.float32,device=predictor.device)
            elif mode=='point':
                coords=torch.as_tensor(predictor.transform.apply_coords(np.array([p['point'] for p in chunk]),predictor.original_size),dtype=torch.float32,device=predictor.device)[:,None,:]
                labels=torch.ones((len(chunk),1),dtype=torch.int64,device=predictor.device)
            else:raise ValueError(mode)
            m,s,_=predictor.predict_torch(point_coords=coords,point_labels=labels,boxes=boxes,multimask_output=True)
            best=s.argmax(1);indices=torch.arange(len(chunk),device=s.device)
            masks.extend(m[indices,best].cpu().numpy());scores.extend(s[indices,best].cpu().tolist());offset+=len(chunk)
        except torch.cuda.OutOfMemoryError as exc:
            failures.append({'offset':offset,'batch':batch_size,'error':str(exc)})
            torch.cuda.empty_cache()
            if batch_size==1:raise
            batch_size=max(1,batch_size//2)
    return masks,scores,{'actual_final_batch':batch_size,'oom_retries':failures}
