"""任务四本地 SAM 推理与掩码融合核心代码（摘自 src/task04_segmentation/sam_infer.py）。"""
import numpy as np
import torch
from segment_anything import sam_model_registry, SamPredictor


def load_sam(checkpoint, device='cuda'):
    # 加载本地 ViT-B 权重，仅前向推理
    model = sam_model_registry['vit_b'](checkpoint=str(checkpoint)).to(device).eval()
    model.requires_grad_(False)
    return model


@torch.inference_mode()
def decode_components(predictor, prompts, mode, batch_size=8):
    # 复用单次图像编码批量解码提示；显存不够时自动减半 batch 重试
    masks, scores, offset, failures = [], [], 0, []
    while offset < len(prompts):
        chunk = prompts[offset:offset + batch_size]
        try:
            boxes = coords = labels = None
            if mode == 'box':
                boxes = torch.as_tensor(
                    predictor.transform.apply_boxes(
                        np.array([p['box'] for p in chunk]), predictor.original_size),
                    dtype=torch.float32, device=predictor.device)
            elif mode == 'point':
                coords = torch.as_tensor(
                    predictor.transform.apply_coords(
                        np.array([p['point'] for p in chunk]), predictor.original_size),
                    dtype=torch.float32, device=predictor.device)[:, None, :]
                labels = torch.ones((len(chunk), 1), dtype=torch.int64, device=predictor.device)
            else:
                raise ValueError(mode)
            # 多候选输出按 SAM 自身预测分选最优掩码
            m, s, _ = predictor.predict_torch(
                point_coords=coords, point_labels=labels, boxes=boxes, multimask_output=True)
            best = s.argmax(1)
            indices = torch.arange(len(chunk), device=s.device)
            masks.extend(m[indices, best].cpu().numpy())
            scores.extend(s[indices, best].cpu().tolist())
            offset += len(chunk)
        except torch.cuda.OutOfMemoryError as exc:
            failures.append({'offset': offset, 'batch': batch_size, 'error': str(exc)})
            torch.cuda.empty_cache()
            if batch_size == 1:
                raise
            batch_size = max(1, batch_size // 2)
    return masks, scores, {'actual_final_batch': batch_size, 'oom_retries': failures}


def fuse_candidates(masks, scores, prompts, shape):
    # 按得分从高到低写入类别，未覆盖像素保持 255
    result = np.full(shape, 255, dtype=np.uint8)
    for i in sorted(range(len(prompts)), key=lambda i: (-float(scores[i]), prompts[i]['id'])):
        result[masks[i] & (result == 255)] = prompts[i]['class_id']
    return result
