"""任务四本地代码部署 SAM 核心推理与融合接口（摘自 src/task04_segmentation/sam_infer.py）。"""
import numpy as np
import torch
from segment_anything import sam_model_registry, SamPredictor


def load_sam(checkpoint, device='cuda'):
    """加载本地冻结的 SAM ViT-B 官方权重，仅用于前向推理并关闭梯度计算。"""
    model = sam_model_registry['vit_b'](checkpoint=str(checkpoint)).to(device).eval()
    model.requires_grad_(False)
    return model


@torch.inference_mode()
def decode_components(predictor, prompts, mode, batch_size=8):
    """复用单次 set_image 图像编码，按批次解码框/点提示并自动应对显存 OOM。"""
    masks, scores, offset, failures = [], [], 0, []
    while offset < len(prompts):
        chunk = prompts[offset:offset + batch_size]
        try:
            boxes = coords = labels = None
            if mode == 'box':
                # 将原始图像坐标系下的 GT 外接框映射至 SAM 输入尺度
                boxes = torch.as_tensor(
                    predictor.transform.apply_boxes(
                        np.array([p['box'] for p in chunk]), predictor.original_size),
                    dtype=torch.float32, device=predictor.device)
            elif mode == 'point':
                # 将连通区域内部最深点映射至 SAM 输入尺度，点标签恒为前景 1
                coords = torch.as_tensor(
                    predictor.transform.apply_coords(
                        np.array([p['point'] for p in chunk]), predictor.original_size),
                    dtype=torch.float32, device=predictor.device)[:, None, :]
                labels = torch.ones((len(chunk), 1), dtype=torch.int64, device=predictor.device)
            else:
                raise ValueError(mode)
            # 启用多候选输出并按 SAM 自身预测质量分数 argmax 择优
            m, s, _ = predictor.predict_torch(
                point_coords=coords, point_labels=labels, boxes=boxes, multimask_output=True)
            best = s.argmax(1)
            indices = torch.arange(len(chunk), device=s.device)
            masks.extend(m[indices, best].cpu().numpy())
            scores.extend(s[indices, best].cpu().tolist())
            offset += len(chunk)
        except torch.cuda.OutOfMemoryError as exc:
            # 显存不足时记录并将提示批大小减半重试，保障 8GB 显存稳定完成全部测试图
            failures.append({'offset': offset, 'batch': batch_size, 'error': str(exc)})
            torch.cuda.empty_cache()
            if batch_size == 1:
                raise
            batch_size = max(1, batch_size // 2)
    return masks, scores, {'actual_final_batch': batch_size, 'oom_retries': failures}


def fuse_candidates(masks, scores, prompts, shape):
    """按预测分数降序融合全部连通区域候选掩码（先到先占，未覆盖像素保留拒识值 255）。"""
    result = np.full(shape, 255, dtype=np.uint8)
    for i in sorted(range(len(prompts)), key=lambda i: (-float(scores[i]), prompts[i]['id'])):
        result[masks[i] & (result == 255)] = prompts[i]['class_id']
    return result
