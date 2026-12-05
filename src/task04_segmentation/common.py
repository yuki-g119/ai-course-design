"""任务四公共配置与只读标签处理；类别0始终是有效类别。"""
from pathlib import Path
import hashlib,json
import numpy as np
import yaml
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
def settings():
    paths=yaml.safe_load((ROOT/'configs/paths.local.yaml').read_text(encoding='utf-8'))
    cfg=yaml.safe_load((ROOT/'configs/task04_segmentation/audit.yaml').read_text(encoding='utf-8'))
    return cfg,{k:ROOT/v for k,v in paths['task04'].items()}
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');temporary.replace(path)
def read_mask(path):
    # 先以浮点读取并验证整数性，避免静默把非法小数截断。
    mask=np.loadtxt(path)
    if mask.ndim!=2 or not np.isfinite(mask).all() or not np.equal(mask,np.floor(mask)).all():
        raise ValueError(f'标签不是有限二维整数矩阵：{path}')
    if not set(np.unique(mask))<=set(range(8))|{-1}:raise ValueError(f'非法语义标签：{path}')
    return mask.astype(np.int16)
def map_labels(mask):
    if not set(np.unique(mask))<=set(range(8))|{-1}:raise ValueError('标签仅允许-1和0—7')
    return np.where(mask==-1,255,mask).astype(np.uint8)
def resize_pad(image,mask,size):
    """参考预处理：RGB双线性，标签最近邻，新增标签边缘填255。size为宽、高。"""
    if image.size!=(mask.shape[1],mask.shape[0]):raise ValueError('图像标签尺寸不一致')
    width,height=size;scale=min(width/image.width,height/image.height)
    w,h=max(1,round(image.width*scale)),max(1,round(image.height*scale))
    rgb=Image.new('RGB',size,(124,116,104));target=Image.new('L',size,255)
    offset=((width-w)//2,(height-h)//2)
    rgb.paste(image.resize((w,h),Image.Resampling.BILINEAR),offset)
    target.paste(Image.fromarray(map_labels(mask)).resize((w,h),Image.Resampling.NEAREST),offset)
    return rgb,np.asarray(target)
