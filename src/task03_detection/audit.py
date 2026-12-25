"""任务三只读审计：严格检查本地YOLO检测标签，不修改图片或划分。"""
import argparse,hashlib,json,math
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import yaml
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
SUFFIXES={'.jpg','.jpeg','.png','.bmp','.webp','.tif','.tiff'}

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def describe(values):
    if not values:return {'n':0}
    x=np.asarray(values,dtype=float)
    return {'n':len(x),'mean':float(x.mean()),'min':float(x.min()),
            'p50_p90_p95_p99':np.percentile(x,[50,90,95,99]).tolist(),'max':float(x.max())}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',default='configs/task03_detection/audit.yaml');parser.add_argument('--root');args=parser.parse_args()
    cfg=yaml.safe_load((ROOT/args.config).read_text(encoding='utf-8'))
    root=Path(args.root) if args.root else ROOT/cfg['dataset_root'];root=root.resolve()
    out=ROOT/cfg['output_root'];out.mkdir(parents=True,exist_ok=True)
    yaml_path=root/'african-wildlife.yaml'
    if not yaml_path.exists():raise FileNotFoundError(f'未找到数据定义: {yaml_path}')
    definition=yaml.safe_load(yaml_path.read_text(encoding='utf-8'));names=definition['names']
    if isinstance(names,list):names=dict(enumerate(names))
    names={int(k):v for k,v in names.items()}
    formats={'yolo_txt':len(list((root/'labels').rglob('*.txt'))),'voc_xml':len(list(root.rglob('*.xml'))),'json':len(list(root.rglob('*.json')))}
    tasks=[];orphans=[];collisions=[]
    for split in ['train','val','test']:
        images=sorted(p for p in (root/'images'/split).rglob('*') if p.is_file() and p.suffix.lower() in SUFFIXES)
        labels=set((root/'labels'/split).rglob('*.txt'));matched=set();stems=Counter()
        for p in images:
            rel=p.relative_to(root/'images'/split);label=(root/'labels'/split/rel).with_suffix('.txt')
            matched.add(label);stems[str(rel.with_suffix(''))]+=1;tasks.append((split,p,label))
        orphans.extend(str(p.relative_to(root)) for p in labels-matched)
        collisions.extend({'split':split,'stem':s} for s,n in stems.items() if n>1)
    def inspect(task):
        split,path,label=task;errors=[];boxes=[];width=height=None
        r={'split':split,'image':path.relative_to(root).as_posix(),'label':label.relative_to(root).as_posix(),'sha256':digest(path)}
        try:
            with Image.open(path) as im:im.verify()
            with Image.open(path) as im:im.load();width,height=im.size
        except Exception as e:errors.append({'type':'damaged_image','detail':str(e)})
        r.update(width=width,height=height,missing_label=not label.exists(),empty_label=False,duplicate_annotation_lines=0)
        if not label.exists():errors.append({'type':'missing_label'})
        else:
            r['label_sha256']=digest(label)
            try:
                lines=label.read_text(encoding='utf-8-sig').splitlines();nonempty=[line.strip() for line in lines if line.strip()]
                r['empty_label']=not nonempty;r['duplicate_annotation_lines']=len(nonempty)-len(set(nonempty))
                for number,line in enumerate(lines,1):
                    if not line.strip():continue
                    parts=line.split()
                    try:
                        if len(parts)!=5:raise ValueError('检测标签应为class cx cy w h五列')
                        values=list(map(float,parts));c,cx,cy,w,h=values
                        if not all(math.isfinite(v) for v in values):raise ValueError('NaN/Inf')
                        if not c.is_integer() or int(c) not in names:raise ValueError('类别编号非法')
                        if not all(0<=v<=1 for v in [cx,cy,w,h]) or w<=0 or h<=0:raise ValueError('归一化坐标越界或宽高非正')
                        eps=cfg['coordinate_tolerance']
                        if min(cx-w/2,cy-h/2)<-eps or max(cx+w/2,cy+h/2)>1+eps:raise ValueError('框边缘越出图像')
                        box={'class':int(c),'cx':cx,'cy':cy,'w':w,'h':h,'relative_area':w*h}
                        if width and height:
                            scale=cfg['reference_imgsz']/max(width,height)
                            box.update(aspect_ratio=w*width/(h*height),projected_area=w*width*h*height*scale**2)
                        boxes.append(box)
                    except ValueError as e:errors.append({'type':'invalid_annotation','line':number,'detail':str(e),'text':line})
            except UnicodeError as e:errors.append({'type':'label_encoding','detail':str(e)})
        r.update(boxes=boxes,errors=errors);return r
    with ThreadPoolExecutor(max_workers=cfg['workers']) as pool:records=list(pool.map(inspect,tasks))
    groups=defaultdict(list)
    for r in records:groups[r['sha256']].append(r)
    duplicates=[{'sha256':k,'images':[r['image'] for r in rows],'splits':sorted({r['split'] for r in rows}),
                 'annotation_hashes':sorted({r.get('label_sha256','MISSING') for r in rows})}
                for k,rows in groups.items() if len(rows)>1]
    summaries={}
    for split in ['train','val','test']:
        rows=[r for r in records if r['split']==split];boxes=[b for r in rows for b in r['boxes']];counts=Counter(b['class'] for b in boxes)
        summaries[split]={'images':len(rows),'valid_instances':len(boxes),'class_instances':{names[c]:counts[c] for c in names},
            'class_image_counts':{names[c]:sum(any(b['class']==c for b in r['boxes']) for r in rows) for c in names},
            'empty_labels':sum(r['empty_label'] for r in rows),'missing_labels':sum(r['missing_label'] for r in rows),
            'damaged_images':sum(any(e['type']=='damaged_image' for e in r['errors']) for r in rows),
            'error_records':sum(bool(r['errors']) for r in rows),'duplicate_annotation_lines':sum(r['duplicate_annotation_lines'] for r in rows),
            'relative_area':describe([b['relative_area'] for b in boxes]),'aspect_ratio':describe([b['aspect_ratio'] for b in boxes if 'aspect_ratio' in b]),
            'normalized_width':describe([b['w'] for b in boxes]),'normalized_height':describe([b['h'] for b in boxes]),
            'relative_area_below_1pct':sum(b['relative_area']<cfg['small_relative_area'] for b in boxes),
            'small_after_letterbox640_area_below32sq':sum(b.get('projected_area',float('inf'))<32**2 for b in boxes),
            'image_width':describe([r['width'] for r in rows if r['width']]),'image_height':describe([r['height'] for r in rows if r['height']])}
    result={'root':str(root),'formats':formats,'names':names,'splits':summaries,'duplicate_groups':len(duplicates),
            'cross_split_duplicate_groups':sum(len(g['splits'])>1 for g in duplicates),'orphan_labels':orphans,'stem_collisions':collisions,
            'small_definition':'relative area <0.01; separately projected letterbox640 bbox area <32*32 pixels, not official COCO evaluation',
            'protocol':'read-only audit; test statistics descriptive only, never used for tuning; no split modifications',
            'validity':'invalid annotations excluded from descriptive box distributions, retained in error records'}
    for name,value in [('summary.json',result),('records.json',records),('duplicates.json',duplicates)]:
        (out/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=True,indent=2))
if __name__=='__main__':main()
