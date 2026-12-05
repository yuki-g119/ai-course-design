"""全数据只读审计；类别叠图是待人工确认的候选映射，不自动宣布语义已核实。"""
import argparse,hashlib,itertools,traceback
from collections import Counter
import numpy as np
from PIL import Image
from scipy.ndimage import label
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from .common import ROOT,settings,sha,save,read_mask

def dhash(image):
    a=np.asarray(image.convert('L').resize((9,8),Image.Resampling.BILINEAR))
    return int(''.join('1' if v else '0' for v in (a[:,1:]>a[:,:-1]).ravel()),2)

def confirm_mapping(cfg,paths):
    """人工或获用户授权的Agent看过叠图后显式冻结；不重推断或改标签。"""
    out=paths['results_root']/'audit'
    import json
    report=json.loads((out/'audit.json').read_text(encoding='utf-8'))
    if report['errors']:raise ValueError('存在审计错误，不能冻结')
    if report['audit_config']!=cfg:raise ValueError('审计后配置变化，请重跑审计并重新查看叠图')
    for r in report['records']:
        if sha(paths['dataset_root']/r['image'])!=r['image_sha256'] or sha(paths['dataset_root']/r['mask'])!=r['mask_sha256']:
            raise ValueError('审计后原始文件变化，必须重跑审计')
    mapping={'status':'user_confirmed_via_explicit_command','raw_to_train':{str(c):c for c in range(8)},
             'unknown_raw':-1,'ignore_index':255,'classes':cfg['classes'],'colors':cfg['colors'],
             'audit_sha256':sha(out/'audit.json')}
    dest=out/'classes_frozen.json'
    if dest.exists():
        if json.loads(dest.read_text(encoding='utf-8'))!=mapping:raise ValueError('拒绝覆盖不同的冻结映射')
    else:save(dest,mapping)
    print('类别映射已按显式确认冻结。')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--confirm-mapping',action='store_true');args=parser.parse_args()
    cfg,paths=settings();out=paths['results_root']/'audit';out.mkdir(parents=True,exist_ok=True)
    if args.confirm_mapping:confirm_mapping(cfg,paths);return
    root=paths['dataset_root'];images={p.stem:p for p in sorted((root/'images').glob('*.jpg'))}
    masks={p.name.removesuffix('.regions.txt'):p for p in sorted((root/'labels').glob('*.regions.txt'))}
    errors=[];records=[];thumbnails={};hashes={};pixel_counts=np.zeros(8,dtype=np.int64);unknown=0
    if len(images)!=cfg['expected_images']:errors.append(f'图像数与配置不符：{len(images)}')
    if set(images)!=set(masks):errors.append({'missing_masks':sorted(set(images)-set(masks)),'missing_images':sorted(set(masks)-set(images))})
    for index,key in enumerate(sorted(set(images)&set(masks))):
        try:
            with Image.open(images[key]) as image:image.verify()
            with Image.open(images[key]) as image:rgb=image.convert('RGB');rgb.load()
            mask=read_mask(masks[key])
            if mask.shape!=(rgb.height,rgb.width):raise ValueError('原图与标签尺寸不一致')
            if np.all(mask==-1):raise ValueError('全忽略标签')
            counts=np.bincount(mask[mask>=0],minlength=8);pixel_counts+=counts;unknown+=int((mask==-1).sum())
            components=[]
            for c in range(8):
                # 明确采用4连通；忽略像素不连接有效区域。
                cc,n=label(mask==c);sizes=np.bincount(cc.ravel())[1:]
                components.append({'count':n,'min':int(sizes.min()) if n else None,
                    'median':float(np.median(sizes)) if n else None,'max':int(sizes.max()) if n else None,
                    'small':{str(t):int((sizes<=t).sum()) for t in cfg['small_component_pixels']}})
            r={'id':key,'image':images[key].relative_to(root).as_posix(),'mask':masks[key].relative_to(root).as_posix(),
               'height':rgb.height,'width':rgb.width,'image_sha256':sha(images[key]),'mask_sha256':sha(masks[key]),
               'decoded_rgb_sha256':hashlib.sha256(np.asarray(rgb).tobytes()+str(rgb.size).encode()).hexdigest(),
               'pixel_counts':counts.tolist(),'unknown_pixels':int((mask==-1).sum()),'components':components,'dhash':dhash(rgb)}
            records.append(r);thumbnails[key]=np.asarray(rgb.resize((32,32),Image.Resampling.BILINEAR),dtype=np.float32)/255
        except Exception as exc:errors.append({'id':key,'error':str(exc)})
        if index%100==0:print(f'已检查{index+1}张',flush=True)
    duplicate=[]
    for field in ['image_sha256','decoded_rgb_sha256']:
        groups={}
        for r in records:groups.setdefault(r[field],[]).append(r)
        for value,group in groups.items():
            if len(group)>1:duplicate.append({'kind':field,'ids':[r['id'] for r in group],
                'mask_hashes_differ':len({r['mask_sha256'] for r in group})>1})
    near=[]
    for a,b in itertools.combinations(records,2):
        distance=(a['dhash']^b['dhash']).bit_count()
        if distance<=cfg['near_duplicate_hamming']:
            rmse=float(np.sqrt(np.mean((thumbnails[a['id']]-thumbnails[b['id']])**2)))
            if rmse<=cfg['near_duplicate_rgb_rmse']:near.append({'ids':[a['id'],b['id']],'hamming':distance,'rgb_rmse':rmse})
    # 数据包中的划分候选仅列出，不能凭文件名声称是官方协议。
    candidates=[str(p.relative_to(root)) for p in root.rglob('*') if p.is_file() and any(s in p.name.lower() for s in ['train','test','val','split'])]
    valid=int(pixel_counts.sum());summary={'images':len(images),'semantic_masks':len(masks),'valid_records':len(records),
        'valid_pixels':valid,'unknown_pixels':unknown,'ignore_index':255,'raw_values':([-1] if unknown else [])+[c for c in range(8) if pixel_counts[c]],
        'official_split_verified':False,'split_candidate_files':candidates,'mapping_status':'pending_user_overlay_confirmation',
        'classes':[{'id':c,'candidate_name':name,'pixels':int(pixel_counts[c]),'valid_pixel_fraction':float(pixel_counts[c]/valid) if valid else None,
          'image_presence':sum(r['pixel_counts'][c]>0 for r in records),
          'components':sum(r['components'][c]['count'] for r in records),
          'small_components':{str(t):sum(r['components'][c]['small'][str(t)] for r in records) for t in cfg['small_component_pixels']}}
          for c,name in enumerate(cfg['classes'])]}
    save(out/'audit.json',{'summary':summary,'records':records,'errors':errors,'duplicates':duplicate,'near_candidates':near,
         'near_scope':'all image pairs, dHash plus RGB thumbnail RMSE; conservative groups, not proven semantic duplicates',
         'audit_config':cfg})
    save(out/'classes_candidate.json',{'status':'pending_user_confirmation','classes':cfg['classes'],'colors':cfg['colors'],'raw_to_train':{str(c):c for c in range(8)},'ignore_raw':-1,'ignore_index':255})
    if errors:raise RuntimeError(f'审计发现{len(errors)}项错误，详见audit.json；未生成叠图或有效划分。')
    overlay=out/'overlays';overlay.mkdir(exist_ok=True)
    for c in range(8):
        chosen=sorted([r for r in records if r['pixel_counts'][c]],key=lambda r:(-r['pixel_counts'][c],r['id']))[:cfg['overlay_examples_per_class']]
        for rank,r in enumerate(chosen):
            rgb=np.asarray(Image.open(root/r['image']).convert('RGB'));mask=read_mask(root/r['mask']);colors=np.array(cfg['colors'],dtype=np.uint8)
            color=np.full_like(rgb,255);validmask=mask>=0;color[validmask]=colors[mask[validmask]]
            mixed=rgb.copy();mixed[validmask]=(rgb[validmask]*.55+color[validmask]*.45).astype(np.uint8)
            fig,axes=plt.subplots(1,3,figsize=(12,4.6));fig.subplots_adjust(bottom=.18,top=.82,wspace=.04)
            for ax,im,title in zip(axes,[rgb,color,mixed],['Original','Candidate class map','Overlay (ignore = white)']):ax.imshow(im);ax.set_title(title);ax.axis('off')
            fig.suptitle(f"{r['id']} | raw ID {c}: {cfg['classes'][c]} | PENDING CONFIRMATION")
            fig.legend(handles=[Patch(color=np.array(v)/255,label=f'{i}: {cfg["classes"][i]}') for i,v in enumerate(cfg['colors'])],loc='lower center',ncol=4,fontsize=8)
            fig.savefig(overlay/f'class{c}_{rank}_{r["id"]}.png',dpi=180,bbox_inches='tight');plt.close(fig)
    print('审计完成；类别映射待人工核对。运行splits保存固定整图划分。',flush=True)
if __name__=='__main__':main()
