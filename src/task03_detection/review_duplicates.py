"""只读重复图复核：同类别Hungarian匹配，所有副本两两比较并叠图。

阈值仅用于分流人工复核，不是标注正确性的真值；不生成训练划分。
"""
import argparse,hashlib,itertools,json,csv
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from PIL import Image,ImageDraw
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parents[2]

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def xyxy(box):
    x,y,w,h=box
    return np.array([x-w/2,y-h/2,x+w/2,y+h/2])

def iou(a,b):
    a,b=xyxy(a),xyxy(b);intersection=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
    union=np.maximum(a[2:]-a[:2],0).prod()+np.maximum(b[2:]-b[:2],0).prod()-intersection
    return float(intersection/union) if union>0 else 0.

def match_boxes(a,b):
    """返回同类一对一最大总IoU匹配，不依赖标签行顺序。"""
    if Counter(c for c,_ in a)!=Counter(c for c,_ in b):raise ValueError('实例数/类别不一致，禁止强行匹配')
    matches=[]
    for c in sorted({c for c,_ in a}):
        ia=[i for i,(cls,_) in enumerate(a) if cls==c];ib=[i for i,(cls,_) in enumerate(b) if cls==c]
        matrix=np.array([[iou(a[i][1],b[j][1]) for j in ib] for i in ia])
        rr,cc=linear_sum_assignment(-matrix)
        for r,s in zip(rr,cc):
            x,y=ia[r],ib[s];delta=np.abs(a[x][1]-b[y][1]);alternative=np.delete(matrix[r],s)
            matches.append({'class':c,'row_a':x+1,'row_b':y+1,'iou':float(matrix[r,s]),
                            'absolute_delta_xywh':delta.tolist(),'max_abs_delta':float(delta.max()),
                            'rmse_xywh':float(np.sqrt(np.mean(delta**2))),
                            'ambiguous_row_alternative':bool(len(alternative) and matrix[r,s]-alternative.max()<.05)})
    return matches

def severity(max_delta,min_iou):
    if max_delta<=1e-5 and min_iou>=.999:return 'rounding_like'
    if max_delta<=.01 and min_iou>=.90:return 'minor_adjustment'
    if max_delta<=.03 and min_iou>=.75:return 'moderate_difference'
    return 'review_required'

def statistics(values):
    if not values:return {'n':0}
    x=np.asarray(values);return {'n':len(x),'min':float(x.min()),'mean':float(x.mean()),
        'p50_p90_p95':np.percentile(x,[50,90,95]).tolist(),'max':float(x.max())}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',default='configs/task03_detection/audit.yaml');args=ap.parse_args()
    cfg=yaml.safe_load((ROOT/args.config).read_text(encoding='utf8'));root=ROOT/cfg['dataset_root'];audit=ROOT/cfg['output_root']
    groups=json.loads((audit/'duplicates.json').read_text(encoding='utf8'));names=yaml.safe_load((root/'african-wildlife.yaml').read_text(encoding='utf8'))['names']
    out=audit/'duplicate_coordinate_review';out.mkdir(exist_ok=True);(out/'overlays').mkdir(exist_ok=True)
    original_hashes={};results=[]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11})
    for index,g in enumerate(groups,1):
        paths=sorted(g['images']);labels=[]
        for rel in paths:
            image=root/rel;label=(root/'labels'/Path(rel).relative_to('images')).with_suffix('.txt')
            original_hashes[image.relative_to(ROOT).as_posix()]=digest(image)
            original_hashes[label.relative_to(ROOT).as_posix()]=digest(label)
            assert digest(image)==g['sha256'],'重复清单对应图像已变化'
            parsed=[]
            for line in label.read_text(encoding='utf-8-sig').splitlines():
                if not line.strip():continue
                items=line.split();assert len(items)==5
                c=float(items[0]);coords=np.array(list(map(float,items[1:])))
                assert c.is_integer() and int(c) in names and np.isfinite(coords).all()
                parsed.append((int(c),coords))
            labels.append(parsed)
        pairs=[]
        with Image.open(root/paths[0]) as im:im=im.convert('RGB');width,height=im.size
        for a,b in itertools.combinations(range(len(paths)),2):
            matched=match_boxes(labels[a],labels[b])
            for m in matched:m['max_abs_delta_pixels_xywh']=float(np.max(np.array(m['absolute_delta_xywh'])*[width,height,width,height]))
            pairs.append({'a':paths[a],'b':paths[b],'matches':matched})
        matches=[m for p in pairs for m in p['matches']]
        maxd=max(m['max_abs_delta'] for m in matches);miniou=min(m['iou'] for m in matches)
        record={'group':index,'sha256':g['sha256'],'images':paths,'splits':g['splits'],'cross_split':len(g['splits'])>1,
                'pairs':pairs,'max_abs_delta':maxd,'min_iou':miniou,
                'pooled_rmse':float(np.sqrt(np.mean([v*v for m in matches for v in m['absolute_delta_xywh']]))),
                'severity':severity(maxd,miniou),'width':width,'height':height,
                'max_pixel_delta':max(m['max_abs_delta_pixels_xywh'] for m in matches)}
        fig,ax=plt.subplots(figsize=(10,8));fig.subplots_adjust(top=.86,bottom=.19,left=.04,right=.98)
        ax.imshow(im);colors=['#FF4B4B','#00BFFF','#FFE066'];styles=['-','--',':']
        for k,boxes in enumerate(labels):
            for j,(c,box) in enumerate(boxes):
                x1,y1,x2,y2=xyxy(box)*[width,height,width,height]
                ax.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,color=colors[k%3],linestyle=styles[k%3],linewidth=2))
                # Stagger labels vertically for copies to avoid overprinted text.
                ax.text(x1,max(0,y1)+(k+1)*height*.032,f'{chr(65+k)}:{names[c]}#{j+1}',color='white',fontsize=9,
                        bbox={'facecolor':colors[k%3],'alpha':.8,'pad':1,'edgecolor':'none'},clip_on=True)
        ax.set_axis_off();fig.suptitle(f"G{index:02d} | {'+'.join(g['splits'])} | {record['severity']}\nmin IoU={miniou:.5f} | max |delta xywh|={maxd:.6f} | max pixel delta={record['max_pixel_delta']:.2f}",fontsize=12)
        handles=[Line2D([0],[0],color=colors[k%3],linestyle=styles[k%3],lw=2,label=f'{chr(65+k)}: {rel}') for k,rel in enumerate(paths)]
        fig.legend(handles=handles,loc='lower left',bbox_to_anchor=(.04,.025),fontsize=10,frameon=False)
        target=out/'overlays'/f'group_{index:02d}.png';fig.savefig(target,dpi=150,facecolor='white');plt.close(fig)
        record['overlay']=target.relative_to(ROOT).as_posix();results.append(record)
    summary={}
    for scope,rs in [('all',results),('cross_split',[r for r in results if r['cross_split']]),('within_split',[r for r in results if not r['cross_split']])]:
        ms=[m for r in rs for p in r['pairs'] for m in p['matches']]
        summary[scope]={'groups':len(rs),'pair_comparisons':sum(len(r['pairs']) for r in rs),
            'severity_groups':dict(Counter(r['severity'] for r in rs)),
            'max_abs_delta_per_instance':statistics([m['max_abs_delta'] for m in ms]),
            'rmse_per_instance':statistics([m['rmse_xywh'] for m in ms]),'iou':statistics([m['iou'] for m in ms]),
            'coordinate_absolute_delta':{axis:statistics([m['absolute_delta_xywh'][j] for m in ms]) for j,axis in enumerate(['x_center','y_center','width','height'])},
            'pooled_rmse':float(np.sqrt(np.mean([v*v for m in ms for v in m['absolute_delta_xywh']]))),
            'ambiguous_instance_matches':sum(m['ambiguous_row_alternative'] for m in ms)}
    # Recompute policy COUNTS only. No per-image final split manifest is emitted.
    removed=Counter()
    for g in groups:
        paths=sorted(g['images']);test=[p for p in paths if p.split('/')[1]=='test'];val=[p for p in paths if p.split('/')[1]=='val'];train=[p for p in paths if p.split('/')[1]=='train']
        drop=val+train if test else val[1:]+train if val else train[1:]
        removed.update(p.split('/')[1] for p in drop)
    audited=json.loads((audit/'summary.json').read_text(encoding='utf8'))['splits']
    summary['policy_count_check']={'candidate_removed':dict(removed),
        'candidate_counts':{split:audited[split]['images']-removed[split] for split in ['train','val','test']},'applied':False}
    summary['thresholds']={'rounding_like':'max delta <=1e-5 AND min IoU >=.999','minor_adjustment':'max delta <=.01 AND min IoU >=.90','moderate_difference':'max delta <=.03 AND min IoU >=.75','review_required':'otherwise; operational triage, not ground truth'}
    assert all(digest(ROOT/p)==v for p,v in original_hashes.items()),'原始文件被改变'
    summary['original_files_verified_unchanged']=len(original_hashes)
    summary['priority_review_groups']=[r['group'] for r in results if r['max_abs_delta']>.03 or r['min_iou']<.9]
    for filename,data in [('groups.json',results),('summary.json',summary),('source_hashes.json',original_hashes)]:
        (out/filename).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
    with (out/'matched_instances.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f);writer.writerow(['group','cross_split','copy_a','copy_b','class','row_a','row_b','delta_x','delta_y','delta_w','delta_h','max_abs_delta','rmse_xywh','iou','ambiguous'])
        for r in results:
            for pair in r['pairs']:
                for m in pair['matches']:writer.writerow([r['group'],r['cross_split'],pair['a'],pair['b'],m['class'],m['row_a'],m['row_b'],*m['absolute_delta_xywh'],m['max_abs_delta'],m['rmse_xywh'],m['iou'],m['ambiguous_row_alternative']])
    for scope,subset in [('cross',[r for r in results if r['cross_split']]),('within',[r for r in results if not r['cross_split']])]:
        sheet=Image.new('RGB',(1600,350*((len(subset)+3)//4)),'#dddddd')
        for i,r in enumerate(subset):
            with Image.open(ROOT/r['overlay']) as source:thumbnail=source.copy()
            thumbnail.thumbnail((400,320));sheet.paste(thumbnail,((i%4)*400,(i//4)*350))
            ImageDraw.Draw(sheet).text(((i%4)*400+5,(i//4)*350+324),f"G{r['group']:02d} IoU={r['min_iou']:.3f} d={r['max_abs_delta']:.4f}",fill='black')
        sheet.save(out/f'contact_{scope}.png')
    print(json.dumps(summary,ensure_ascii=True,indent=2))
if __name__=='__main__':main()
