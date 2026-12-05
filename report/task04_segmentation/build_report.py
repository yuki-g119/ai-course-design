"""从冻结JSON生成报告表格/来源索引和适于A4的图；不运行任何实验。"""
import json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
OUT=ROOT/'results/task04_segmentation';FINAL=OUT/'final';TABLES=HERE/'tables';FIGURES=HERE/'figures'
TABLES.mkdir(exist_ok=True);FIGURES.mkdir(exist_ok=True)
SOURCES={}
def load(path):
    path=Path(path);data=path.read_bytes();SOURCES[str(path.relative_to(ROOT))]=hashlib.sha256(data).hexdigest();return json.loads(data)
def table(name,columns,headers,rows):
    import re
    rows=[[r'\mbox{'+str(cell)+'}' if re.fullmatch(r'\d+\.\d+/\d+\.\d+',str(cell)) else str(cell) for cell in row] for row in rows]
    text='\\begin{tabular}{'+columns+'}\n\\toprule\n'+' & '.join(headers)+r'\\\midrule'+'\n'
    text+='\n'.join(' & '.join(map(str,row))+r'\\' for row in rows)+'\n\\bottomrule\n\\end{tabular}\n'
    (TABLES/f'{name}.tex').write_text(text,encoding='utf8')
def f(x):return f'{x:.4f}' if x is not None else '--'

def main():
    audit=load(OUT/'audit/audit.json');classes=load(OUT/'audit/classes_frozen.json');load(OUT/'splits/split.json');load(OUT/'stage04/sam_rules_frozen.json');load(FINAL/'evaluation_frozen.json')
    summary=load(FINAL/'summary.json');benchmark=load(FINAL/'benchmark.json');load(FINAL/'verification.json');load(FINAL/'tests.json');load(FINAL/'error_cases.json')
    names=['sky','tree','road','grass','water','building','mountain','foreground']
    table('classes','clrrr',['ID','类别','出现图像数','有效像素占比/\\%','连通区域数'],[[r['id'],names[r['id']],r['image_presence'],f"{100*r['valid_pixel_fraction']:.3f}",r['components']] for r in audit['summary']['classes']])
    rows=[]
    for n in ['U1','D1','U2','D2']:
        r=load(OUT/f'stage03/{n}.json');v=r['best_validation'];rows.append([n,r['best_epoch'],f(v['miou']),f(v['pixel_accuracy']),f(v['macro_dice']),f"{r['seconds']:.2f}",f"{r['peak_allocated_mib']:.0f}/{r['peak_reserved_mib']:.0f}"])
    table('validation','lrrrrrr',['组别','最佳轮','mIoU','PA','Dice','墙钟/s','A/R MiB'],rows)
    table('test','llrrrr',['模型','信息条件','mIoU','PA','MPA','Dice'],[[r['model'].replace('_',r'\_'),'GT提示+类别' if r['model'].startswith('SAM') else 'RGB输入',*[f(r[m]) for m in ['miou','pixel_accuracy','mean_pixel_accuracy','macro_dice']]] for r in summary['models']])
    for metric in ['iou','dice']:
        table('class_'+metric,'l'+'r'*8,['模型']+names,[[r['model'].replace('_',r'\_')]+[f(x) for x in r['per_class_'+metric]] for r in summary['models']])
    table('regions','lrrrr',['模式','区域数','区域IoU','区域Dice','未覆盖/\\%'],[[r['model'].replace('_',r'\_'),r['region_count'],f(r['region_macro_iou']),f(r['region_macro_dice']),f"{100*r['valid_gt_uncovered_fraction']:.3f}"] for r in summary['models'] if r['model'].startswith('SAM')])
    table('gpu','lrrrrr',['组别','batch','均值/ms','P95/ms','图/s','A/R MiB'],[[r['model'],r['batch'],f"{r['mean_ms']:.2f}",f"{r['p95_ms']:.2f}",f"{r['images_per_second']:.2f}",f"{r['allocated_mib']:.2f}/{r['reserved_mib']:.2f}"] for r in benchmark['supervised']])
    table('e2e','lrr',['组别','端到端/ms','A/R MiB'],[[r['model'],f"{r['mean_ms']:.2f}",f"{r['allocated_mib']:.2f}/{r['reserved_mib']:.2f}"] for r in benchmark['supervised_end_to_end']])
    table('sam_speed','lrr',['阶段','同步墙钟/ms','A/R MiB'],[[r['stage'].replace('_',r'\_'),f"{r['mean_ms']:.2f}",f"{r['allocated_mib']:.2f}/{r['reserved_mib']:.2f}"] for r in benchmark['sam']])
    colors=np.array(classes['colors'],dtype=np.uint8);records={r['id']:r for r in audit['records']}
    import yaml
    paths=yaml.safe_load((ROOT/'configs/paths.local.yaml').read_text(encoding='utf8'));data_root=ROOT/paths['task04']['dataset_root']
    def color(mask):
        rgb=np.full((*mask.shape,3),[255,0,255],dtype=np.uint8);valid=mask!=255;rgb[valid]=colors[mask[valid]];return rgb
    for key in ['0101434','5000126']:
        image=np.asarray(Image.open(data_root/records[key]['image']).convert('RGB'));gt=np.loadtxt(data_root/records[key]['mask'],dtype=int);gt=np.where(gt==-1,255,gt)
        u=np.asarray(Image.open(FINAL/f'predictions/U2/{key}.png'));d=np.asarray(Image.open(FINAL/f'predictions/D1/{key}.png'))
        box=np.asarray(Image.open(FINAL/f'sam/{key}/box.png'));point=np.asarray(Image.open(FINAL/f'sam/{key}/point.png'))
        error=np.zeros((*gt.shape,3),dtype=np.uint8);error[(gt!=255)&(u==gt)]=[40,150,70];error[(gt!=255)&(u!=gt)]=[220,50,50];error[gt==255]=[255,0,255]
        fig,axes=plt.subplots(2,4,figsize=(12,6.6),layout='constrained')
        for ax,panel,title in zip(axes.flat,[image,color(gt),color(u),color(d),color(box),color(point),error],['Image '+key,'GT','U2: U-Net + CE + Dice','D1: DeepLabv3+ + CE','SAM: GT box + class prior','SAM: GT point + class prior','U2: red=wrong / green=correct']):
            ax.imshow(panel);ax.set_title(title,fontsize=10);ax.axis('off')
        axes.flat[7].axis('off');axes.flat[7].legend(handles=[Patch(facecolor=c/255,label=n) for c,n in zip(colors,classes['classes'])]+[Patch(facecolor='magenta',label='GT ignore / prediction reject')],loc='center',fontsize=9,frameon=False)
        fig.savefig(FIGURES/f'case_{key}.png',dpi=200);plt.close(fig)
    # 报告专用重绘：轴标签分行，图内不重复样本编号；原始17图保持只读。
    fig,ax=plt.subplots(figsize=(12,4.5),layout='constrained');x=np.arange(8);width=.12
    for i,r in enumerate(summary['models']):ax.bar(x+(i-2.5)*width,r['per_class_iou'],width,label=r['model'])
    ax.set_xticks(x,['sky','tree','road','grass','water','building','mountain','foreground\nobject'],rotation=0,fontsize=10)
    ax.set_xlim(-.7,7.7);ax.set_ylim(0,1.16);ax.set_ylabel('Test IoU');ax.legend(ncols=3,fontsize=9,loc='upper left');ax.grid(axis='y',alpha=.2)
    ax.set_title('RGB-only supervised / GT-prompt SAM: different information conditions',fontsize=11)
    fig.savefig(FIGURES/'per_class_iou.png',dpi=220);plt.close(fig)
    key='0000382';image=np.asarray(Image.open(data_root/records[key]['image']).convert('RGB'))
    canvas=image.copy();rng=np.random.default_rng(2026)
    with np.load(FINAL/f'sam/{key}/automatic.npz') as masks:
        for mask in masks['masks']:canvas[mask]=rng.integers(0,256,3)
        count=len(masks['masks'])
    fig,axes=plt.subplots(1,2,figsize=(9,4),layout='constrained')
    axes[0].imshow(image);axes[1].imshow(canvas)
    for ax,title in zip(axes,['Original RGB',f'Class-agnostic SAM: {count} masks']):ax.set_title(title);ax.axis('off')
    fig.savefig(FIGURES/'automatic_0000382.png',dpi=200);plt.close(fig)
    # 已保存PCA图只裁去顶端内嵌标题带，保留原图与投影全部有效绘图区域。
    original=Image.open(FINAL/'figures/encoder_pca_U2.png').convert('RGB')
    # 利用原图的有色像素确定画面上边界，避免任意比例裁切到有效内容。
    pixels=np.asarray(original);colored=(pixels.max(2)-pixels.min(2)>12)&(pixels.min(2)<245)
    # 单独取右侧完整PCA绘图区，原始RGB重新从原图显示，避免左右标题高度不同留下编号。
    right=colored.copy();right[:,:original.width//2]=False
    ys,xs=np.where(right);projection=original.crop((int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)))
    fig,axes=plt.subplots(1,2,figsize=(9,4),layout='constrained')
    axes[0].imshow(image);axes[1].imshow(projection)
    for ax,title in zip(axes,['Original RGB','U2 encoder spatial PCA (descriptive)']):ax.set_title(title,fontsize=11);ax.axis('off')
    fig.savefig(FIGURES/'encoder_pca_U2.png',dpi=200);plt.close(fig)
    load(OUT/'stage03/environment.json');load(OUT/'stage03/speed_probe.json')
    for path in sorted((FINAL/'figures').glob('*.png')):
        SOURCES[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    for path in [HERE/'STAGE03_RESULTS.md',HERE/'STAGE05_RESULTS.md']:
        SOURCES[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    provenance={'sources':SOURCES,'table_generator':'report/task04_segmentation/build_report.py','no_new_experiments':True,'test_rules_changed':False,'figure_only_relayout':True}
    (HERE/'report_provenance.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2),encoding='utf8')
    print('Generated 9 tables, two A4 figure layouts, source hashes')

if __name__=='__main__':main()
