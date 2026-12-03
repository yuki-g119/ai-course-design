"""从实际预测生成消融效应和薄弱类别对照，不进行模型选择。"""
import json,csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from .train import ROOT,save

def main():
    result=ROOT/'results/task01_classification'; metrics=result/'metrics'
    rows=json.loads((metrics/'comparison.json').read_text())
    byid={r['experiment']:r for r in rows}
    keys=['resnet_basic','resnet_aug_only','resnet_weight_only','resnet_improved']
    f00,f10,f01,f11=[byid[k]['test_macro_f1'] for k in keys]
    save(metrics/'ablation_effects.json',{'metric':'test_macro_f1','augmentation_main_effect':((f10-f00)+(f11-f01))/2,'weighting_main_effect':((f01-f00)+(f11-f10))/2,'interaction':f11-f10-f01+f00,'interpretation':'single-seed descriptive effects, not statistical significance'})
    classes=[3,6,11]; fig,ax=plt.subplots(figsize=(12,5)); x=np.arange(3); width=.11; records=[]
    for i,r in enumerate(rows):
        name=r['experiment']; detail=json.loads((metrics/f'{name}_classification.json').read_text())
        recall=[detail[str(c)]['recall'] for c in classes]
        ax.bar(x+(i-(len(rows)-1)/2)*width,recall,width,label=name)
        for c in range(14): records.append({'experiment':name,'class':c,**detail[str(c)]})
    ax.set(xticks=x,xticklabels=['Class 3','Class 6','Class 11'],ylabel='Test recall',ylim=(0,1.04))
    fig.legend(loc='lower center',ncol=3,fontsize=8); fig.tight_layout(rect=(0,.18,1,1)); fig.savefig(result/'figures/weak_classes.png',dpi=200); plt.close(fig)
    with (metrics/'per_class_comparison.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=records[0].keys()); w.writeheader(); w.writerows(records)

if __name__=='__main__': main()
