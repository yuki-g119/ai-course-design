"""从已保存开发输出重绘，不重新推理；保持road灰色，未覆盖另用洋红。"""
import json
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from .common import read_mask,map_labels
from .dataset import protocol

def main():
    paths,split,records=protocol();out=paths['results_root']/'stage04'
    data=json.loads((out/'development_results.json').read_text(encoding='utf8'))
    frozen=json.loads((paths['results_root']/'audit/classes_frozen.json').read_text(encoding='utf8'));colors=np.array(frozen['colors'],dtype=np.uint8)
    def color(labels):
        rgb=np.full((*labels.shape,3),[255,0,255],dtype=np.uint8);valid=labels!=255;rgb[valid]=colors[labels[valid]];return rgb
    for r in data['results']:
        key=r['id'];assert split['assignments'][key]['split']=='validation'
        record=records[key];folder=out/key
        image=np.asarray(Image.open(paths['dataset_root']/record['image']).convert('RGB'));gt=map_labels(read_mask(paths['dataset_root']/record['mask']))
        fig,axes=plt.subplots(1,5,figsize=(18,4.4));fig.subplots_adjust(left=.01,right=.99,top=.9,bottom=.2,wspace=.04)
        axes[0].imshow(image);axes[0].set_title('Image');axes[1].imshow(color(gt));axes[1].set_title('GT (magenta=ignore)')
        canvas=image.copy();rng=np.random.default_rng(2026)
        with np.load(folder/'automatic_masks.npz') as stored:
            for mask in stored['masks']:canvas[mask]=rng.integers(0,256,3)
        axes[2].imshow(canvas);axes[2].set_title('Automatic: no class labels')
        for ax,mode in zip(axes[3:],['box','point']):
            labels=np.asarray(Image.open(folder/f'{mode}_semantic.png'));ax.imshow(color(labels));ax.set_title(f'GT {mode}: magenta=uncovered')
        for ax in axes:ax.axis('off')
        handles=[Patch(facecolor=c/255,label=n) for c,n in zip(colors,frozen['classes'])]+[Patch(facecolor='magenta',label='GT ignore / prediction uncovered')]
        fig.legend(handles=handles,loc='lower center',ncols=5,frameon=False,fontsize=9)
        fig.savefig(folder/'comparison.png',dpi=160);plt.close(fig)
    print('Redrew six validation comparisons; predictions unchanged')

if __name__=='__main__':main()
