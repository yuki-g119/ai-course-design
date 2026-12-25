"""Plots are generated from saved values only."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torchvision.utils import save_image
from .checks import images,readable_image
def grid(x,path,nrow=10):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);check=images(x)
    save_image((x.detach().cpu()+1)/2,path,nrow=nrow,padding=2);check['saved']=readable_image(path);return check
def losses(history,path):
    fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
    for key in ['d_loss','g_loss']:
        if history and key in history[0]:ax.plot([r['epoch'] for r in history],[r[key] for r in history],label=key)
    ax.set(xlabel='Epoch',ylabel='Mean objective');ax.legend();fig.savefig(path,dpi=200);plt.close(fig)
def style_losses(history,path):
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,keys,title in [(axes[0],['content','style','tv'],'Raw losses'),(axes[1],['weighted_content','weighted_style','weighted_tv'],'Weighted losses')]:
        for key in keys:ax.plot([r['step'] for r in history],[max(r[key],1e-12) for r in history],label=key)
        ax.set(xlabel='Update',ylabel='Loss (log scale)',title=title,yscale='log');ax.legend(fontsize=8)
    fig.savefig(path,dpi=200);plt.close(fig)
