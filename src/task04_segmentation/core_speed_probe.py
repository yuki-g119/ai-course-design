"""正式训练前吞吐/显存探测；只用训练子样本，探测权重不用于训练。"""
import gc,time
import torch
from .common import settings,save
from .dataset import StanfordBackground
from .models import build
from .losses import segmentation_loss

def main():
    torch.set_num_threads(4);torch.manual_seed(2026);_,paths=settings();samples=StanfordBackground('train',size=(512,384),limit=8)
    cache=[samples[i] for i in range(8)];results=[]
    for kind in ['unet','deeplabv3plus']:
        model=build(kind,True).cuda().train()
        for micro in [8,16,32]:
            gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
            optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,fused=True);row={'architecture':kind,'micro_batch':micro,'size_wh':[512,384],'precision':'bf16','loss':'CE+Dice'}
            try:
                x=torch.stack([cache[i%8][0] for i in range(micro)]).cuda();y=torch.stack([cache[i%8][1] for i in range(micro)]).cuda()
                for step in range(4):
                    if step==1:torch.cuda.synchronize();start=time.perf_counter()
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast('cuda',dtype=torch.bfloat16):loss=segmentation_loss(model(x),y,1.)
                    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
                torch.cuda.synchronize();row.update(status='passed',samples_per_second=3*micro/(time.perf_counter()-start),allocated_mib=torch.cuda.max_memory_allocated()/2**20,reserved_mib=torch.cuda.max_memory_reserved()/2**20)
            except torch.cuda.OutOfMemoryError:row['status']='oom'
            finally:
                optimizer.zero_grad(set_to_none=True);del optimizer
                if 'x' in locals():del x
                if 'y' in locals():del y
                if 'loss' in locals():del loss
                gc.collect();torch.cuda.empty_cache()
            results.append(row);save(paths['results_root']/'stage03/speed_probe.json',results);print(row,flush=True)
        del model;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':main()
