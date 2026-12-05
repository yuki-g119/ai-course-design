"""CPU内存RGB至原尺寸预测的端到端补充；不使用GT作为推理输入。"""
import gc,json,time
import numpy as np
import torch
from PIL import Image
from .dataset import protocol,restore_logits
from .models import build
from .common import save

@torch.inference_mode()
def main():
    torch.set_num_threads(4);paths,_,records=protocol();file=paths['results_root']/'final/benchmark.json';data=json.loads(file.read_text(encoding='utf8'));key=data['sample_id']
    image=Image.open(paths['dataset_root']/records[key]['image']).convert('RGB');rows=[]
    def prepare():
        width,height=512,384;scale=min(width/image.width,height/image.height);w,h=round(image.width*scale),round(image.height*scale);left,top=(width-w)//2,(height-h)//2
        canvas=Image.new('RGB',(width,height),(124,116,104));canvas.paste(image.resize((w,h),Image.Resampling.BILINEAR),(left,top))
        x=torch.from_numpy(np.asarray(canvas).copy()).permute(2,0,1).float()/255
        x=(x-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
        return x,{'input_hw':(height,width),'scaled_hw':(h,w),'offset_xy':(left,top),'original_hw':(image.height,image.width)}
    for name in ['U1','D1','U2','D2']:
        state=torch.load(paths['runs_root']/f'core/{name}/best.pt',map_location='cpu',weights_only=False);model=build(state['config']['experiment']['architecture'],False).cuda().eval();model.load_state_dict(state['model']);del state
        def operation():
            x,meta=prepare();return restore_logits(model(x[None].cuda()),meta).argmax(1).cpu().numpy()
        for _ in range(5):operation()
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();times=[]
        for _ in range(10):
            torch.cuda.synchronize();start=time.perf_counter();operation();torch.cuda.synchronize();times.append((time.perf_counter()-start)*1000)
        rows.append({'model':name,'scope':'CPU RGB in memory -> resize/normalize -> H2D -> FP32 forward -> crop/restore/argmax -> D2H; excludes disk I/O/model loading',
                     'batch':1,'size_wh':[512,384],'precision':'FP32','warmup':5,'repetitions':10,'mean_ms':float(np.mean(times)),
                     'allocated_mib':torch.cuda.max_memory_allocated()/2**20,'reserved_mib':torch.cuda.max_memory_reserved()/2**20})
        del model;gc.collect();torch.cuda.empty_cache()
    data['supervised_end_to_end']=rows;data['backend']={'matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,'cudnn_allow_tf32':torch.backends.cudnn.allow_tf32}
    save(file,data);print('COMPLETE end-to-end benchmark')

if __name__=='__main__':main()
