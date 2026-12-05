"""固定开发图性能基准：监督CUDA事件纯前向；SAM同步墙钟阶段计时。"""
import gc,json,time
import numpy as np
import torch
from PIL import Image
from segment_anything import SamPredictor
from .common import save
from .dataset import protocol,StanfordBackground
from .models import build
from .sam_infer import load_sam,component_prompts,decode_components,generate_automatic
from .common import read_mask,map_labels

@torch.inference_mode()
def main():
    torch.set_num_threads(4);paths,split,records=protocol();out=paths['results_root']/'final'
    rows=[];dataset=StanfordBackground('validation',(512,384),'letterbox',limit=1);x,_,_,key=dataset[0]
    for name in ['U1','D1','U2','D2']:
        state=torch.load(paths['runs_root']/f'core/{name}/best.pt',map_location='cpu',weights_only=False)
        model=build(state['config']['experiment']['architecture'],False).cuda().eval();model.load_state_dict(state['model']);del state
        for batch in [1,8]:
            sample=x[None].repeat(batch,1,1,1).cuda()
            for _ in range(10):model(sample)
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();durations=[]
            for _ in range(30):
                a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
                a.record();prediction=model(sample);b.record();b.synchronize();durations.append(a.elapsed_time(b));del prediction
            rows.append({'model':name,'scope':'GPU forward only; device-resident input; no preprocessing/H2D/restore/D2H','precision':'FP32','size_wh':[512,384],'batch':batch,
                         'warmup':10,'repetitions':30,'mean_ms':float(np.mean(durations)),'median_ms':float(np.median(durations)),
                         'p95_ms':float(np.percentile(durations,95)),'images_per_second':batch*1000/float(np.mean(durations)),
                         'allocated_mib':torch.cuda.max_memory_allocated()/2**20,'reserved_mib':torch.cuda.max_memory_reserved()/2**20})
            del sample;torch.cuda.empty_cache()
        del model;gc.collect();torch.cuda.empty_cache()
    frozen=json.loads((paths['results_root']/'stage04/sam_rules_frozen.json').read_text(encoding='utf8'));rules=frozen['rules']
    image=np.asarray(Image.open(paths['dataset_root']/records[key]['image']).convert('RGB'));gt=map_labels(read_mask(paths['dataset_root']/records[key]['mask']))
    model=load_sam(paths['sam_checkpoint']);predictor=SamPredictor(model);prompts=component_prompts(gt);sam=[]
    for stage in ['encoding','box_decode','point_decode','automatic']:
        def operation():
            if stage=='encoding':predictor.set_image(image)
            elif stage=='automatic':generate_automatic(model,image,rules['automatic'])
            else:decode_components(predictor,prompts,stage.split('_')[0],rules['prompt_batch'])
        if stage!='automatic':predictor.set_image(image)
        for _ in range(2):operation()
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();times=[]
        for _ in range(5):
            torch.cuda.synchronize();start=time.perf_counter();operation();torch.cuda.synchronize();times.append((time.perf_counter()-start)*1000)
        sam.append({'stage':stage,'scope':'synchronized wall time; includes Python/transforms/device transfer/CPU mask output where applicable; not pure GPU',
                    'precision':'FP32','image_hw':list(image.shape[:2]),'encoder_long_side':1024,'prompt_components':len(prompts),'prompt_batch':8,
                    'warmup':2,'repetitions':5,'mean_ms':float(np.mean(times)),'median_ms':float(np.median(times)),
                    'allocated_mib':torch.cuda.max_memory_allocated()/2**20,'reserved_mib':torch.cuda.max_memory_reserved()/2**20})
    save(out/'benchmark.json',{'hardware':torch.cuda.get_device_name(0),'torch':torch.__version__,'cuda':torch.version.cuda,'sample_role':'validation','sample_id':key,
                              'supervised':rows,'sam':sam,'note':'SAM encoding reused for box/point; GT component construction/fusion and disk I/O excluded; automatic includes encoding/grid decoding/filter/NMS/CPU output'})
    print('COMPLETE benchmark',flush=True)

if __name__=='__main__':main()
