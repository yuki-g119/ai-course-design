"""Stage 1: read-only local resource inventory; no downloads or training."""
import gzip,hashlib,json,os,re,struct,time
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image
import yaml

ROOT=Path(__file__).resolve().parents[2]
def file_hash(path,kind='sha256'):
    h=hashlib.new(kind)
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')
def image_info(path):
    info={'path':str(path),'bytes':path.stat().st_size}
    try:
        with Image.open(path) as im:
            im.load();info.update(width=im.width,height=im.height,mode=im.mode,bands=list(im.getbands()),format=im.format,
                                  rgb_convertible=True,sha256=file_hash(path),readable=True)
    except Exception as exc:info.update(readable=False,error=str(exc))
    return info
def main():
    config_path=ROOT/'configs/paths.local.yaml';cfg=yaml.safe_load(config_path.read_text(encoding='utf8'));home=Path.home()
    requested=[ROOT,Path(cfg['legacy_mnist_root']),Path(cfg['legacy_parts_root']).parent,Path('D:/'),Path('F:/AI_Cache'),Path('F:/BaiduNetdiskDownload')]
    for user in Path('C:/Users').iterdir():
        if user.is_dir():requested.extend(user/name for name in ['data','datasets','.cache/torch','.torch','Pictures','Downloads'])
    scan_roots=[];missing=[];root_errors=[]
    for p in requested:
        try:
            if not p.exists():missing.append(str(p));continue
        except OSError as exc:root_errors.append(str(exc));continue
        p=p.resolve()
        if any(p==old or old in p.parents for old in scan_roots):continue
        scan_roots=[old for old in scan_roots if p not in old.parents];scan_roots.append(p)
    excluded_names={'.git','__pycache__','node_modules','site-packages','venv','.venv','task06_env','$RECYCLE.BIN','System Volume Information',
                    'Program Files','Program Files (x86)','Cyberpunk 2077','FlashCenter','2023sw'}
    mnist_dirs=set();vgg=[];style=[];errors=list(root_errors);scanned=0;excluded=[]
    pattern=re.compile(r'style|starry|kandinsky|munch|picasso|monet|mosaic|van.?gogh|风格|油画|梵高',re.I)
    image_ext={'.png','.jpg','.jpeg','.bmp','.webp','.tif','.tiff'}
    for base in scan_roots:
        print('SCAN',str(base),flush=True)
        for directory,dirs,files in os.walk(base,onerror=lambda e:errors.append(str(e))):
            for name in list(dirs):
                if name in excluded_names:excluded.append(str(Path(directory)/name));dirs.remove(name)
            for name in files:
                scanned+=1;p=Path(directory)/name
                if 'train-images-idx3-ubyte' in name or 't10k-images-idx3-ubyte' in name:mnist_dirs.add(p.parent)
                if 'vgg19' in name.lower() and p.suffix.lower() in {'.pth','.pt','.safetensors'}:vgg.append(p)
                if p.suffix.lower() in image_ext and pattern.search(str(p)):style.append(p)
    import torchvision,torch
    from torchvision.datasets import MNIST
    from torchvision.models import VGG19_Weights
    expected={name:md5 for name,md5 in MNIST.resources}
    mnist=[]
    for directory in sorted(mnist_dirs):
        entry={'raw_directory':str(directory),'files':[],'complete':False}
        arrays={}
        for stem,magic in [('train-images-idx3-ubyte',2051),('train-labels-idx1-ubyte',2049),('t10k-images-idx3-ubyte',2051),('t10k-labels-idx1-ubyte',2049)]:
            path=directory/stem
            if not path.exists():path=directory/(stem+'.gz')
            if not path.exists():entry['files'].append({'name':stem,'status':'MISSING'});continue
            try:
                raw=gzip.open(path,'rb').read() if path.suffix=='.gz' else path.read_bytes()
                actual_magic,n=struct.unpack('>II',raw[:8]);assert actual_magic==magic
                if magic==2051:
                    h,w=struct.unpack('>II',raw[8:16]);assert (h,w)==(28,28) and len(raw)==16+n*h*w
                    array=np.frombuffer(raw[16:],np.uint8).reshape(n,h,w)
                else:
                    assert len(raw)==8+n;array=np.frombuffer(raw[8:],np.uint8);assert set(np.unique(array))==set(range(10))
                arrays[stem]=array
                record={'path':str(path),'samples':n,'shape':list(array.shape),'sha256':file_hash(path),'payload_sha256':hashlib.sha256(raw).hexdigest(),'status':'valid_idx'}
                if magic==2049:record['class_counts']=np.bincount(array,minlength=10).tolist()
                compressed=directory/(stem+'.gz')
                if compressed.exists():
                    compressed_payload=gzip.open(compressed,'rb').read()
                    record.update(gzip_md5=file_hash(compressed,'md5'),official_gzip_md5=expected[stem+'.gz'],gzip_md5_matches=file_hash(compressed,'md5')==expected[stem+'.gz'],
                                  compressed_payload_matches_selected=hashlib.sha256(compressed_payload).hexdigest()==hashlib.sha256(raw).hexdigest())
                    if not record['compressed_payload_matches_selected']:raise ValueError('Compressed/uncompressed payload mismatch')
                entry['files'].append(record)
            except Exception as exc:entry['files'].append({'path':str(path),'status':'invalid','error':str(exc)})
        if len(arrays)==4:
            assert len(arrays['train-images-idx3-ubyte'])==len(arrays['train-labels-idx1-ubyte'])==60000
            assert len(arrays['t10k-images-idx3-ubyte'])==len(arrays['t10k-labels-idx1-ubyte'])==10000
            entry['idx_structure_complete']=True
            entry['is_digit_mnist']='fashionmnist' not in str(directory).lower() and all(f.get('gzip_md5_matches') is not False for f in entry['files'])
            entry['complete']=entry['is_digit_mnist'] and all(f.get('status')=='valid_idx' for f in entry['files'])
            if not entry['is_digit_mnist']:entry['exclusion_reason']='Not official digit MNIST; FashionMNIST/other IDX datasets must not be reused as digits'
            entry['torchvision_root']=str(directory.parent.parent if directory.parent.name=='MNIST' else directory.parent)
        mnist.append(entry)
    datasets={'task01_parts':Path(cfg['legacy_parts_root']),
              'task03_animals':ROOT/cfg['task03']['dataset_root'],
              'task04_backgrounds':ROOT/cfg['task04']['dataset_root']}
    inventories={}
    for name,path in datasets.items():
        files=sorted(p for p in path.rglob('*') if p.is_file() and p.suffix.lower() in image_ext) if path.exists() else []
        print('IMAGES',name,len(files),flush=True)
        records=[image_info(p) for p in files];valid=[r for r in records if r.get('readable')]
        inventories[name]={'root':str(path),'count':len(records),'readable':len(valid),'modes':dict(Counter(r['mode'] for r in valid)),
                           'dimensions':dict(Counter(f"{r['width']}x{r['height']}" for r in valid)),'images':records,
                           'source_license':'course/local assets; provenance and redistribution permission not independently established'}
    style_records=[image_info(p) for p in sorted(set(style))]
    weight_records=[]
    for path in vgg:
        r={'path':str(path),'bytes':path.stat().st_size,'sha256':file_hash(path)}
        try:
            try:state=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
            except RuntimeError:state=torch.load(path,map_location='cpu',weights_only=True)
            r.update(loadable=True,key_count=len(state),first_conv_shape=list(state['features.0.weight'].shape))
        except Exception as exc:r.update(loadable=False,error=str(exc))
        weight_records.append(r)
    complete=[r for r in mnist if r['complete']]
    preferred=next((r for r in complete if str(Path(cfg['legacy_mnist_root'])) in r['raw_directory']),complete[0] if complete else None)
    content={}
    for name,inv in inventories.items():
        candidates=[r for r in inv['images'] if r.get('readable') and min(r['width'],r['height'])>=256]
        content[name]=max(candidates,key=lambda r:r['width']*r['height'])['path'] if candidates else 'MISSING'
    valid_styles=[r for r in style_records if r.get('readable') and min(r['width'],r['height'])>=256]
    valid_weights=[r for r in weight_records if r.get('loadable')]
    result={'scope':'local resources only, no downloads/training','scan_roots':list(map(str,scan_roots)),'nonexistent_roots':missing,
            'excluded_directories':excluded,'scan_errors':errors,'scanned_file_count':scanned,'mnist':mnist,
            'image_datasets':inventories,'style_candidates':style_records,'vgg19_weights':weight_records,
            'vgg19_expected_url':VGG19_Weights.IMAGENET1K_V1.url,'environment':{'torch':torch.__version__,'torchvision':torchvision.__version__},
            'content_candidates':content,'style_selection_status':'candidates require manual visual/provenance review' if valid_styles else 'MISSING',
            'missing_items':(['MNIST'] if not preferred else [])+(['VGG19 pretrained weights'] if not valid_weights else [])+(['verified style images'] if not valid_styles else []),
            'protocol_proposal':{'seed':2026,'mnist_training_source':'official train only','classifier_internal_split':'stratified 90/10, actual split deferred to stage 2','mnist_test':'classifier final evaluation only; excluded from GAN training','gan_normalization':[-1,1],'style_long_edge_candidate':384,'formal_training_not_started':True}}
    out=ROOT/'results/task05_generation/audit';write(out/'resource_audit.json',result)
    cfg['task05']={'mnist_root':preferred['torchvision_root'] if preferred else 'MISSING','vgg19_checkpoint':valid_weights[0]['path'] if valid_weights else 'MISSING',
                  'content_images':content,'style_images':[r['path'] for r in valid_styles[:10]] if valid_styles else 'MISSING',
                  'style_assets_root':'MISSING','weights_root':'weights/task05','runs_root':'runs/task05','results_root':'results/task05_generation'}
    config_path.write_text(yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False),encoding='utf8')
    summary=['# Task 5 stage 1 resource audit','',f'Scanned files: {scanned}. Scan errors: {len(errors)}.',
             f'Complete MNIST copies: {len(complete)}.',f'Chosen MNIST root: {cfg["task05"]["mnist_root"]}.',
             f'Loadable VGG19 checkpoints: {len(valid_weights)}.',f'Name-matched style candidates: {len(style_records)}; readable >=256px: {len(valid_styles)}.',
             '','## Course image inventories']
    for name,r in inventories.items():summary.append(f'- {name}: {r["count"]} files, {r["readable"]} readable; modes {r["modes"]}.')
    summary+=['','## Missing items',*['- '+s for s in result['missing_items']],'',
              'No downloads performed. MNIST can be downloaded with torchvision.datasets.MNIST(root=<configured destination>, download=True).',
              'Style candidates are name matches, not verified artistic-style selections. Content candidates are largest readable images >=256px, not final experimental pairs.',
              'MNIST is verified by IDX magic, exact payload size, sample/label ranges and gzip official MD5 where available. SHA-256 is recorded for each selected file.',
              'Search excludes software/system/virtual-environment directories listed in resource_audit.json; absence claims apply to the recorded scope only.',
              'Output directories in config are intended output locations; MISSING marks unavailable input resources. Stage 2 requires confirmation.']
    (out/'README.md').write_text('\n'.join(summary)+'\n',encoding='utf8')
    print(json.dumps({'mnist_copies':len(complete),'mnist_root':cfg['task05']['mnist_root'],'image_counts':{k:r['count'] for k,r in inventories.items()},'style_candidates':len(valid_styles),'weights':len(valid_weights),'missing':result['missing_items']},ensure_ascii=True),flush=True)
if __name__=='__main__':main()
