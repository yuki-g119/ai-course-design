"""从官方地址准备阶段二权重；原子保存、记录本地哈希，不伪称有官方完整哈希。"""
import hashlib,time
from pathlib import Path
import requests,torch
from .common import settings,save

def download(url,target,prefix=None):
    target=Path(target);target.parent.mkdir(parents=True,exist_ok=True);started=time.perf_counter()
    if not target.exists():
        temp=target.with_suffix(target.suffix+'.part');response=requests.get(url,stream=True,timeout=(20,60));response.raise_for_status()
        expected=int(response.headers.get('Content-Length',0));count=0
        with temp.open('wb') as stream:
            for block in response.iter_content(4*1024*1024):
                stream.write(block);count+=len(block)
                if count%(64*1024*1024)==0:print(target.name,count,flush=True)
        if expected and count!=expected:raise ValueError('权重下载长度不完整')
        temp.replace(target)
    digest=hashlib.sha256(target.read_bytes()).hexdigest()
    if prefix and not digest.startswith(prefix):raise ValueError('官方文件名哈希前缀不匹配')
    return {'path':str(target),'url':url,'bytes':target.stat().st_size,'sha256':digest,
            'official_hash_prefix_checked':prefix,'seconds':time.perf_counter()-started}

def main():
    cfg,paths=settings();out=paths['results_root']/'stage02';results={}
    requests_to_make=[('resnet34','https://download.pytorch.org/models/resnet34-b627a593.pth',Path(torch.hub.get_dir())/'checkpoints/resnet34-b627a593.pth','b627a593'),
                      ('sam_vit_b','https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth',paths['sam_checkpoint'],None)]
    for name,url,path,prefix in requests_to_make:
        try:results[name]={'status':'ready',**download(url,path,prefix)}
        except Exception as exc:results[name]={'status':'failed','error':repr(exc),'url':url}
        save(out/'weights.json',results);print(name,results[name],flush=True)
if __name__=='__main__':main()
