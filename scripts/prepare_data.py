"""下载公开课程数据，保留原压缩包，并记录来源与校验值。"""
from pathlib import Path
import concurrent.futures, urllib.request, zipfile, tarfile, hashlib, json, time
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / '数据'
SOURCES = {
 'SST-2.zip': 'https://dl.fbaipublicfiles.com/glue/data/SST-2.zip',
 'aclImdb_v1.tar.gz': 'https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz',
 'african-wildlife.zip': 'https://github.com/ultralytics/assets/releases/download/v0.0.0/african-wildlife.zip',
 'iccv09Data.tar.gz': 'https://dags.stanford.edu/data/iccv09Data.tar.gz',
 'images_background.zip': 'https://raw.githubusercontent.com/brendenlake/omniglot/master/python/images_background.zip',
 'images_evaluation.zip': 'https://raw.githubusercontent.com/brendenlake/omniglot/master/python/images_evaluation.zip',
}
def prepare(item):
 name, url = item
 archive = DATA / 'downloads' / name
 result = {'name': name, 'url': url}
 try:
  if not archive.exists():
   for attempt in range(3):
    try:
     req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
     with urllib.request.urlopen(req, timeout=60) as response, open(str(archive)+'.part','wb') as out:
      while True:
       block=response.read(1024*1024)
       if not block: break
       out.write(block)
     Path(str(archive)+'.part').replace(archive)
     break
    except Exception:
     if attempt == 2: raise
     time.sleep(2)
  target=DATA/'public'/name.replace('.tar.gz','').replace('.zip','')
  target.mkdir(parents=True,exist_ok=True)
  # 解压前验证路径，禁止归档成员写出目标目录。
  def check(name):
   (target/name).resolve().relative_to(target.resolve())
  if zipfile.is_zipfile(archive):
   with zipfile.ZipFile(archive) as z:
    if z.testzip(): raise ValueError('ZIP integrity failure')
    for member in z.namelist(): check(member)
    z.extractall(target)
  else:
   with tarfile.open(archive) as t:
    for m in t.getmembers():
     check(m.name)
     if m.issym() or m.islnk(): raise ValueError('Unexpected archive link')
    t.extractall(target)
  result.update(status='ready',bytes=archive.stat().st_size,sha256=hashlib.file_digest(open(archive,'rb'),'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(archive.read_bytes()).hexdigest(),path=str(target),files=sum(p.is_file() for p in target.rglob('*')))
 except Exception as e: result.update(status='error',error=str(e))
 print(json.dumps(result,ensure_ascii=False),flush=True)
 return result
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
  results=list(pool.map(prepare,SOURCES.items()))
 (DATA/'download_manifest.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
