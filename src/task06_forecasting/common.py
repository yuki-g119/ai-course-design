"""Shared paths and serialization; no training or side effects on import."""
import hashlib,json
from pathlib import Path
import yaml
ROOT=Path(__file__).resolve().parents[2]
RESULTS=ROOT/'results/task06_forecasting'
def save(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def paths():return yaml.safe_load((ROOT/'configs/paths.local.yaml').read_text(encoding='utf8'))['task06']
def config(name):return yaml.safe_load((ROOT/f'configs/task06_forecasting/{name}.yaml').read_text(encoding='utf8'))
