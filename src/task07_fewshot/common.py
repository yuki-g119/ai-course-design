"""公共路径、配置与稳定文件输出。原始数据不写入。"""
import json
import hashlib
from pathlib import Path
import yaml
from functools import lru_cache

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / 'results/task07_fewshot'
CONFIG = ROOT / 'configs/task07_fewshot'

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def write(path, obj, frozen=False):
    path = Path(path)
    content = json.dumps(obj, ensure_ascii=False, indent=2) + '\n'
    path.parent.mkdir(parents=True, exist_ok=True)
    if frozen and path.exists():
        assert path.read_text(encoding='utf-8') == content, f'冻结文件不一致: {path}'
    else:
        path.write_text(content, encoding='utf-8')

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def protocol():
    return yaml.safe_load((CONFIG / 'protocol.yaml').read_text(encoding='utf-8'))

@lru_cache(maxsize=1)
def data_roots():
    cfg = yaml.safe_load((CONFIG.parent / 'paths.local.yaml').read_text(encoding='utf-8'))['task07_fewshot']
    return {k: (ROOT / cfg[k]).resolve() for k in ['background', 'evaluation']}
