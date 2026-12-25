"""Shared paths, deterministic seeds, provenance and checkpoint helpers."""
import hashlib,json,random,time
from pathlib import Path
import numpy as np
import torch,yaml

ROOT=Path(__file__).resolve().parents[2]
def config(name):return yaml.safe_load((ROOT/'configs/task05_generation'/name).read_text(encoding='utf8'))
def paths():return yaml.safe_load((ROOT/'configs/paths.local.yaml').read_text(encoding='utf8'))['task05']
def save_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf8')
def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def seed_all(seed=2026):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False
def device():return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
def reset_memory():
    if torch.cuda.is_available():torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
def memory():
    return {'allocated_mib':torch.cuda.max_memory_allocated()/2**20,'reserved_mib':torch.cuda.max_memory_reserved()/2**20} if torch.cuda.is_available() else {'allocated_mib':0.,'reserved_mib':0.}
def atomic_checkpoint(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');torch.save(value,temp);temp.replace(path)
def rng_state():return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
def restore_rng(state):
    random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch'])
    if state['cuda']:torch.cuda.set_rng_state_all(state['cuda'])
