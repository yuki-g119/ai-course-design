"""Inspect actual distributions and constructor signatures, never inferred APIs."""
import inspect,platform,sys,importlib,importlib.metadata as metadata
import torch
from .common import RESULTS,save
CLASSES=['LSTM','NBEATS','NHITS','DLinear','Autoformer','Informer','TimesNet']
def main():
    out={'python':sys.version,'executable':sys.executable,'platform':platform.platform(),
         'torch':torch.__version__,'torch_file':torch.__file__,'cuda_runtime':torch.version.cuda,
         'cuda_available':torch.cuda.is_available(),'packages':{},'models':{},
         'name_mapping':{'NEATS':'NBEATS candidate; not a separate NEATS implementation','NHiTS':'NHITS','Dlinear':'DLinear','AutoFormer':'Autoformer','TimeNet':'TimesNet candidate; not synonymous without confirmation'}}
    if torch.cuda.is_available():out['gpu']={'name':torch.cuda.get_device_name(0),'total_memory_mib':torch.cuda.get_device_properties(0).total_memory/2**20}
    for name in ['torch','numpy','pandas','scikit-learn','optuna','neuralforecast','pytorch-lightning','statsmodels','u8darts']:
        try:out['packages'][name]=metadata.version(name)
        except metadata.PackageNotFoundError:out['packages'][name]=None
    out['package_locations']={name:str(metadata.distribution(name).locate_file('')) for name,v in out['packages'].items() if v is not None}
    out['optional_import_checks']={}
    for name in ['optuna','statsmodels']:
        try:out['optional_import_checks'][name]={'status':'passed','file':importlib.import_module(name).__file__}
        except Exception as exc:out['optional_import_checks'][name]={'status':'failed','error':repr(exc)}
    try:
        module=importlib.import_module('neuralforecast.models')
        for name in CLASSES:
            cls=getattr(module,name);out['models'][name]={'module':cls.__module__,'signature':str(inspect.signature(cls)),
                'source_file':inspect.getsourcefile(cls)}
    except Exception as exc:out['model_import_error']=repr(exc)
    save(RESULTS/'audit/environment.json',out);print(out['packages']);print(out.get('model_import_error','All seven class signatures inspected'))
if __name__=='__main__':main()
