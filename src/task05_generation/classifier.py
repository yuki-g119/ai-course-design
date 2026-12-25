"""Independent MNIST assessor; smoke scores are explicitly not quality metrics."""
import argparse,time
import torch
from torch import nn
from torch.utils.data import DataLoader,Subset
from .common import ROOT,config,seed_all,device,atomic_checkpoint,save_json,memory,reset_memory
from .data import datasets,ResidentLoader
from .checks import finite_gradients

class MNISTClassifier(nn.Module):
    def __init__(self):
        super().__init__();self.features=nn.Sequential(nn.Conv2d(1,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(32,64,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Flatten(),nn.Linear(64*7*7,128),nn.ReLU())
        self.head=nn.Linear(128,10)
    def forward(self,x,return_features=False):
        h=self.features(x);return (self.head(h),h) if return_features else self.head(h)
def train(smoke=False):
    cfg=config('classifier.yaml');s=config('smoke.yaml');seed_all(cfg['seed']);dev=device();tr,va=datasets(cfg['seed'])
    if smoke:tr=Subset(tr,range(2*s['batch_size']));va=Subset(va,range(s['batch_size']))
    cfg={**cfg,'batch_size':s['batch_size'] if smoke else cfg['batch_size'],'epochs':1 if smoke else cfg['epochs'],'smoke':smoke}
    dl=DataLoader(tr,batch_size=s['batch_size'] if smoke else cfg['batch_size'],shuffle=True);vl=DataLoader(va,batch_size=128)
    if not smoke:
        dl=ResidentLoader(tr,cfg['batch_size'],dev,True,torch.Generator().manual_seed(cfg['seed']))
        vl=ResidentLoader(va,128,dev)
    model=MNISTClassifier().to(dev);optimizer=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate']);history=[];best=-1;reset_memory();start=time.perf_counter()
    root=ROOT/'runs/task05'/('smoke' if smoke else 'formal')/'classifier';root.mkdir(parents=True,exist_ok=True)
    if not smoke and (root/'best.pt').exists():raise FileExistsError('Refusing to overwrite formal classifier')
    save_json(root/'config.json',cfg)
    for epoch in range(1 if smoke else cfg['epochs']):
        epoch_start=time.perf_counter();model.train();total=torch.zeros((),device=dev);n=0
        for x,y in dl:
            optimizer.zero_grad(set_to_none=True);loss=nn.functional.cross_entropy(model(x.to(dev)),y.to(dev))
            if not torch.isfinite(loss):raise ValueError('Nonfinite classifier loss')
            loss.backward();finite_gradients(model);optimizer.step();total+=loss.detach()*len(x);n+=len(x)
        model.eval();correct=torch.zeros((),device=dev,dtype=torch.long);count=0
        with torch.inference_mode():
            for x,y in vl:correct+=(model(x.to(dev)).argmax(1)==y.to(dev)).sum();count+=len(y)
        score=float(correct)/count;history.append({'epoch':epoch+1,'loss':float(total)/n,'internal_validation_accuracy':score,'seconds':time.perf_counter()-epoch_start})
        if score>best:
            best=score;atomic_checkpoint(root/'best.pt',{'state_dict':model.state_dict(),'smoke':smoke,'config':cfg,'best_epoch':epoch+1,'validation_accuracy':score})
        save_json(ROOT/'results/task05_generation'/('smoke' if smoke else 'formal')/'classifier/history.json',history)
        print('classifier epoch',epoch+1,'validation accuracy',score,flush=True)
    restored=MNISTClassifier().to(dev);state=torch.load(root/'best.pt',map_location=dev,weights_only=False);restored.load_state_dict(state['state_dict']);restored.eval()
    x,_=next(iter(vl))
    if smoke:
        with torch.inference_mode():torch.testing.assert_close(model(x.to(dev)),restored(x.to(dev)),atol=1e-6,rtol=1e-6)
    result={'smoke':smoke,'purpose':'engineering_only_not_quality_evidence' if smoke else 'assessor_training','history':history,'reload_checked':smoke,'official_test_evaluated':False,'seconds':time.perf_counter()-start,'memory':memory()}
    save_json(ROOT/'results/task05_generation'/('smoke' if smoke else 'formal')/'classifier/results.json',result);print(result,flush=True);return result

def evaluate_and_freeze():
    """Single official-test pass; failing gate never triggers automatic retuning."""
    import stat
    from torchvision.datasets import MNIST
    from sklearn.metrics import accuracy_score,classification_report,confusion_matrix
    from .data import Digits
    from .common import paths,digest
    dest=ROOT/'results/task05_generation/metrics/classifier_eval.json'
    if dest.exists():raise FileExistsError('Official test already evaluated; refusing another pass')
    cfg=config('classifier.yaml');dev=device();checkpoint=ROOT/'runs/task05/formal/classifier/best.pt'
    state=torch.load(checkpoint,map_location=dev,weights_only=False)
    assert not state['smoke']
    model=MNISTClassifier().to(dev);model.load_state_dict(state['state_dict']);model.eval().requires_grad_(False)
    test=MNIST(paths()['mnist_root'],train=False,download=False)
    loader=ResidentLoader(Digits(test,range(len(test))),128,dev)
    reset_memory();start=time.perf_counter();truth=[];pred=[]
    with torch.inference_mode():
        for x,y in loader:truth.extend(y.cpu().tolist());pred.extend(model(x).argmax(1).cpu().tolist())
    score=accuracy_score(truth,pred);passed=score>=cfg['test_accuracy_gate']
    result={'test_samples':len(truth),'test_accuracy':score,'gate':cfg['test_accuracy_gate'],'gate_passed':passed,
            'best_epoch':state['best_epoch'],'internal_validation_accuracy':state['validation_accuracy'],
            'classification_report':classification_report(truth,pred,output_dict=True),'confusion_matrix':confusion_matrix(truth,pred).tolist(),
            'evaluation_seconds':time.perf_counter()-start,'evaluation_memory':memory(),'checkpoint_sha256':digest(checkpoint),
            'checkpoint':str(checkpoint),'training':__import__('json').loads((ROOT/'results/task05_generation/formal/classifier/results.json').read_text(encoding='utf8')),
            'single_test_pass':True,'frozen':passed}
    if passed:
        checkpoint.chmod(stat.S_IREAD)
        result['readonly']=not bool(checkpoint.stat().st_mode & stat.S_IWRITE)
    save_json(dest,result);print('CLASSIFIER TEST',score,'gate passed',passed,flush=True)
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--smoke-test',action='store_true');a=p.parse_args();train(a.smoke_test)
