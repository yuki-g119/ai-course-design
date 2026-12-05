"""阶段③完成后的独立记录审查；只读取检查点/日志，不读取测试图。"""
import json
import numpy as np
import torch
from .common import settings,sha,save
from .metrics import summarize

def main():
    _,paths=settings();checks=[]
    mapping=sha(paths['results_root']/'audit/classes_frozen.json');split=sha(paths['results_root']/'splits/split.json')
    for name in ['U1','D1','U2','D2']:
        file=paths['results_root']/f'stage03/{name}.json'
        if not file.exists():raise FileNotFoundError(f'{name}未完成，不能宣称四组验收通过')
        r=json.loads(file.read_text(encoding='utf8'));cfg=r['configuration'];h=r['history']
        assert not r['test_evaluated']
        assert cfg['mapping_sha256']==mapping and cfg['split_sha256']==split
        assert r['actual_epochs']==cfg['training']['epochs']==len(h)==40
        assert [x['epoch'] for x in h]==list(range(1,41))
        values=[x['validation']['miou'] for x in h];best=int(np.argmax(values))+1
        assert best==r['best_epoch']
        for epoch in h:
            expected=summarize(epoch['validation']['confusion_matrix'])
            for metric in ['miou','pixel_accuracy','mean_pixel_accuracy','macro_dice']:
                assert np.isclose(expected[metric],epoch['validation'][metric],rtol=0,atol=1e-12)
            assert np.isfinite(epoch['train_loss'])
        checkpoint=torch.load(r['best_checkpoint'],map_location='cpu',weights_only=False)
        assert checkpoint['epoch']==best and checkpoint['config']==cfg
        assert checkpoint['validation']==r['best_validation']==h[best-1]['validation']
        del checkpoint
        checks.append({'experiment':name,'epochs':40,'best_epoch':best,'metrics_recomputed':True,'checkpoint_matches':True})
    save(paths['results_root']/'stage03/verification.json',{'passed':True,'checks':checks,'frozen_mapping_unchanged':True,'fixed_split_unchanged':True,'test_evaluated':False})
    print('PASS: four histories, strict best selection, checkpoints and frozen protocol')

if __name__=='__main__':main()
