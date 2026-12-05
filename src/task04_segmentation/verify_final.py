"""从保存预测独立重算统计，无额外模型推理或选模。"""
import json
import numpy as np
from PIL import Image
from .common import save,read_mask,map_labels
from .dataset import protocol
from .evaluate import freeze,summarize_reject
from .metrics import confusion,summarize
from .sam_infer import semantic_prompt_metrics

def main():
    paths,split,records=protocol();out,_=freeze(paths);ids=sorted(k for k,v in split['assignments'].items() if v['split']=='test')
    matrices={n:np.zeros((8,9 if n.startswith('SAM') else 8),dtype=np.int64) for n in ['U1','D1','U2','D2','SAM_box','SAM_point']}
    for key in ids:
        gt=map_labels(read_mask(paths['dataset_root']/records[key]['mask']))
        assert (out/f'sam/{key}/result.json').exists()
        for name,matrix in matrices.items():
            path=out/f'sam/{key}/{name[4:]}.png' if name.startswith('SAM') else out/f'predictions/{name}/{key}.png'
            p=np.asarray(Image.open(path));matrix+=np.array(semantic_prompt_metrics(p,gt)['confusion_with_reject']) if name.startswith('SAM') else confusion(p,gt)
    for name,matrix in matrices.items():
        expected=summarize_reject(matrix) if name.startswith('SAM') else summarize(matrix)
        actual=json.loads((out/f'{name}.json').read_text(encoding='utf8'))
        for metric in ['miou','pixel_accuracy','mean_pixel_accuracy','macro_dice']:
            assert np.isclose(expected[metric],actual[metric],rtol=0,atol=1e-12),(name,metric)
        assert expected['valid_pixels']==actual['valid_pixels']
    save(out/'verification.json',{'passed':True,'models':6,'images_per_model':len(ids),'saved_predictions_checked':len(ids)*6,
                                   'metrics_independently_recomputed':True,'frozen_hashes_match':True,'extra_model_inference':False})
    print('PASS: 858 predictions; accumulated metrics and frozen hashes match')

if __name__=='__main__':main()
