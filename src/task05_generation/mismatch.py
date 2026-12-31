"""任务五 CM（条件错配负样本）训练与评价入口。"""
import json
import platform

import torch
import torchvision

from .common import ROOT, digest, save_json
from .stage05_eval import evaluate
from .train_gan import train


def main():
    res_dir = ROOT / 'results/task05_generation'
    ref_file = res_dir / 'stage05/baselines/cGAN_base/metrics.json'
    ref = json.loads(ref_file.read_text(encoding='utf8'))
    classifier = ROOT / 'runs/task05/formal/classifier/best.pt'

    # 确认 GPU 可用且沿用同一冻结分类器
    assert torch.cuda.is_available() and digest(classifier) == ref['assessor_sha256']

    # 记录原始基线哈希，方便训练结束后核对未被覆盖
    tracked = [ref_file, classifier, res_dir / 'audit/mnist_split.json']
    for name in ('cgan', 'cgan_diag_fix', 'dcgan', 'dcgan_diag_fix', 'vanilla'):
        tracked += [ROOT / f'runs/task05/formal/{name}/checkpoint.pt', res_dir / 'formal' / name / 'results.json']
    before = {str(p.relative_to(ROOT)): digest(p) for p in tracked}

    dest = res_dir / 'formal/cgan_mismatch'
    if (dest / 'results.json').exists():
        raise FileExistsError('CM 正式结果已存在，避免重复覆盖')

    # 先跑小批量冒烟验证，再启动 30 轮正式训练和 10,000 张独立评价
    train('cgan_mismatch', smoke=True)
    save_json(dest / 'provenance.json', {
        'originals': before,
        'torch': torch.__version__,
        'torchvision': torchvision.__version__,
        'python': platform.python_version(),
        'gpu': torch.cuda.get_device_name(),
    })
    result = train('cgan_mismatch')
    evaluate('cgan_mismatch', 'cgan_mismatch', 'supplement')

    # 核对评价噪声、分类器与旧实验文件均一致
    met = json.loads((res_dir / 'stage05/supplement/cgan_mismatch/metrics.json').read_text(encoding='utf8'))
    assert met['noise_sha256'] == ref['noise_sha256'] and met['assessor_sha256'] == ref['assessor_sha256']
    assert all(digest(ROOT / k) == v for k, v in before.items())
    save_json(dest / 'verified.json', {
        'originals_unchanged': True,
        'noise_match': True,
        'assessor_match': True,
        'steps': result['steps'],
    })


if __name__ == '__main__':
    main()
