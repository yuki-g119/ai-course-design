"""代表模型固定样本的中间层特征图；仅作描述性空间响应展示。"""
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from .splits import ROOT, dump, sha, verify_source
from .train import RESULT, protocol, ORDER
from .evaluate import EVAL

def plot_learning_curves():
    import matplotlib.pyplot as plt
    out = ROOT / 'results/task03_detection/curves'
    out.mkdir(parents=True, exist_ok=True)
    for key in ORDER:
        rows = [json.loads(s) for s in (RESULT / key / 'epochs.jsonl').read_text(encoding='utf-8').splitlines()]
        fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout='constrained')
        epochs = [r['epoch'] for r in rows]
        for k in rows[0]['losses']:
            axes[0,0].plot(epochs, [r['losses'][k] for r in rows], label=k)
        axes[0,0].set_title('Training losses'); axes[0,0].legend(fontsize=8)
        for ax, keys, title in [
            (axes[0,1], ['metrics/mAP50(B)', 'metrics/mAP50-95(B)'], 'Validation AP'),
            (axes[1,0], ['metrics/precision(B)', 'metrics/recall(B)'], 'Validation curve-derived P/R')]:
            for k in keys:
                ax.plot(epochs, [r['metrics'][k] for r in rows], label=k.replace('metrics/',''))
            ax.set_title(title); ax.legend(fontsize=8)
        for group in range(len(rows[0]['learning_rates'])):
            axes[1,1].plot(epochs, [r['learning_rates'][group] for r in rows], label=f'group {group}')
        axes[1,1].set_yscale('log')
        axes[1,1].legend(fontsize=8)
        axes[1,1].set_title('Actual learning rates (log scale)')
        for ax in axes.flat:
            ax.set_xlabel('Epoch'); ax.grid(alpha=.2)
        fig.suptitle(f'{key}: 100-epoch training and internal validation')
        fig.savefig(out / f'{key}_training.png', dpi=180)
        plt.close(fig)

def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cfg, _ = protocol()
    assert (EVAL / 'test_results.json').exists()
    plot_learning_curves()
    lock = json.loads((EVAL / 'evaluation_lock.json').read_text(encoding='utf-8'))
    key = lock['representative']
    state = json.loads((RESULT / key / 'status.json').read_text(encoding='utf-8'))
    checkpoint = ROOT / state['best_checkpoint']
    assert sha(checkpoint) == lock['checkpoint_sha256'][key]
    model = YOLO(str(checkpoint)).model.to('cuda').float().eval()
    module = model.model[6]
    captured = []
    def capture(_module, _args, output):
        captured[:] = [output.detach().float().cpu().numpy()]
    handle = module.register_forward_hook(capture)
    cases = json.loads((ROOT / 'results/task03_detection/errors/selected_cases.json').read_text(encoding='utf-8'))['cases'][:4]
    if not cases:
        cases = [dict(image=p) for p in sorted((ROOT / 'configs/task03_detection/test.txt').read_text(encoding='utf-8').splitlines())[:4]]
    out = ROOT / 'results/task03_detection/features'
    out.mkdir(parents=True, exist_ok=True)
    metadata = []
    try:
        for i, case in enumerate(cases, 1):
            image = Image.open(case['image']).convert('RGB')
            size = cfg['experiments'][key]['imgsz']
            rgb = LetterBox(new_shape=(size, size), auto=False)(image=np.asarray(image))
            x = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2,0,1))).float().unsqueeze(0).cuda()/255
            with torch.inference_mode():
                model(x)
            activation = captured[0][0]
            response = np.abs(activation).mean(axis=0)
            response = (response-response.min()) / max(float(response.max()-response.min()), 1e-12)
            heat = np.asarray(Image.fromarray(response.astype('float32')).resize((size,size), Image.Resampling.BILINEAR))
            fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout='constrained')
            axes[0].imshow(rgb); axes[0].set_title('Letterboxed input')
            axes[1].imshow(rgb); axes[1].imshow(heat, cmap='inferno', alpha=.45, vmin=0, vmax=1)
            axes[1].set_title('Layer 6 mean |activation| (per-image min-max)')
            for ax in axes: ax.axis('off')
            fig.suptitle(f'{key} | {Path(case["image"]).name} | descriptive feature response', fontsize=11)
            fig.savefig(out / f'feature_{i:02d}.png', dpi=180); plt.close(fig)
            fig, axes = plt.subplots(2, 4, figsize=(11, 5), layout='constrained')
            for channel, ax in enumerate(axes.flat):
                ax.imshow(activation[channel], cmap='viridis'); ax.set_title(f'Channel {channel}'); ax.axis('off')
            fig.savefig(out / f'channels_{i:02d}.png', dpi=180); plt.close(fig)
            metadata.append(dict(image=case['image'], layer=6, layer_type=type(module).__name__, shape=list(activation.shape)))
    finally:
        handle.remove()
    dump(out / 'metadata.json', dict(model=key, cases=metadata, normalization='per-image min-max for spatial overlay',
         interpretation='非 Grad-CAM；中间层通道响应不证明因果贡献，也不能据此排除背景捷径。'))
    verify_source()
    from .finalize import main as finalize
    finalize()

if __name__ == '__main__':
    main()
