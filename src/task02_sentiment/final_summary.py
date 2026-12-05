"""Report actual frozen outputs only; no test-driven selection."""
import json,argparse,time
from .audit import ROOT
from .freeze import FINAL,load_manifest

def main():
    manifest=load_manifest();path=ROOT/'report/task02_sentiment/STAGE05_RESULTS.md'
    text=path.read_text(encoding='utf8')
    text+='\n## Inference measurements\n\nGPU numbers use fixed padded lengths, batch sizes 1/16, FP32/BF16, 10 warmups and 30 CUDA-event repeats. End-to-end measurements include tokenization, transfers, inference and CPU probability output (10 repeats). Disk I/O is excluded. Classical baseline measurements run on CPU, separately.\n\n'
    text+='| Model | Length | Precision | Batch | GPU median ms | GPU samples/s | End-to-end median ms |\n|---|---:|---|---:|---:|---:|---:|\n'
    for r in json.loads((FINAL/'benchmark.json').read_text()):
        text+=f"| {r['id']} | {r.get('length','—')} | {r['precision']} | {r['batch']} | {r.get('gpu_median_ms',float('nan')):.2f} | {r.get('gpu_samples_per_second',float('nan')):.1f} | {r['e2e_median_ms']:.2f} |\n"
    text+='\n## Explanation boundaries\n\nPCA uses a seed-2026 subset of at most 2000 examples, and is descriptive only. Occlusion samples up to 24 evenly spaced visible word spans and retokenizes after whole-word removal. It can shift positions and truncation boundaries and introduces distribution shift. Attention uses a sampled submatrix of last-layer head-averaged weights without renormalization; attention is not causal explanation. No explanations are used to change the frozen models.\n\n'
    for e in manifest['entries']:
        if not e['representative']:continue
        text+=f"### {e['id']} fixed explanation examples\n\n"
        for r in json.loads((FINAL/e['id']/'explanations.json').read_text()):
            pairs=sorted(zip(r['words'],r['positive_probability_drop']),key=lambda p:abs(p[1]),reverse=True)[:3]
            text+=f"- {r['id']}: truth {r['truth']}, prediction {r['prediction']}; largest sampled word-removal changes: "+', '.join(f'{w!r} ({v:+.3f})' for w,v in pairs)+'.\n'
    text+='\nFull per-class metrics and confusion counts are in each frozen model folder. Paired errors use the first 12 lexicographically sorted error-union IDs. Lexical negation/contrast flags are screening cues; irony and mixed-sentiment interpretations require manual reading. Final model choices remain those in frozen_manifest.json.\n'
    path.write_text(text,encoding='utf8')
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--watch',action='store_true');args=parser.parse_args()
    if args.watch:
        while True:
            status=json.loads((FINAL/'pipeline_status.json').read_text())
            if status.get('failed'):raise RuntimeError(str(status['failed']))
            if status.get('all_complete'):break
            time.sleep(30)
    main()
