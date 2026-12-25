"""只读原图审计，生成稳定索引及字节重复隔离清单。"""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
from .common import RESULTS, data_roots, sha, write

def inspect(item):
    split, base, path = item
    rel = path.relative_to(base).as_posix()
    row = dict(id=f'{split}/{rel}', source=split, relative=rel,
               alphabet=path.parent.parent.name, character=path.parent.name,
               class_id=f'{split}/{path.parent.parent.name}/{path.parent.name}', sha256=sha(path))
    try:
        with Image.open(path) as im:
            im.load()
            a = np.asarray(im.convert('L'))
            row.update(size=list(im.size), mode=im.mode, mean=float(a.mean()),
                       border_mean=float(np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]]).mean()))
    except Exception as exc:
        row['error'] = repr(exc)
    return row

def main():
    roots = data_roots()
    tasks = [(s, base, p) for s, base in roots.items() for p in sorted(base.glob('*/*/*.png'))]
    assert tasks, '没有本地图像；禁止自动下载'
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(inspect, tasks))
    assert not [r for r in rows if 'error' in r], '损坏文件，参照只读检查修复后重试'
    groups = defaultdict(list)
    for r in rows:
        groups[r['sha256']].append(r)
    duplicate_groups = [[r['id'] for r in rs] for rs in groups.values() if len(rs) > 1]
    assert all(len({r['class_id'] for r in rs}) == 1 for rs in groups.values()), '存在跨类别重复，需人工审查'
    unique = {min(rs, key=lambda r: r['id'])['id'] for rs in groups.values()}
    for r in rows:
        r['selected'] = r['id'] in unique
    summary = {}
    for s in roots:
        selected = [r for r in rows if r['source'] == s]
        counts = Counter(r['class_id'] for r in selected)
        dedup = Counter(r['class_id'] for r in selected if r['selected'])
        summary[s] = dict(alphabets=len({r['alphabet'] for r in selected}), classes=len(counts),
                          images=len(selected), unique_images=sum(dedup.values()),
                          per_class_histogram=dict(Counter(counts.values())),
                          unique_under18=[c for c, n in dedup.items() if n < 18],
                          modes=dict(Counter(r['mode'] for r in selected)),
                          resolutions=dict(Counter(str(r['size']) for r in selected)),
                          mean_gray=float(np.mean([r['mean'] for r in selected])),
                          border_mean_gray=float(np.mean([r['border_mean'] for r in selected])))
        assert not summary[s]['unique_under18']
    out = RESULTS / 'audit'
    write(out / 'index.json', rows, frozen=True)
    write(out / 'duplicates.json', duplicate_groups, frozen=True)
    write(out / 'summary.json', summary, frozen=True)
    print(summary, flush=True)

if __name__ == '__main__':
    main()
