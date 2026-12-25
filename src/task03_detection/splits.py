"""冻结去重清单；原始数据只读，框标签整份逐字节复制到派生目录。"""
import hashlib
import json
import shutil
from collections import defaultdict, Counter
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / '数据/public/african-wildlife'
STAGED = ROOT / '数据/processed/task03_detection/frozen_v1'
OUT = ROOT / 'configs/task03_detection'
AUDIT = ROOT / 'results/task03_detection/audit'
NAMES = ['buffalo', 'elephant', 'rhino', 'zebra']

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def snapshot():
    return {p.relative_to(SOURCE).as_posix(): sha(p)
            for p in sorted(SOURCE.rglob('*')) if p.is_file()}

def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')

def verify_source():
    baseline = json.loads((AUDIT / 'frozen_source_hashes.json').read_text(encoding='utf-8'))
    assert snapshot() == baseline, '原始目录文件集合或内容发生变化'

def main():
    before = snapshot()
    baseline = AUDIT / 'frozen_source_hashes.json'
    if baseline.exists():
        assert json.loads(baseline.read_text(encoding='utf-8')) == before
    records = json.loads((AUDIT / 'records.json').read_text(encoding='utf-8'))
    current_images = {p.relative_to(SOURCE).as_posix() for p in (SOURCE / 'images').rglob('*')
                      if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}}
    current_labels = {p.relative_to(SOURCE).as_posix() for p in (SOURCE / 'labels').rglob('*.txt')}
    assert current_images == {r['image'] for r in records}, '原图集合与审计记录不符'
    assert current_labels == {r['label'] for r in records}, '原标签集合与审计记录不符'
    groups = defaultdict(list)
    for r in records:
        assert before[r['image']] == r['sha256']
        assert before[r['label']] == r['label_sha256']
        groups[r['sha256']].append(r)
    duplicates = json.loads((AUDIT / 'duplicates.json').read_text(encoding='utf-8'))
    assert {g['sha256'] for g in duplicates} == {h for h, rs in groups.items() if len(rs) > 1}
    for group in duplicates:
        assert sorted(group['images']) == sorted(r['image'] for r in groups[group['sha256']])
    kept, removed = [], []
    for rs in groups.values():
        rs = sorted(rs, key=lambda r: r['image'])
        test = [r for r in rs if r['split'] == 'test']
        val = [r for r in rs if r['split'] == 'val']
        selected = test or val[:1] or rs[:1]
        kept.extend(selected)
        removed.extend(r for r in rs if r not in selected)
    summary = {'policy_version': 'frozen_v1', 'names': NAMES, 'splits': {},
               'removed': removed, 'test_internal_duplicates_preserved': True}
    paths, hashes = {}, {}
    OUT.mkdir(parents=True, exist_ok=True)
    for split, expected in [('train', 1017), ('val', 222), ('test', 227)]:
        rows = sorted([r for r in kept if r['split'] == split], key=lambda r: r['image'])
        assert len(rows) == expected, (split, len(rows))
        counts = Counter()
        images = []
        for r in rows:
            for key, hash_key in [('image', 'sha256'), ('label', 'label_sha256')]:
                dst = STAGED / r[key]
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.exists():
                    shutil.copyfile(SOURCE / r[key], dst)
                assert sha(dst) == r[hash_key], f'派生副本不一致: {dst}'
            images.append((STAGED / r['image']).as_posix())
            counts.update(b['class'] for b in r['boxes'])
        (OUT / f'{split}.txt').write_text('\n'.join(images) + '\n', encoding='utf-8')
        paths[split] = {r['image'] for r in rows}
        hashes[split] = {r['sha256'] for r in rows}
        summary['splits'][split] = {'images': len(rows), 'instances': sum(counts.values()),
                                    'class_instances': {n: counts[i] for i, n in enumerate(NAMES)}}
    for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
        assert not paths[a] & paths[b]
        assert not hashes[a] & hashes[b]
    config = {'path': STAGED.as_posix(), 'names': dict(enumerate(NAMES)),
              **{s: (OUT / f'{s}.txt').as_posix() for s in paths}}
    (OUT / 'frozen.yaml').write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding='utf-8')
    assert before == snapshot(), '生成清单修改了原始文件'
    dump(baseline, before)
    dump(AUDIT / 'frozen_manifest.json', {'kept': kept, 'removed': removed})
    summary['source_unchanged'] = True
    summary['cross_split_path_and_sha_overlap'] = 0
    dump(AUDIT / 'frozen_summary.json', summary)
    print(json.dumps(summary['splits'], ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
