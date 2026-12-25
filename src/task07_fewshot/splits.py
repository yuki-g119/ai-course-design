"""仅打乱 background 字母表；test 完整保留，不生成测试 episode。"""
import random
from .common import RESULTS, CONFIG, read, write, protocol

def main():
    rows = read(RESULTS / 'audit/index.json')
    cfg = protocol()
    alphabets = sorted({r['alphabet'] for r in rows if r['source'] == 'background'})
    assert len(alphabets) == 30
    random.Random(cfg['seed']).shuffle(alphabets)
    train = set(alphabets[:24])
    sets = {
        'meta-train': [r for r in rows if r['source'] == 'background' and r['alphabet'] in train],
        'meta-val': [r for r in rows if r['source'] == 'background' and r['alphabet'] not in train],
        'meta-test': [r for r in rows if r['source'] == 'evaluation']}
    for a, b in [('meta-train', 'meta-val'), ('meta-train', 'meta-test'), ('meta-val', 'meta-test')]:
        for key in ['alphabet', 'class_id', 'id', 'sha256']:
            assert not {r[key] for r in sets[a]} & {r[key] for r in sets[b]}, (a, b, key)
    summary = {}
    for s, rs in sets.items():
        selected = [r for r in rs if r['selected']]
        summary[s] = dict(alphabets=sorted({r['alphabet'] for r in rs}),
                          classes=len({r['class_id'] for r in rs}),
                          raw_images=len(rs), unique_images=len(selected))
        write(CONFIG / f'splits/{s}.json', selected, frozen=True)
    assert summary['meta-test']['classes'] == cfg['expected_test_classes']
    assert len(summary['meta-train']['alphabets']) == 24
    assert len(summary['meta-val']['alphabets']) == 6
    write(RESULTS / 'audit/splits_summary.json', summary, frozen=True)
    print(summary)

if __name__ == '__main__':
    main()
