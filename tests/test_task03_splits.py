"""验证冻结政策与派生标签完整性；不加载测试集做模型评价。"""
import json
import unittest
from collections import defaultdict
from src.task03_detection.splits import AUDIT, SOURCE, STAGED, sha, verify_source

class FrozenSplitsTest(unittest.TestCase):
    def test_policy_and_hash_isolation(self):
        data = json.loads((AUDIT / 'frozen_manifest.json').read_text(encoding='utf-8'))
        kept = data['kept']
        expected = {'train': 1017, 'val': 222, 'test': 227}
        sets = {}
        for split, n in expected.items():
            rows = [r for r in kept if r['split'] == split]
            self.assertEqual(len(rows), n)
            sets[split] = {r['sha256'] for r in rows}
        for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
            self.assertFalse(sets[a] & sets[b])
        for r in kept:
            self.assertEqual(sha(STAGED / r['label']), r['label_sha256'])
        self.assertFalse(any(r['split'] == 'test' for r in data['removed']))
        groups = defaultdict(list)
        for r in kept + data['removed']:
            groups[r['sha256']].append(r)
        actual = {r['image'] for r in kept}
        for rs in groups.values():
            test = [r['image'] for r in rs if r['split'] == 'test']
            val = sorted(r['image'] for r in rs if r['split'] == 'val')
            train = sorted(r['image'] for r in rs if r['split'] == 'train')
            expected_group = set(test or val[:1] or train[:1])
            self.assertEqual(actual & {r['image'] for r in rs}, expected_group)

    def test_original_directory_unchanged(self):
        verify_source()

if __name__ == '__main__':
    unittest.main()
