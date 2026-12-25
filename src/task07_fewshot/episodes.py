"""固定五类、三张支持候选和十五张查询；1-shot 为 support3 首张。"""
import argparse
import random
from collections import defaultdict
from .common import CONFIG, RESULTS, read, write, protocol

class EpisodeSampler:
    def __init__(self, split='meta-train', seed=2026):
        assert split in {'meta-train', 'meta-val'}, '阶段②禁止生成最终测试 episode'
        self.rng = random.Random(seed)
        self.split = split
        self.classes = defaultdict(list)
        for r in read(CONFIG / f'splits/{split}.json'):
            assert r['selected']
            self.classes[r['class_id']].append(r)
        assert all(len(rs) >= 18 for rs in self.classes.values())

    def sample(self, number=0):
        result = dict(episode_id=f'{self.split}/{number:06d}', classes=[])
        for c in self.rng.sample(sorted(self.classes), 5):
            rs = self.rng.sample(self.classes[c], 18)
            assert len({r['sha256'] for r in rs}) == 18
            result['classes'].append(dict(class_id=c, support3=rs[:3], query=rs[3:]))
        return result

def main():
    parser = argparse.ArgumentParser()
    cfg = protocol()
    parser.add_argument('--count', type=int, default=cfg['val_episodes'])
    args = parser.parse_args()
    assert args.count == cfg['val_episodes'], '冻结的官方内部验证清单不可改变 episode 数量'
    sampler = EpisodeSampler('meta-val', cfg['seed'])
    write(RESULTS / 'episodes/meta-val_paired.json', [sampler.sample(i) for i in range(args.count)], frozen=True)

if __name__ == '__main__':
    main()
