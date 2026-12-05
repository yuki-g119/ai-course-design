"""Exact-text groups are indivisible; held-out records are never resampled."""
from collections import defaultdict, Counter
from sklearn.model_selection import train_test_split

def partition(records, seed=2026):
    groups = defaultdict(list)
    for row in records:
        groups[row['clean_hash']].append(row)
    eligible, exclusions = [], []
    for group in groups.values():
        labels = {r['label'] for r in group if r['label'] is not None}
        held = any(r['role'] == 'final' for r in group)
        conflict = len(labels) > 1
        development = [r for r in group if r['role'] == 'development']
        for i, row in enumerate(development):
            reason = ('label_conflict' if conflict else 'final_overlap' if held
                      else 'empty_text' if not row['text'] else
                      'duplicate' if i else None)
            if reason:
                exclusions.append({'id': row['id'], 'reason': reason})
            else:
                eligible.append(row)
    train, val = train_test_split(eligible, test_size=.1, random_state=seed,
                                 stratify=[r['label'] for r in eligible])
    for rows, role in [(train, 'train'), (val, 'validation')]:
        for row in rows:
            row['role'] = role
    assert not ({r['clean_hash'] for r in train} & {r['clean_hash'] for r in val})
    return train, val, exclusions
