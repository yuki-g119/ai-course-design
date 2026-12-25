import json
from .data import CFG, read

D = CFG / 'prompts'


def messages(q, text, examples=()):
    if q not in ('Q1','Q2','Q3','Q4') or not isinstance(text, str) or not text.strip():
        raise ValueError('Bad prompt or review')
    fmt = json.loads(read(D / 'formats.json'))['json' if q in ('Q3','Q4') else 'plain']
    system = (read(D / 'structured.txt').strip().replace('{format}', fmt) if q == 'Q3'
              else read(D / 'base.txt').strip() + ' ' + fmt)
    out = [dict(role='system', content=system)]

    def review(value):
        return dict(role='user', content=json.dumps({'review': value}, ensure_ascii=False))

    if q == 'Q2':
        if (len(examples) != 4 or any(e['role'] != 'train' for e in examples)
                or sorted(e['label'] for e in examples) != [0,0,1,1]
                or len({e['text'] for e in examples}) != 4
                or any(e['text'] == text for e in examples)):
            raise ValueError('Unsafe demonstrations')
        for e in examples:
            out.extend([review(e['text']), dict(role='assistant', content=str(e['label']))])
    return out + [review(text)]
