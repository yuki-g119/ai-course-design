import json


def parse(q, content):
    if not isinstance(content, str):
        raise ValueError('Not text')
    if q in ('Q1','Q2'):
        if content.strip() in ('0','1'):
            return int(content.strip())
    elif q in ('Q3','Q4'):
        def unique(pairs):
            if len(pairs) != 1:
                raise ValueError('Expected exactly one field')
            return dict(pairs)
        obj = json.loads(content, object_pairs_hook=unique)
        if isinstance(obj, dict) and type(obj.get('label')) is int and obj['label'] in (0,1):
            return obj['label']
    raise ValueError('Invalid label format')
