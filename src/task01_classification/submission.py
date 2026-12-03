"""仅检查预测格式，不读取答案或计算精度。"""
import argparse,csv
from pathlib import Path

def validate(path,expected_numbers):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        if reader.fieldnames!=['number','label']: raise ValueError('列名必须严格为number,label')
        rows=list(reader)
    try:
        numbers=[int(r['number']) for r in rows]; labels=[int(r['label']) for r in rows]
    except (ValueError,TypeError,KeyError) as e: raise ValueError('编号与标签必须为整数') from e
    if numbers!=list(expected_numbers): raise ValueError('编号缺失、重复或顺序错误')
    if any(not 0<=y<14 for y in labels): raise ValueError('标签不在0--13范围')
    return {'rows':len(rows),'columns':['number','label'],'valid':True}

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('file'); args=p.parse_args()
    print(validate(args.file,range(360)))
