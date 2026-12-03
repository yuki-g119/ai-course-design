"""只读盘点数据及环境，结果保存为 JSON。"""
from pathlib import Path
import json, importlib, csv
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'数据'
out={'datasets':{},'environment':{}}
for name in ['torch','torchvision','transformers','datasets','timm','ultralytics','openpyxl']:
 try:
  m=importlib.import_module(name)
  out['environment'][name]=getattr(m,'__version__','ok')
 except Exception as e: out['environment'][name]=str(e)
import torch
out['environment']['cuda']=torch.cuda.is_available()
out['environment']['gpu']=torch.cuda.get_device_name(0)
for p in D.glob('*.csv'):
 df=pd.read_csv(p)
 dates=pd.to_datetime(df.iloc[:,0])
 out['datasets'][p.name]={'rows':len(df),'columns':list(df.columns),'start':str(dates.min()),'end':str(dates.max()),'missing_values':int(df.isna().sum().sum()),'duplicate_dates':int(dates.duplicated().sum())}
 if p.name=='EC_hourly.csv':
  out['datasets'][p.name]['missing_hours']=len(pd.date_range('2004-05-01','2010-04-30 23:00',freq='h').difference(dates))
for p in (D/'public').iterdir():
 out['datasets'][p.name]={'files':sum(x.is_file() for x in p.rglob('*')),'images':sum(x.suffix.lower() in ['.jpg','.png','.jpeg'] for x in p.rglob('*'))}
df=pd.read_excel(D/'决赛答案.xlsx')
out['datasets']['决赛答案.xlsx']={'rows':len(df.dropna(how='all')),'start':str(df.iloc[:,0].min()),'end':str(df.iloc[:,0].max()),'role':'仅用于最终测试评估，禁止用于训练和调参'}
out['reuse']={'MNIST':'F:/学习/大二/工业大数据/任务一/data','parts':'F:/学习/大二/工业大数据/任务三','python':'F:/pytorch_gpu/venv/Scripts/python.exe'}
(D/'preparation_status.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(out,ensure_ascii=True,indent=2))
