"""Read-only timestamps/targets audit. Answer workbook is metadata-only."""
import csv
import numpy as np
import pandas as pd
import openpyxl
from .common import ROOT,RESULTS,paths,config,save,sha

def read_series(key):
    item=paths()['datasets'][key];path=ROOT/item['path'];frame=pd.read_csv(path,encoding='utf8')
    assert list(frame.columns)==[item['time'],item['target']],list(frame.columns)
    out=pd.DataFrame({'ds':pd.to_datetime(frame[item['time']],errors='raise'),'y':pd.to_numeric(frame[item['target']],errors='raise')})
    return out,path
def main():
    settings=config('audit');result={};gaps=[]
    for key in paths()['datasets']:
        frame,path=read_series(key);time=frame['ds'];hourly=key=='electricity'
        start=pd.Timestamp(settings['electricity_expected_start']) if hourly else time.min()
        end=pd.Timestamp(settings['electricity_expected_end']) if hourly else time.max()
        expected=pd.date_range(start,end,freq='h' if hourly else 'MS');missing=expected.difference(time)
        result[key]={'path':path.relative_to(ROOT).as_posix(),'sha256':sha(path),'rows':len(frame),
            'columns':list(pd.read_csv(path,nrows=0).columns),'start':str(time.min()),'end':str(time.max()),
            'expected_rows':len(expected),'null_values':int(frame.isna().sum().sum()),'duplicate_timestamps':int(time.duplicated().sum()),
            'ascending':bool(time.is_monotonic_increasing),'nonpositive_values':int((frame.y<=0).sum()),
            'nonfinite_values':int((~np.isfinite(frame.y)).sum()),'minimum':float(frame.y.min()),'maximum':float(frame.y.max()),
            'missing_count':len(missing),'missing_timestamps':missing.astype(str).tolist(),
            'timezone':'naive; no timezone assigned','unit':paths()['datasets'][key].get('unit','unverified'),
            'description':paths()['datasets'][key].get('description','')}
        assert result[key]['ascending'] and not result[key]['duplicate_timestamps']
        for stamp in missing:
            earlier=frame[frame.ds<stamp];later=frame[frame.ds>stamp]
            gaps.append({'dataset':key,'timestamp':str(stamp),'kind':'leading' if earlier.empty else 'internal',
                         'previous_csv_line':int(earlier.index[-1])+2 if len(earlier) else None,
                         'next_csv_line':int(later.index[0])+2 if len(later) else None,
                         'line_convention':'CSV header is line 1; missing record itself has no source line'})
    save(RESULTS/'audit/data_audit.json',result);save(RESULTS/'audit/time_gaps.json',gaps)
    target=pd.date_range(settings['forecast_start'],settings['forecast_end'],freq='h')
    answer=[]
    for file in (ROOT/paths()['raw_root']).glob('*.xlsx'):
        book=openpyxl.load_workbook(file,read_only=True,data_only=True)
        for sheet in book:
            iterator=sheet.iter_rows(values_only=True);header=next(iterator,None)
            entry={'file':file.relative_to(ROOT).as_posix(),'sha256':sha(file),'sheet':sheet.title,'header':list(header or []),
                   'physical_rows_including_header':sheet.max_row,'used_for_smoke':False}
            if header and 'Datetime' in header:
                col=header.index('Datetime');stamps=[];unparseable=0;blank_timestamp_rows=0;missing_target_cells=0
                target_col=header.index('Electricity_consumption') if 'Electricity_consumption' in header else None
                for row in iterator:
                    value=row[col] if col<len(row) else None
                    if value is None:blank_timestamp_rows+=1;continue
                    try:
                        stamp=pd.Timestamp(value);stamps.append(stamp)
                        if target.min()<=stamp<=target.max():
                            number=row[target_col] if target_col is not None and target_col<len(row) else None
                            try:valid=number is not None and bool(np.isfinite(float(number)))
                            except (ValueError,TypeError):valid=False
                            if not valid:missing_target_cells+=1
                    except Exception:unparseable+=1
                index=pd.DatetimeIndex(stamps);selected=index[(index>=target.min())&(index<=target.max())]
                entry.update(timestamp_rows=len(index),start=str(index.min()),end=str(index.max()),
                             target_timestamp_rows=len(selected),target_unique=len(selected.unique()),target_missing=len(target.difference(index)),
                             duplicate_timestamps=int(index.duplicated().sum()),unparseable=unparseable,
                             blank_timestamp_rows=blank_timestamp_rows,target_missing_or_nonfinite_cells=missing_target_cells,
                             conclusion='independent target coverage and numeric presence audited; values not used in model or scored')
            answer.append(entry)
        book.close()
    save(RESULTS/'audit/answer_metadata.json',answer)
    save(RESULTS/'audit/original_hashes.json',{v['path']:v['sha256'] for v in result.values()})
    print({k:(v['rows'],v['missing_count']) for k,v in result.items()});print('answer timestamp metadata',answer)
if __name__=='__main__':main()
