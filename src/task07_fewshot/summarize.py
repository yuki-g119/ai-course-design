"""报告生成：仅读取已验收记录，数值单一来源，禁止启动训练或重选模型。"""
import json
import shutil
import ast
from pathlib import Path
from .common import ROOT,RESULTS,read,sha

REPORT=ROOT/'report/task07_fewshot'
IDS={'protonet_1shot_seed2026':'P1','protonet_3shot_seed2026':'P3',
     'siamese_1shot_seed2026':'S1','siamese_3shot_seed2026':'S3',
     'maml_1shot_seed2026':'M1','maml_3shot_seed2026':'M3',
     'fomaml_1shot_seed2026':'F1','fomaml_3shot_seed2026':'F3',
     'protonet_cosine_1shot_seed2026':'C1','protonet_cosine_3shot_seed2026':'C3',
     'protonet_repeat_1shot_seed2027':'R1','protonet_repeat_3shot_seed2027':'R3'}
FAMILIES={'protonet':'ProtoNet 欧氏','siamese':'Siamese','maml':'MAML 二阶',
          'fomaml':'FOMAML 一阶','protonet_cosine':'ProtoNet 余弦','protonet_repeat':'ProtoNet 欧氏'}
TEXIDS={x:y for x,y in zip(IDS.values(),['Pone','Pthree','Sone','Sthree','Mone','Mthree','Fone','Fthree','Cone','Cthree','Rone','Rthree'])}

def main():
    REPORT.mkdir(parents=True,exist_ok=True)
    generated=REPORT/'generated';generated.mkdir(exist_ok=True)
    sources=[RESULTS/'FINAL_RESULTS.json',RESULTS/'metrics/STAGE03_RESULTS.json',
        RESULTS/'audit/summary.json',RESULTS/'audit/splits_summary.json',
        RESULTS/'final/benchmark.json',RESULTS/'freeze/stage05_manifest.json',
        RESULTS/'final/adaptation_diagnostics.json',RESULTS/'figures/manifest.json']
    for name in IDS:
        sources += [RESULTS/'final'/f'{name}.json',RESULTS/'metrics'/name/'summary.json']
        sources += sorted((RESULTS/'metrics'/name).glob('train_*.jsonl'))
    digests={str(p.relative_to(ROOT)):sha(p) for p in sources}
    final=read(sources[0]);stage03=read(sources[1]);audit=read(sources[2]);splits=read(sources[3])
    frozen=read(RESULTS/'freeze/stage05_manifest.json')
    assert len(final['stage05'])==12 and len(final['stage04'])==6
    assert all(sha(ROOT/m['checkpoint'])==m['checkpoint_sha256'] for m in frozen['models'])
    accepted={r['run']:r for r in stage03['records']}
    vals={r['run']:r for r in final['stage04']};vals.update(accepted)
    rows={r['name']:r for r in final['stage05']}
    ledger=[];macros=[]
    def value(source,key,raw,unit,places=4,scale=1):
        display=f'{raw*scale:.{places}f}'
        ledger.append(dict(source=source,key=key,raw=raw,scale=scale,unit=unit,decimal_places=places,display=display))
        return display
    def macro(name,display):macros.append('\\newcommand{\\'+name+'}{'+str(display)+'}')
    def number(name,raw,places=4,scale=1,source='FINAL_RESULTS.json',key='',unit=''):
        display=value(source,key,raw,unit,places,scale);macro(name,display);return display
    def table(filename,header,body,spec):
        text=r'\begin{tabular}{'+spec+r'}\toprule'+'\n'+header+r'\\\midrule'+'\n'
        text+='\n'.join(' & '.join(map(str,r))+r' \\' for r in body)
        text+='\n'+r'\bottomrule\end{tabular}'+'\n'
        # 上面的表格起始换行必须是真实换行，不是控制序列 \n。
        text=text.replace('\\toprule\\n', '\\toprule\n')
        (generated/filename).write_text(text,encoding='utf-8')
    validation=[];accuracy=[];compute=[];idrows=[]
    for name,identifier in IDS.items():
        r=rows[name];v=vals[name];prefix=TEXIDS[identifier]
        raw=read(RESULTS/'final'/f'{name}.json')
        assert raw['mean_accuracy']==r['accuracy'] and raw['episode_sd']==r['episode_sd']
        assert raw['bootstrap95']==r['bootstrap95'] and len(raw['episode_correct'])==1000
        assert abs(sum(raw['episode_correct'])/75000-r['accuracy'])<1e-12
        for suffix,key,scale in [('Acc','accuracy',100),('SD','episode_sd',100),('Time','train_wall_seconds',1),
                                ('Allocated','peak_allocated_mib',1),('Reserved','peak_reserved_mib',1),
                                ('Support','support_ms',1),('Query','query_ms',1),('Latency','complete_ms',1)]:
            places=4 if suffix in ['Acc','SD'] else (3 if suffix in ['Support','Query','Latency'] else 2)
            number(prefix+suffix,r[key],places,scale,key=name+'/'+key)
        number(prefix+'AbsAcc',r['accuracy'],2,100,key=name+'/accuracy',unit='%')
        number(prefix+'Val',v['best_accuracy'],4,100,source='metrics/STAGE03_RESULTS.json' if name in accepted else 'FINAL_RESULTS.json/stage04',key=name+'/best_accuracy')
        number(prefix+'CILow',r['bootstrap95'][0],4,100,key=name+'/bootstrap95/0',unit='%')
        number(prefix+'CIHigh',r['bootstrap95'][1],4,100,key=name+'/bootstrap95/1',unit='%')
        number(prefix+'TailLatency',r['complete_p95_ms'],3,key=name+'/complete_p95_ms',unit='ms')
        validation.append([identifier,r'\mbox{'+FAMILIES[r['family']]+'}',r['shot'],r['seed'],v['best_step'],f"{v['best_accuracy']*100:.4f}"])
        accuracy.append([identifier,f"{r['accuracy']*100:.4f}",r'$['+f"{r['bootstrap95'][0]*100:.4f}"+r',\,'+f"{r['bootstrap95'][1]*100:.4f}"+r']$',f"{r['episode_sd']*100:.4f}"])
        compute.append([identifier,f"{r['train_wall_seconds']:.2f}",f"{r['peak_allocated_mib']:.2f} / {r['peak_reserved_mib']:.2f}",f"{r['support_ms']:.3f}",f"{r['query_ms']:.3f}",f"{r['complete_ms']:.3f}",f"{r['complete_p95_ms']:.3f}"])
        idrows.append([identifier,r'\mbox{'+FAMILIES[r['family']]+'}',r['shot'],r['seed']])
    table('validation.tex','编号 & 算法/度量 & Shot & Seed & 最佳步数 & 验证Acc/\%',validation,'llrrrr')
    table('accuracy.tex','编号 & 测试Acc/\% & Bootstrap 95\% CI/\% & Episode SD/百分点',accuracy,'lrrr')
    table('compute.tex',r'编号 & \shortstack{训练总时间\\(s)} & \mbox{峰值 A/R (MiB)} & \shortstack{支持集\\/ms} & \shortstack{查询集\\/ms} & \shortstack{完整\\/ms} & \shortstack{完整P95\\/ms}',compute,'lrrrrrr')
    table('ids.tex','编号 & 算法/度量 & Shot & Seed',idrows,'llrr')
    pairs=[];shotrows=[]
    for i,p in enumerate(final['paired_comparisons']):
        aid,bid=IDS[p['a']],IDS[p['b']]
        mean=value('FINAL_RESULTS.json',f'paired_comparisons/{i}/mean_difference',p['mean_difference'],'百分点',4,100)
        ci=r'$['+f"{p['bootstrap95'][0]*100:+.4f}"+r',\,'+f"{p['bootstrap95'][1]*100:+.4f}"+r']$'
        pair=[r'$\mathrm{'+aid+r'} - \mathrm{'+bid+r'}$',f"${p['mean_difference']*100:+.4f}$",ci]
        pairs.append(pair)
        macro(TEXIDS[aid]+'Minus'+TEXIDS[bid],f"{p['mean_difference']*100:+.4f}")
        if p['kind']=='3shot_minus_1shot':shotrows.append(pair)
    table('pairs.tex','对照（前者减后者） & 平均差/百分点 & 配对95\% CI/百分点',pairs,'lrr')
    table('shot_gains.tex','3-shot $-$ 1-shot & 平均差/百分点 & 配对95\% CI/百分点',shotrows,'lrr')
    splitrows=[]
    for split in ['meta-train','meta-val','meta-test']:
        r=splits[split];splitrows.append([r'\mbox{'+split+'}',len(r['alphabets']),r['classes'],r['raw_images'],r['unique_images']])
    table('splits.tex','划分 & 字母表 & 类别 & 原始图像 & 去重可采样图像',splitrows,'lrrrr')
    for prefix,key in [('Background','background'),('Evaluation','evaluation')]:
        for suffix,field in [('Alphabets','alphabets'),('Classes','classes'),('Images','images')]:macro(prefix+suffix,audit[key][field])
    for prefix,key in [('Train','meta-train'),('Val','meta-val'),('Test','meta-test')]:
        for suffix,field in [('Classes','classes'),('Raw','raw_images'),('Unique','unique_images')]:macro(prefix+suffix,splits[key][field])
    reduction=100*(rows['siamese_1shot_seed2026']['episode_sd']-rows['siamese_3shot_seed2026']['episode_sd'])/rows['siamese_1shot_seed2026']['episode_sd']
    number('SiameseSDReduction',reduction,2,key='derived: (S1_SD-S3_SD)/S1_SD*100',unit='%')
    for shot,tag in [(1,'One'),(3,'Three')]:
        full=rows[f'maml_{shot}shot_seed2026'];first=rows[f'fomaml_{shot}shot_seed2026']
        number('FOTime'+tag,100*(1-first['train_wall_seconds']/full['train_wall_seconds']),2,key='derived: 1-FOtime/Mtime',unit='%')
    sdrows=[]
    for r in final['seed_reference']:
        sdrows.append([r['shot'],r['n_seeds'],f"{r['accuracy_mean']*100:.4f}",f"{r['across_seed_sd']*100:.4f}"])
    table('seeds.tex','Shot & 训练种子数 & 平均Acc/\% & 跨种子SD/百分点',sdrows,'rrrr')
    clips=[]
    for name in ['maml_1shot_seed2026','maml_3shot_seed2026','fomaml_1shot_seed2026','fomaml_3shot_seed2026']:
        state=read(RESULTS/'metrics'/name/'summary.json')
        clips.append([IDS[name],state['gradient_clipped_updates'],f"{state['max_preclip_grad_norm']:.4f}"])
    table('clips.tex','编号 & 超过阈值10的更新次数 & 最大裁剪前梯度范数',clips,'lrr')
    # 固定 episode_0000 的最前错误，分类名称与误判编号直接追溯到保存的预测。
    episodes=read(RESULTS/'episodes/meta-test_paired.json')
    errors=[]
    for name in ['protonet_1shot_seed2026','siamese_1shot_seed2026']:
        result=read(RESULTS/'final'/f'{name}.json');pred=result['predictions'][0]
        bad=[i for i,p in enumerate(pred) if p!=i//15]
        for index in bad[:3]:
            truth=index//15;guess=pred[index]
            trueclass=episodes[0]['classes'][truth]['class_id'].split('/')[1:]
            predclass=episodes[0]['classes'][guess]['class_id'].split('/')[1:]
            errors.append(dict(model=IDS[name],episode=0,query=index,true_label=truth,predicted_label=guess,
                true_class='/'.join(trueclass),predicted_class='/'.join(predclass),
                source_id=episodes[0]['classes'][truth]['query'][index%15]['id']))
    write_json=REPORT/'numeric_audit.json'
    write_json.write_text(json.dumps(dict(source_sha256=digests,display_policy=dict(accuracy_percent=4,ci_percent=4,sd_percentage_points=4,time_seconds=2,memory_mib=2,latency_ms=3,abstract_percent=2),
        numeric_ledger=ledger,fixed_error_records=errors,original_values_unmodified=True),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (generated/'numbers.tex').write_text('\n'.join(macros)+'\n',encoding='utf-8')
    appendix=ROOT/'src/task07_fewshot/appendix_core.py'
    spans={n.name:(n.lineno,n.end_lineno) for n in ast.parse(appendix.read_text(encoding='utf-8')).body if isinstance(n,ast.FunctionDef)}
    for label,function in [('split','split_alphabets'),('sampling','paired_episode'),('maml','maml_adapt'),('proto','proto_logits')]:
        start,end=spans[function]
        (generated/f'appendix_{label}.tex').write_text(
            r'\lstinputlisting[style=corepython,firstline='+str(start)+',lastline='+str(end)+r']{../../src/task07_fewshot/appendix_core.py}'+'\n',encoding='utf-8')
    for p in sources:assert sha(p)==digests[str(p.relative_to(ROOT))]
    shutil.copyfile(REPORT/'template.tex',REPORT/'main.tex')
    print('Generated report from verified records; original experiment JSON/weights unchanged.')

if __name__=='__main__':main()
