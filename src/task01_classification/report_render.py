"""从单一LaTeX模板和真实实验记录生成报告，避免串联文本替换。"""
from pathlib import Path
import json,shutil
import yaml
from .train import ROOT
from .presentation import ORDER,IDS,NAMES

def main():
    report=ROOT/'report/task01_classification'; result=ROOT/'results/task01_classification'; metrics=result/'metrics'
    rows={r['experiment']:r for r in json.loads((metrics/'comparison.json').read_text())}
    selected=json.loads((metrics/'selection.json').read_text())['selected_by_validation']
    if selected!='convnext_improved': raise ValueError('本模板的误差分析对应C11；代表方案改变时须重新审校。')
    paths=yaml.safe_load((ROOT/'configs/paths.local.yaml').read_text(encoding='utf-8'))
    source=Path(paths['legacy_parts_root'])/'train'
    counts=[sum(p.is_file() and p.suffix.lower() in {'.jpg','.jpeg','.png','.bmp'} for p in (source/str(c)).iterdir()) for c in range(14)]
    if counts!=[10,30,20,10,20,30,30,10,30,20,30,20,10,20] or sum(counts)!=290: raise ValueError('数据数量与已审校协议不一致')
    detail=json.loads((metrics/f'{selected}_classification.json').read_text())
    if sum(detail[str(c)]['support'] for c in range(14))!=360: raise ValueError('逐类测试数量不一致')
    if rows[selected]['best_epoch']!=6 or abs(detail['accuracy']-rows[selected]['test_accuracy'])>1e-12 or abs(detail['macro avg']['f1-score']-rows[selected]['test_macro_f1'])>1e-12:
        raise ValueError('代表检查点或逐类指标与已审校口径不一致')
    def lines(items): return '\n'.join(' & '.join(items(r))+r' \\' for r in ORDER)
    main_rows=lines(lambda k:[IDS[k],r'\mbox{'+NAMES[k]+'}',f"{rows[k]['validation_macro_f1']:.4f}",f"{rows[k]['test_accuracy']:.4f}",f"{rows[k]['test_macro_f1']:.4f}",f"{rows[k]['seconds']/60:.1f}"])
    ablation='\n'.join(f"{IDS[k]} & {int(rows[k]['augment'])} & {int(rows[k]['weighted'])} & {rows[k]['test_accuracy']:.4f} & {rows[k]['test_macro_f1']:.4f}"+r' \\' for k in ORDER[:4])
    bench=[]
    for k in ORDER:
        b1=json.loads((metrics/f'benchmark_{k}_b1_fp32.json').read_text()); b16=json.loads((metrics/f'benchmark_{k}_b16_fp32.json').read_text())
        bench.append(f"{IDS[k]} & "+r'\mbox{'+NAMES[k]+'}'+f" & {b1['median_batch_ms']:.2f} & {b1['p95_batch_ms']:.2f} & {b16['images_per_second']:.1f}"+r' \\')
    perclass='\n'.join(f"{c} & {detail[str(c)]['precision']:.3f} & {detail[str(c)]['recall']:.3f} & {detail[str(c)]['f1-score']:.3f} & {int(detail[str(c)]['support'])}"+r' \\' for c in range(14))
    effects=json.loads((metrics/'ablation_effects.json').read_text())
    substitutions={'COUNTS_A':' & '.join(map(str,counts[:7])),'COUNTS_B':' & '.join(map(str,counts[7:])),'RESULT_ROWS':main_rows,'ABLATION_ROWS':ablation,'BENCHMARK_ROWS':'\n'.join(bench),'PERCLASS_ROWS':perclass,'A_EFFECT':f"{effects['augmentation_main_effect']:+.4f}",'W_EFFECT':f"{effects['weighting_main_effect']:+.4f}",'INTERACTION':f"{effects['interaction']:+.4f}",'PAD_DELTA':f"{rows['resnet_padding']['test_macro_f1']-rows['resnet_improved']['test_macro_f1']:+.4f}"}
    for prefix,key in [('SELECT',selected),('SWIN','swin_t_pilot'),('PAD','resnet_padding')]:
        substitutions[prefix+'_ACC']=f"{rows[key]['test_accuracy']:.4f}"; substitutions[prefix+'_F1']=f"{rows[key]['test_macro_f1']:.4f}"; substitutions[prefix+'_VAL']=f"{rows[key]['validation_macro_f1']:.4f}"
    figure_meta=json.loads((result/'figures/figure_metadata.json').read_text())
    substitutions['PCA_TOTAL']=f"{100*sum(figure_meta['pca_explained_variance_ratio']):.1f}"
    text=(report/'template.tex').read_text(encoding='utf-8')
    for key,value in substitutions.items(): text=text.replace('@'+key+'@',value)
    import re
    if re.search(r'@[A-Z_]+@',text): raise ValueError('报告包含未替换占位符')
    # 模板中每个独立正文行是一段；显式结束并保护，避免单换行被TeX合并。
    protected=[]; in_code=False; in_math=False
    for line in text.splitlines():
        if line.startswith(r'\begin{Verbatim}'): in_code=True
        if line.strip()==r'\[': in_math=True
        prose=bool(line) and not line.startswith(('\\','%','@')) and '&' not in line and not in_code and not in_math
        protected.append(r'\begin{samepage}'+line+r'\par\end{samepage}' if prose else line)
        if line.startswith(r'\end{Verbatim}'): in_code=False
        if line.strip()==r'\]': in_math=False
    text='\n'.join(protected)+'\n'
    text=text.replace(r'\begin{table}[H]',r'\begin{table}[!htbp]')
    text=text.replace(r'\end{table}',r'\end{table}\FloatBarrier')
    (report/'main.tex').write_text(text,encoding='utf-8')
    shutil.copy2(ROOT/'src/task01_classification/appendix_core.py',report/'appendix_core.py')
    for p in (result/'figures').glob('*.png'): shutil.copy2(p,report/'figures'/p.name)
    print('Report rendered from verified records; class counts sum to 290.')

if __name__=='__main__': main()
