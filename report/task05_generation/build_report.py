"""Read frozen evidence, generate numeric TeX and report figures; never train."""
import json,hashlib,py_compile,shutil
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np

ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
RESULT=ROOT/'results/task05_generation';FIG=HERE/'figures';TABLE=HERE/'tables'
SOURCES={};TABLES={};MACROS={};FIGURES={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):
    p=Path(p);SOURCES[str(p.relative_to(ROOT))]=sha(p);return json.loads(p.read_text(encoding='utf8'))
def macro(name,value):MACROS[name]=str(value)
def table(name,cols,headers,rows):
    assert len(headers)==len(cols) and all(len(row)==len(headers) for row in rows),name
    TABLES[name]={'headers':headers,'rows':rows}
    tex='\\begin{tabular}{'+cols+'}\n\\toprule\n'+' & '.join(headers)+r'\\\midrule'+'\n'
    for i,row in enumerate(rows):
        tex+=' & '.join(map(str,row))+r'\\'+'\n'
        if name in ('training','diversity','mode') and i==2:tex+='\\midrule\n'
    tex+='\\bottomrule\n\\end{tabular}\n'
    (TABLE/f'{name}.tex').write_text(tex,encoding='utf8')
def copyfig(name,source):
    source=Path(source);shutil.copyfile(source,FIG/name);FIGURES[name]={'source':str(source.relative_to(ROOT)),'sha256':sha(source)}
def canvas(name,items,columns=3):
    rows=(len(items)+columns-1)//columns
    size=(8,4) if name=='filters.png' else (3.2*columns,3.3*rows)
    fig,axes=plt.subplots(rows,columns,figsize=size,squeeze=False,layout='constrained')
    fig.get_layout_engine().set(h_pad=.16,w_pad=.08)
    for ax,(label,p) in zip(axes.flat,items):
        with Image.open(p) as im:im.load();ax.imshow(im)
        ax.set_title(label,fontsize=12 if name=='filters.png' else 11,pad=16 if name=='filters.png' else 12);ax.axis('off')
        FIGURES[str(p.relative_to(ROOT))]={'sha256':sha(p)}
    for ax in list(axes.flat)[len(items):]:ax.axis('off')
    fig.savefig(FIG/name,dpi=230);plt.close(fig)
def main():
    FIG.mkdir(exist_ok=True);TABLE.mkdir(exist_ok=True)
    c=load(RESULT/'metrics/classifier_eval.json');split=load(RESULT/'audit/mnist_split.json')
    assets=load(RESULT/'audit/style_asset_status.json');core=load(RESULT/'metrics/stage34_results.json')
    load(RESULT/'audit/resource_audit.json');load(RESULT/'smoke/suite_results.json')
    for relative in ['tests/test_task05.py','runs/task05_stage56_tests.log']:
        SOURCES[relative]=sha(ROOT/relative)
    res=load(RESULT/'stage05/results.json');styles=load(RESULT/'stage06/results.json')
    protocol=load(RESULT/'audit/stage56_protocol.json');load(RESULT/'audit/stage34_protocol.json')
    assert all(sha(p)==h for p,h in protocol['original_files_sha256'].items())
    assert sha(c['checkpoint'])==c['checkpoint_sha256']
    groups={**{k:res['baselines'][v] for k,v in [('V','Vanilla_GAN'),('DB','DCGAN_base'),('CB','cGAN_base')]},
            **{k:res['diagnostics'][v]['evaluation'] for k,v in [('DF','dcgan_diag_fix'),('CF','cgan_diag_fix')]}}
    for code,r in groups.items():load(RESULT/f"stage05/{r['group']}/{r['alias']}/metrics.json")
    for name,r in styles.items():
        load(RESULT/f'formal/style/{name}/results.json');assert r['steps']==500
    macro('TrainCount',len(split['train']));macro('ValCount',len(split['validation']));macro('TestCount',c['test_samples'])
    macro('ClassifierAcc',f"{100*c['test_accuracy']:.2f}\\%")
    macro('ClassifierVal',f"{100*c['internal_validation_accuracy']:.2f}\\%")
    macro('ClassifierEpoch',c['best_epoch']);macro('ClassifierSeconds',f"{c['training']['seconds']:.2f}")
    macro('BlackBase',groups['DB']['near_black_count_image_mean_lt_0_01']);macro('BlackFix',groups['DF']['near_black_count_image_mean_lt_0_01'])
    macro('EntropyFix',f"{groups['DF']['prediction_entropy_nats']:.4f}")
    for code in ('CB','CF'):
        macro(code+'Acc',f"{100*groups[code]['conditional_accuracy']:.2f}\\%")
        macro(code+'Distance',f"{groups[code]['mean_within_group_feature_distance']:.4f}")
        macro(code+'Repeat',f"{100*groups[code]['mean_within_group_near_duplicate_pair_fraction']:.2f}\\%")
    macro('StyleSeconds',f"{sum(r['seconds'] for r in styles.values()):.2f}")
    macro('StylePeak',f"{max(r['memory']['allocated_mib'] for r in styles.values()):.2f}")
    table('classifier','crrrr',['数字','Precision','Recall','F1','样本数/张'],[[str(i),*[f"{c['classification_report'][str(i)][k]:.4f}" for k in ('precision','recall','f1-score')],str(int(c['classification_report'][str(i)]['support']))] for i in range(10)])
    architectures=[]
    for code,name,kind in [('V','vanilla','MLP'),('DB','dcgan','卷积'),('CB','cgan','条件卷积')]:
        r=core['gan'][name];architectures.append([code,kind,str(r['g_parameters']),str(r['d_parameters'])])
    table('architecture','llrr',['编号','结构','G参数量','D参数量'],architectures)
    for name,codes in [('baseline',['V','DB','CB']),('diagnostic',['DF','CF'])]:
        rows=[]
        for code in codes:
            r=groups[code];acc='--' if r['conditional_accuracy'] is None else f"{100*r['conditional_accuracy']:.2f}\\%"
            rows.append([code,f"{r['pixel_mean']:.6f}",f"{r['mean_within_image_variance']:.6f}",str(r['near_black_count_image_mean_lt_0_01']),f"{max(0,r['prediction_entropy_nats']):.4f}",acc])
        table(name,'lrrrrr',['编号','像素均值','单图方差','近黑/张','熵/nat','条件Acc'],rows)
    rows=[]
    for code,r in groups.items():
        vals=list(r['per_class'].values());nonempty=[v for v in vals if v['samples']]
        exact=np.mean([v['exact_duplicate_fraction_8bit'] for v in nonempty])
        rows.append([code,f"{r['mean_within_group_feature_distance']:.4f}",f"{100*r['mean_within_group_near_duplicate_pair_fraction']:.2f}\\%",f"{100*exact:.2f}\\%"])
    table('diversity','lrrr',['编号','同组特征距离','近重复配对比例','8-bit精确重复率'],rows)
    rows=[]
    for code,r in groups.items():rows.append([code,f"{r['discriminator_fake_train_mean']:.8f}",f"{r['discriminator_fake_eval_mean']:.6f}",f"{abs(r['discriminator_fake_train_mean']-r['discriminator_fake_eval_mean']):.6f}"])
    table('mode','lrrr',['编号','D train均值','D eval均值','绝对差'],rows)
    rows=[]
    for code,name in [('V','vanilla'),('DB','dcgan'),('CB','cgan'),('DF','dcgan_diag_fix'),('CF','cgan_diag_fix')]:
        r=core['gan'][name] if code in ('V','DB','CB') else res['diagnostics'][name]['training']
        v=r['history'][-1];rows.append([code,str(len(r['history'])),str(r['steps']),f"{v['d_loss']:.7f}",f"{v['g_loss']:.4f}",f"{r['seconds']:.2f}",f"{r['memory']['allocated_mib']:.1f}/{r['memory']['reserved_mib']:.1f}"])
    table('training','lrrrrrr',['编号','轮数','各更新步数',r'$L_D$',r'$L_G$','耗时/s','A/R MiB'],rows)
    for kind in ('full','layers'):
        rows=[]
        for name,r in styles.items():
            if (kind=='full') != ('_full_' in name):continue
            v=r['history'][-1];pair='齿轮' if name.startswith('gear') else '动物'
            layer='全层' if '_full_' in name else ('浅层' if name.endswith('shallow') else '深层')
            beta=f"{r['config']['style_weight']:.0f}"
            rows.append([pair,layer,beta,f"{v['content']:.4f}",f"{v['style']:.7f}",f"{v['tv']:.4f}",f"{r['seconds']:.2f}"])
        table('style_'+kind,'lllrrrr',['素材','组合',r'$\beta$',r'$L_c$',r'$L_s$',r'$L_{TV}$','耗时/s'],rows)
    with plt.rc_context({'font.size':12}):
        fig,axes=plt.subplots(3,2,figsize=(9,8),layout='constrained')
        for row,name in enumerate(('vanilla','dcgan','cgan')):
            h=core['gan'][name]['history'];epochs=[v['epoch'] for v in h]
            for key in ('d_loss','g_loss'):axes[row,0].plot(epochs,[v[key] for v in h],label=key)
            for key,label in [('real_d_train_mean','real / D train'),('fake_d_train_mean','fake / D train'),('fake_g_d_eval_mean','fake / G, D eval')]:axes[row,1].plot(epochs,[v[key] for v in h],label=label)
            for col in (0,1):axes[row,col].set(title=name,xlabel='Epoch',ylabel='Loss' if col==0 else 'Mean probability');axes[row,col].legend(fontsize=10);axes[row,col].grid(alpha=.2)
            if row==2:axes[row,1].legend(fontsize=10,loc='upper right',bbox_to_anchor=(1,.90))
        fig.savefig(FIG/'training.png',dpi=230);plt.close(fig)
    for pair in ('gear','animal'):
        canvas(f'{pair}_layer.png',[(label,RESULT/f'formal/style/{folder}/result.png') for label,folder in [('Shallow',f'{pair}_shallow'),('Full',f'{pair}_full_beta100000'),('Deep',f'{pair}_deep')]])
        middle=RESULT/f'formal/style/{pair}_full_beta100000'
        items=[('Content',middle/'content.png'),('Synthetic style',middle/'style.png')]+[(r'$\beta=10^{'+str(exponent)+'}$',RESULT/f'formal/style/{pair}_full_beta{10.**exponent:g}/result.png') for exponent in (4,5,6)]
        fig,axes=plt.subplots(1,5,figsize=(10,3),layout='constrained')
        for ax,(label,p) in zip(axes,items):
            with Image.open(p) as im:im.load();ax.imshow(im)
            ax.axis('off');ax.set_title(label,fontsize=12)
            FIGURES[str(p.relative_to(ROOT))]={'sha256':sha(p)}
        fig.savefig(FIG/f'{pair}_weight.png',dpi=260);plt.close(fig)
    canvas('baseline_grids.png',[(code,RESULT/f"stage05/baselines/{groups[code]['alias']}/fixed_noise.png") for code in ('V','DB','CB')])
    canvas('diagnostic_grids.png',[(code,RESULT/f"stage05/{groups[code]['group']}/{groups[code]['alias']}/fixed_noise.png") for code in ('DB','DF','CB','CF')],2)
    canvas('latent.png',[(code,RESULT/f"stage05/{groups[code]['group']}/{groups[code]['alias']}/interpolation.png") for code in ('DF','CB','CF')])
    canvas('nearest.png',[(code,RESULT/f"stage05/{groups[code]['group']}/{groups[code]['alias']}/nearest_train.png") for code in ('DF','CB','CF')])
    canvas('filters.png',[(code+' / '+label,RESULT/f"stage05/{groups[code]['group']}/{groups[code]['alias']}/{filename}.png") for code in ('DB','DF') for label,filename in [('kernels','discriminator_kernels'),('response','discriminator_features')]],2)
    middle=RESULT/'formal/style/animal_full_beta100000'
    canvas('vgg_features.png',[(source+' / '+layer,middle/(f'features_{layer}.png' if source=='generated' else f'{source}_features_{layer}.png')) for layer in ('relu1_1','relu4_2') for source in ('content','style','generated')],3)
    fig,axes=plt.subplots(2,2,figsize=(9,5.5),layout='constrained')
    for row,pair in enumerate(('gear','animal')):
        for beta in (1e4,1e5,1e6):
            h=styles[f'{pair}_full_beta{beta:g}']['history']
            for col,key in enumerate(('content','style')):axes[row,col].plot([v['step'] for v in h],[v[key] if col==0 else max(v[key],1e-12) for v in h],label=r'$\beta=10^{'+str(int(np.log10(beta)))+'}$')
        for col,key in enumerate(('content','style')):
            ax=axes[row,col];ax.set(title=pair+' / raw '+key,xlabel='Adam update',ylabel='Loss' if col==0 else 'Loss (log)',yscale='linear' if col==0 else 'log')
            ax.legend(fontsize=10,loc='lower center',bbox_to_anchor=(.5,1.005),ncol=3,frameon=False,handlelength=1.1,columnspacing=.7)
            ax.set_title(pair+' / raw '+key,pad=30);ax.grid(alpha=.2)
            ax.tick_params(labelsize=12);ax.title.set_fontsize(13);ax.xaxis.label.set_fontsize(12);ax.yaxis.label.set_fontsize(12)
    fig.savefig(FIG/'style_curves.png',dpi=230);plt.close(fig)
    (HERE/'numbers.tex').write_text('\n'.join('\\newcommand{\\'+name+'}{'+value+'}' for name,value in MACROS.items())+'\n',encoding='utf8')
    codefiles=['models/dcgan.py','models/conditional.py','checks.py','style/losses.py','train_gan.py']
    for name in codefiles:
        p=ROOT/'src/task05_generation'/name;py_compile.compile(str(p),doraise=True);SOURCES[str(p.relative_to(ROOT))]=sha(p)
    (HERE/'report_provenance.json').write_text(json.dumps({'sources':SOURCES,'tables':TABLES,'macros':MACROS,'figures':FIGURES,'generated_figure_hashes':{p.name:sha(p) for p in FIG.glob('*.png')},'appendix_files':codefiles,'original_baseline_hashes_verified':True},ensure_ascii=False,indent=2),encoding='utf8')
    print('GENERATED',len(TABLES),'tables;',len(MACROS),'numeric macros;',len(SOURCES),'source hashes')

if __name__=='__main__':main()
