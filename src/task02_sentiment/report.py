"""Generate the Chinese report exclusively from frozen stage 1-5 artifacts."""
from pathlib import Path
import csv,json,hashlib,shutil
from .audit import ROOT,save
from .freeze import FINAL,load_manifest,sha

REPORT=ROOT/'report/task02_sentiment'
ALIASES={'sst2_bert':'S-B128','sst2_gpt2':'S-G128','imdb_bert':'I-B256','imdb_gpt2':'I-G256',
 'imdb_bert_512':'I-B512','imdb_gpt2_512':'I-G512','imdb_bert_headtail256':'I-BHT','imdb_gpt2_headtail256':'I-GHT',
 'sst2_tfidf_lr':'S-TF','imdb_tfidf_lr':'I-TF','sst2_gpt2_mean128':'S-Gmean','imdb_gpt2_mean256':'I-Gmean',
 'sst2_bert_64':'S-B64','sst2_gpt2_64':'S-G64'}

def main():
    manifest=load_manifest();entries=manifest['entries'];parts=[];paragraphs=[];tables=[];sources={}
    def read(path):
        path=Path(path);sources[path.relative_to(ROOT).as_posix()]=sha(path)
        return json.loads(path.read_text(encoding='utf8'))
    metrics={e['id']:read(FINAL/e['id']/'metrics.json') for e in entries}
    audit={d:read(ROOT/f'results/task02_sentiment/audit/{d}_summary.json') for d in ['sst2','imdb']}
    histories={n:read(ROOT/f'results/task02_sentiment/metrics/{n}.json') for n in ALIASES if '_tfidf' not in n}
    benchmark=read(FINAL/'benchmark.json');strata=read(FINAL/'imdb_length_strata.json')
    def add(text):parts.append(text)
    def para(text):
        paragraphs.append(text);add(r'\begin{samepage}'+text+r'\par\end{samepage}'+'\n')
    def page():add(r'\FloatBarrier\clearpage')
    def section(title):page();add(r'\section{'+title+'}')
    def sub(title):add(r'\Needspace{6\baselineskip}\subsection{'+title+'}')
    def table(caption,heads,rows,spec=None,size=r'\small',spacing=5.5):
        spec=spec or ('l'+'r'*(len(heads)-1))
        body='\n'.join(' & '.join(map(str,row))+r' \\' for row in rows)
        text=r'\begin{table}[H]\centering'+size+r'\setlength{\tabcolsep}{'+str(spacing)+'pt}'+ '\n'+r'\caption{'+caption+'}\n'+r'\begin{tabular}{'+spec+r'}\toprule'+'\n'+' & '.join(heads)+r'\\\midrule'+'\n'+body+'\n'+r'\bottomrule\end{tabular}\end{table}'
        tables.append({'caption':caption,'rows':rows});add(text)
    selected_figures=[]
    def figure(files,caption,height='.29'):
        selected_figures.extend(files)
        cols=2 if len(files)>1 else 1;width='.48' if cols==2 else '.98'
        images=[]
        for i,file in enumerate(files):
            images.append(r'\begin{minipage}[t]{'+width+r'\textwidth}\centering\includegraphics[width=\linewidth,height='+height+r'\textheight,keepaspectratio]{figures/'+file+r'}\end{minipage}')
            if cols==2 and i%2==1 and i+1<len(files):images.append(r'\par\vspace{8pt}')
            elif cols==2 and i%2==0:images.append(r'\hfill')
        add(r'\begin{figure}[H]\centering'+'\n'.join(images)+r'\caption{'+caption+r'}\end{figure}')
    add(r'''\documentclass[UTF8,a4paper,11pt,fontset=fandol]{ctexart}
\usepackage[margin=2.25cm]{geometry}
\usepackage{graphicx,booktabs,amsmath,float,caption,needspace,array,tocloft,xcolor,fvextra}
\usepackage[section]{placeins}
\usepackage[hidelinks]{hyperref}
\pagestyle{plain}\raggedbottom
\widowpenalty=10000\clubpenalty=10000\displaywidowpenalty=10000
\linespread{1.18}\setlength{\parindent}{2em}\setlength{\parskip}{3pt}
\setlength{\emergencystretch}{2em}\renewcommand{\arraystretch}{1.15}
\setlength{\intextsep}{8pt}\captionsetup{font=small,labelsep=quad,skip=5pt}
\setlength{\cftsecnumwidth}{2em}\setlength{\cftsubsecnumwidth}{3em}
\setcounter{tocdepth}{1}
\newcommand{\macroF}{\mbox{\textsf{Macro-F1}}}
\title{人工智能课程设计：任务二情感分类\\\large BERT与GPT-2的短句、长影评对照及工程分析}
\author{2452983 谷俐}\date{}
\begin{document}\maketitle
\begin{abstract}
''')
    values=[metrics[n] for n in ['sst2_bert','sst2_gpt2','imdb_bert_512','imdb_gpt2_512']]
    add('在英文SST-2与IMDB语料上，完成数据审计、固定内部划分、双Tokenizer长度核验、4组核心微调与8组补充实验。仅依据内部验证集'+r'\macroF{}'+'冻结检查点和代表方案，再对10个模型统一进行最终评价。SST-2的BERT/GPT-2代表方案Accuracy分别为'+f"{values[0]['accuracy']*100:.2f}\\%、{values[1]['accuracy']*100:.2f}\\%，"+r'\macroF{}分别为'+f"{values[0]['macro_f1']:.4f}、{values[1]['macro_f1']:.4f}；IMDB两模型512-token方案Accuracy分别为{values[2]['accuracy']*100:.2f}\\%、{values[3]['accuracy']*100:.2f}\\%，"+r'\macroF{}分别为'+f"{values[2]['macro_f1']:.4f}、{values[3]['macro_f1']:.4f}。"+'IMDB保留更多上下文或保留结尾均优于256-token开头方案；短句任务的64/128长度差异很小。记录32组GPU与4组CPU推理基准，并用固定错例、PCA、词遮挡和注意力图分析行为。所有结论限定于固定划分、单随机种子；词遮挡可能引入分布扰动，注意力不等于因果归因。')
    add(r'\end{abstract}\begingroup\small\setlength{\parskip}{0pt}\tableofcontents\endgroup')

    section('任务背景、数据审计与评价边界')
    para(r'本任务以英文情感二分类为对象，标签0为负面、1为正面。SST-2以短句及短语为主，IMDB以较长影评为主。重点不是只给出最高分，而是建立数据隔离、模型对照、长度消融和可解释性检查的完整证据链。两数据集规模和文本粒度不同，不将其Accuracy直接用于判断哪一任务更容易。')
    table('原始数据与用途。SST-2官方test无标签，不计算本地指标。',['数据集/文件','原始数量','用途'],[
        ['SST-2 train',67349,'内部开发'],['SST-2 dev',872,'最终有标签评价'],['SST-2 test',1821,'仅导出预测'],
        ['IMDB train pos/neg',25000,'内部开发'],['IMDB test pos/neg',25000,'最终有标签评价'],['IMDB train unsup',50000,'排除监督训练']],spec='lrl')
    para(r'原始文件只读；加工数据保留稳定样本ID、原文、清洗文本、标签、原始/清洗哈希与清洗版本\texttt{sentiment-clean-v1}。SST-2仅去首尾空白；IMDB解析HTML标签、解码实体并归一化空白，不删除否定词和标点。字段和路径信息不拼入模型输入，尤其不使用IMDB文件名中的评分。')
    table('开发侧去重与隔离；固定最终评价集保留原始记录。',['数据集','重复剔除','冲突隔离','最终集重叠剔除','内部训练','内部验证'],[
        ['SST-2',366,10,0,60275,6698],['IMDB',98,0,123,22301,2478]],spec='lccccc',spacing=6.5)
    para(r'SST-2训练/验证的负面与正面数量分别为26,678/33,597和2,965/3,733；IMDB分别为11,102/11,199和1,234/1,244。冲突标签先隔离，不多数投票改标签。清洗后精确重复组在内部训练/验证间无交叉，开发/最终评价哈希交集为0。')
    para(r'另以固定种子抽取每数据集500个查询，进行字符5-gram近重复检索并标记包含关系。SST-2得到993条候选配对记录，IMDB为9条；候选可能含双向记录、正常短语复用及哈希碰撞，未自动删除。这是抽样审计，不能证明不存在所有近重复。')
    para(r'内部验证集用于检查点、长度与池化选择。SST-2官方dev（872条）和IMDB官方test（25,000条）只在方案冻结后统一评价。SST-2官方test的1,821条无标签样本仅导出index/prediction文件。最终分数出现后不再反向调参或更换代表方案。')

    section('Tokenizer长度核验与8GB显存适配')
    para(r'使用实际\texttt{google-bert/bert-base-uncased}与\texttt{openai-community/gpt2}分词器。长度按清洗文本、不截断、\texttt{add\_special\_tokens=True}统计；GPT-2不额外追加EOS。空白分词数不能代替子词token数。表中统计均取内部训练侧，未以最终集长度反向决定预算。')
    lengths={}
    rows=[]
    for d,k in [('sst2','bert-base-uncased'),('sst2','gpt2'),('imdb','bert-base-uncased'),('imdb','gpt2')]:
        r=read(ROOT/f'results/task02_sentiment/audit/{d}_{k}_lengths.json')['train'];lengths[(d,k)]=r
        rows.append([d.upper(),'BERT' if 'bert' in k else 'GPT-2',f"{r['mean']:.2f}",*[f'{n:g}' for n in r['p50_p90_p95_p99']],r['max']])
    table('内部训练集实际token长度分布，计入库提供的特殊token。',['数据','分词器','均值','P50','P90','P95','P99','最大'],rows,spec='llrrrrrr')
    rows=[]
    for (d,k),r in lengths.items():
        for limit,b in r['budgets'].items():rows.append([d.upper(),'BERT' if 'bert' in k else 'GPT-2',limit,f"{b['over_limit_fraction']*100:.4f}",f"{b['discarded_token_fraction']*100:.4f}"])
    table('不同预算的超限样本比例及被舍弃token比例。',['数据','分词器','预算','超限/\%','舍弃token/\%'],rows,spec='llrrr')
    para(r'SST-2以128作为核心预算，64作效率对照；IMDB以256构建核心矩阵，再对照512和固定256的首尾拼接。GPT-2的因果掩码保持不变；显式复用EOS为pad，采用右侧动态padding，并以attention mask判断有效位置，避免把有效EOS误当作padding。')
    para(r'运行环境为Python 3.10.8、PyTorch 2.12.0+cu126、Transformers 5.20.2、RTX 4060 Laptop GPU，设备可用总显存记录为8,187.5 MiB。阶段二通过18组前反向探测与池化/padding/重载检查。初次FP16出现非有限梯度，失败日志保留；确认本机支持BF16后采用BF16，不据此声称所有FP16设置不可用。')
    para(r'内存单位统一为MiB，\mbox{1 MiB = $2^{20}$ 字节}。allocated是CUDA分配器分配量，reserved是缓存保留量，二者都不是板卡总占用。WDDM环境下曾记录到reserved超过标称物理容量的数值，正文保留原记录并披露，不将其当作可长期稳定占用的物理显存。')

    section('分类方法、训练协议与核心结果')
    para(r'BERT采用标准pooled输出分类头；GPT-2采用最后有效token分类头，并以mask加权mean pooling作消融。二者均微调整个预训练网络，分类头新初始化。四组核心和八组补充实验均从原始预训练权重加载，不继承冒烟或其他正式实验的训练权重。模型背景见文献[1--2]。')
    add(r'''\begin{samepage}\[
 h_{\mathrm{last}}=H_{t^*},\quad t^*=\max\{t:m_t=1\},\qquad
 h_{\mathrm{mean}}=\frac{\sum_t m_t H_t}{\sum_t m_t}.
\]\end{samepage}''')
    para(r'两种池化均排除padding；mean pooling仅改变分类表示，不把GPT-2变成双向编码器。测试覆盖单样本/批量一致性、增加padding后的输出一致性、因果掩码、保存重载、全空mask拒绝与不完整累积批次的梯度归一化。')
    table('预先固定的训练设置；学习率未执行候选搜索。',['项目','BERT','GPT-2'],[
        ['训练轮数','3','3'],['初始学习率',r'$2\times10^{-5}$',r'$1\times10^{-5}$'],['warmup比例','0.1','0.1'],
        ['矩阵参数weight decay','0.01','0.01'],['有效batch','16','16'],['梯度裁剪范数','1.0','1.0']],spec='lcc')
    rows=[]
    for n in ['sst2_bert','sst2_gpt2','imdb_bert','imdb_gpt2']:
        r=histories[n];v=r['best_validation'];rows.append([ALIASES[n],r['best_epoch'],f"{v['accuracy']:.4f}",f"{v['macro_f1']:.5f}",f"{r['seconds']/60:.1f}"])
    table('四组核心实验：仅内部验证集结果。S/I表示SST-2/IMDB，B/G表示BERT/GPT-2。',['方案','最佳轮','验证Acc','验证\macroF','记录分钟'],rows)
    para(r'优化采用AdamW、10\%线性warmup及线性衰减，种子固定2026；每轮以FP32验证，严格改善验证\macroF{}时保存检查点。核心实验中BERT在两数据集上验证结果均较高，但模型预训练配方和tokenizer不同，不能把全部差异归因于双向/因果注意力。')
    para(r'训练提速将微批4/累积4调整为微批16/累积1，并使用SDPA和融合AdamW，减少主机同步。有效batch保持16，但微批和内核变化可改变dropout与数值轨迹。S-B128第1轮使用早期设置，后续恢复时采用加速设置，不能直接拿其总耗时比较模型速度。')

    section('独立补充实验与内部验证分析')
    rows=[]
    import yaml
    cfg=yaml.safe_load((ROOT/'configs/task02_sentiment/ablations.yaml').read_text())
    for e in cfg['experiments']:
        n=e['id'];r=histories[n];v=r['best_validation'];b=histories[e['baseline']]['best_validation']['macro_f1']
        rows.append([ALIASES[n],f"{v['accuracy']:.4f}",f"{v['macro_f1']:.5f}",f"{v['macro_f1']-b:+.5f}",r['best_epoch'],f"{r['seconds']/60:.1f}"])
    table('8组独立消融。差值为相应核心方案的验证Macro-F1绝对差；未作显著性检验。',['方案','验证Acc','验证\macroF',r'$\Delta F_1$','最佳轮','分钟'],rows)
    para(r'I-BHT/I-GHT是在256-token固定预算下拼接开头与结尾；BERT保留CLS/SEP和两端各127个正文token，GPT-2保留两端各128个token，不插入额外分隔符。短于预算的输入不变。该操作改变可见上下文，不等于增加可处理总长度。')
    para(r'IMDB两模型在512预算下的内部验证\macroF{}均高于256核心方案；首尾拼接也优于仅保留开头。这支持“部分评价线索位于较后位置”的解释，但不证明每个长影评都依赖结尾，也不构成多随机种子上的统计显著性结论。')
    para(r'S-Gmean相对S-G128下降，I-Gmean只有较小提升，因而mean pooling没有跨数据集的一致优势。S-B64与S-B128差异很小；\mbox{S-G64}与\mbox{S-G128}的最佳检查点均为第3轮，记录的验证Accuracy与\macroF{}相同。最终冻结时保留128核心方案作为短句代表，不在看到最终分数后重选。')
    para(r'I-G512采用微批8、累积2保持有效batch16。第2轮曾因电脑关机中断，按用户说明删除该未完成区间的过程损失，从已完成的第1轮检查点重跑；随后启用梯度检查点，验证微批改为4。第1轮和重跑后的完整结果保留。关机区间不能作为训练性能退化证据。')
    para(r'记录分钟包括训练、验证及检查点I/O，不包括最初分词和模型加载，也不包括已丢弃的未完成训练及关机停机时间。I-G512存在设置切换，其85.6分钟只能描述该次有效运行记录，不应与未切换实验混排为纯架构效率结论。完整显存及时间记录见附录C。')

    section('冻结方案后的最终评价')
    para(r'在读取最终分数前，保存模型清单、所选轮次、验证选择依据、检查点/Tokenizer SHA-256及加工语料哈希。代表方案冻结为S-B128、S-G128、I-B512、I-G512；IMDB两组256核心和两组首尾拼接256为预先保留的效率对照。')
    rows=[]
    for e in entries:
        r=metrics[e['id']];rows.append([ALIASES[e['id']],r['n'],f"{r['accuracy']:.4f}",f"{r['macro_f1']:.4f}",'代表' if e['representative'] else '对照'])
    table('10个冻结模型的最终评价。S-TF/I-TF为TF-IDF＋Logistic Regression。',['方案','样本数','Accuracy','\macroF','定位'],rows,spec='lrrrl')
    para(r'TF-IDF基线仅拟合内部训练集：uni/bigram、最大100,000特征、min\_df=2、sublinear TF；逻辑回归固定C=1、liblinear、最多1,000次迭代、种子2026。它是预先固定的低成本参考，不是经调参的最强传统方法。')
    rows=[]
    for n in ['sst2_bert','sst2_gpt2','imdb_bert_512','imdb_gpt2_512']:
        for c in ['0','1']:
            r=metrics[n]['per_class'][c];rows.append([ALIASES[n],c,f"{r['precision']:.4f}",f"{r['recall']:.4f}",f"{r['f1-score']:.4f}",int(r['support'])])
    table('四个代表方案的逐类最终指标。负面0、正面1。',['方案','类别','Precision','Recall','F1','样本数'],rows)

    page();sub('混淆结构与结果解释')
    figure([n+'_confusion.png' for n in ['sst2_bert','sst2_gpt2','imdb_bert_512','imdb_gpt2_512']],
           '四个冻结代表方案的最终混淆矩阵。左上/右上为SST-2 BERT/GPT-2，左下/右下为IMDB BERT/GPT-2；行是真实类别，列是预测类别。各矩阵用各自色阶，颜色不可跨数据集直接比较。',height='.225')
    para(r'最终评价使用FP32、SDPA和微批4，每个冻结模型完成后缓存逐样本标签、正类概率、token长度与截断标记，并以哈希保护已完成预测。SST-2无标签test仅为两个代表模型导出1,821行预测，不报告本地准确率。全部最终评价结果只用于描述冻结方案，不再参与选模。')
    para(r'四个代表方案的最终结果与内部验证结果存在差距，例如S-B128内部验证\macroF{}为0.95285，最终为0.9220。这说明内部验证选择不能消除数据划分和语料粒度差异。本文不将内部验证较高分数替换为最终结果，也不因为最终分数改变模型配置。')
    para(r'IMDB的512方案最终优于对应256开头方案，首尾拼接256也取得接近512的结果。这与内部验证中的方向一致，但“接近”仅指本次指标差距；是否满足实际应用的质量要求，还需要结合统一推理基准与错误成本判断。')

    page();sub('长文本分桶与截断效应')
    figure(['imdb_length_accuracy.png'],'IMDB最终集按各模型tokenizer长度分桶的Accuracy，纵轴缩放至0.80--0.97。模型间分词不同，同名区间不一定含完全相同样本；数值比较应优先在同一模型族内进行。',height='.32')
    rows=[]
    for n in ['imdb_bert','imdb_bert_headtail256','imdb_bert_512','imdb_gpt2','imdb_gpt2_headtail256','imdb_gpt2_512']:
        a=strata[n]['threshold256_truncatedFalse'];b=strata[n]['threshold256_truncatedTrue']
        rows.append([ALIASES[n],a['n'],f"{a['accuracy']:.4f}",b['n'],f"{b['accuracy']:.4f}"])
    table('固定256阈值分组。512方案的“长组”并不表示都被512截断。',['方案',r'$L\le256$数量','Acc',r'$L>256$数量','Acc'],rows)
    para(r'在BERT分词下，超过256的10,027条影评，开头256准确率为0.8923，首尾256为0.9270，开头512为0.9337；GPT-2对应9,602条的结果为0.8829、0.9231、0.9313。改进主要体现在长组，但分组间还包含内容难度差异，不能把全部差距都归因于截断。')
    para(r'即使预算为512，BERT仍有3,086条、GPT-2仍有2,913条超过预算；两代表方案在这些样本上的Accuracy分别约为0.9089和0.9104。更长上下文或分块聚合可作后续研究，本次未运行，不补造结果。')

    section('统一推理基准与质量效率权衡')
    para(r'另行测得36组基准：32组GPU测量（8个神经方案×FP32/BF16×batch 1/16）和4组CPU基线测量。输入静态padding至各方案标注长度；预热10次，CUDA Event计时30次。GPU前向不含分词、磁盘或传输。吞吐由平均批次时间换算，不是batch 1中位延迟的倒数。')
    rows=[]
    for n in ['sst2_bert','sst2_gpt2','imdb_bert','imdb_bert_headtail256','imdb_bert_512','imdb_gpt2','imdb_gpt2_headtail256','imdb_gpt2_512']:
        a=next(r for r in benchmark if r['id']==n and r['precision']=='fp32' and r['batch']==1)
        b=next(r for r in benchmark if r['id']==n and r['precision']=='bf16' and r['batch']==16)
        rows.append([ALIASES[n],a['length'],f"{a['gpu_median_ms']:.2f}",f"{b['gpu_samples_per_second']:.1f}",f"{b['e2e_median_ms']:.2f}"])
    table('工程摘要：FP32单条GPU延迟与BF16批量吞吐，不能视为同一设置的互逆量。',['方案','长度','FP32 b1/ms','BF16 b16/条每秒','端到端b16/ms'],rows)
    para(r'端到端计时采用同步墙钟，包含分词、截断/padding、H2D、前向、softmax和概率D2H，共10次，不含磁盘。CPU基线单独预热3次、计时20次，不填GPU数值。完整精度/批量组合与P95见附录A。')
    para(r'在IMDB的BF16、batch 16设置下，BERT首尾256与512吞吐分别为287.6、125.3条/秒，最终Accuracy分别0.9382、0.9401；GPT-2对应165.0、75.0条/秒，Accuracy为0.9357、0.9374。这体现了上下文预算与吞吐的权衡；冻结代表仍为512，不根据该最终对照重新选提交模型。')
    para(r'BF16并非所有条件下都更快。S-B128的batch 1 GPU中位延迟在本次记录中从FP32的9.18 ms变为BF16的14.65 ms，而batch 16吞吐从209.3提高到522.1条/秒。小批量启动开销、动态系统状态和计时波动均可能影响结果，本文不将一次基准推广成普遍规律。')
    para(r'某些独立端到端重复的中位数略低于另一轮GPU重复的中位数，不能据此推导负的分词/传输开销。两列来自独立采样，受到温度、调度和时钟波动影响；正式测得的原数值保留，不通过相减制造组件时间。')

    section('固定错例与可解释性分析')
    para(r'先按稳定ID字典序排列两代表模型错误的并集，再展示最早12条；解释图固定选每模型最早一条正确与最早一条错误样本。规则在解释生成前固定，不按解释强弱挑样。SST-2错误并集为103条，IMDB为2,131条；这是并集数量，不是两个模型错误数之和。')
    paired=read(FINAL/'sst2_paired_errors.json');case=paired['examples'][0]
    add(r'\begin{quote}\small '+case['text']+r'\end{quote}')
    para(r'上述SST-2样本（dev第102号，标签1）含肯定描述与but后的疏离表达。BERT预测1、GPT-2预测0，正类概率分别约0.9635和0.0845。它显示相同句子在两模型间可能存在不同的语境权衡；不能仅凭转折词出现，就认定错误必由转折处理造成。')
    paired=read(FINAL/'imdb_paired_errors.json');case=paired['examples'][0]
    para(r'IMDB首个错误并集样本为负面影评\texttt{10005\_2.txt}。\mbox{BERT 512} 误判正面，概率约0.6624；\mbox{GPT-2 512} 判负面，正类概率约0.0224。文本较多叙述电影情节，同时含“dark and very slow”等评价。两模型token长度为191/192，均未截断，故本例不能归咎于长度上限。')
    case_rows=[]
    for dataset,model_names in [('sst2',['sst2_bert','sst2_gpt2']),('imdb',['imdb_bert_512','imdb_gpt2_512'])]:
        cases=read(FINAL/f'{dataset}_paired_errors.json')['examples'][:2]
        for case in cases:
            identifier=case['id'].split(':')[-1] if dataset=='sst2' else case['id'].split('/')[-1]
            identifier=identifier.replace('_',r'\_')
            a,b=[case['models'][name] for name in model_names]
            case_rows.append([dataset.upper(),identifier,str(case['label']),a['pred_label'],f"{float(a['positive_probability']):.4f}",b['pred_label'],f"{float(b['positive_probability']):.4f}"])
    add(r'\begin{table}[H]\centering\small\setlength{\tabcolsep}{5pt}\caption*{固定顺序错例对照：各数据集错误并集按ID字典序的前2条。B/G为BERT/GPT-2，$p_+$为正类概率；IMDB使用冻结512代表。}\begin{tabular}{llccrcr}\toprule 数据 & 样本ID & 真值 & B预测 & B $p_+$ & G预测 & G $p_+$\\\midrule'+'\n'+'\n'.join(' & '.join(row)+r'\\' for row in case_rows)+r'\bottomrule\end{tabular}\end{table}')
    para(r'否定词、转折连词只作为检索线索；反讽、情绪混合和结尾反转需要结合原文人工判读。本文不自动将所有含not或but的错例归入已证实机制，也不将单个案例推广到所有影评。详细样本、概率与筛选标记保留于paired\_errors文件。')
    table('固定错例观察与可支持的分析边界。',['现象','证据','边界'],[
        ['短句转折','SST-2第102号两模型分歧','不能证明but的因果作用'],['情节与评价混合','IMDB未截断案例分歧','不能全部归因为截断'],['长影评信息丢失','固定长度分组结果','长度与内容难度相关'],['反讽/结尾反转','可人工核查候选','未统计独立类别准确率']],spec='lll')

    page();sub('分类头输入特征的二维投影')
    figure([n+'_pca.png' for n in ['sst2_bert','sst2_gpt2','imdb_bert_512','imdb_gpt2_512']],
           '分类头输入的PCA。上排SST-2 BERT/GPT-2，下排IMDB BERT/GPT-2。每模型固定种子抽取最多2,000条最终样本；橙/蓝分别对应正/负类。投影仅描述已冻结模型。',height='.225')
    rows=[]
    for n in ['sst2_bert','sst2_gpt2','imdb_bert_512','imdb_gpt2_512']:
        r=read(FINAL/n/'pca_metadata.json')['explained_variance_ratio'];rows.append([ALIASES[n],f'{r[0]*100:.2f}',f'{r[1]*100:.2f}',f'{sum(r)*100:.2f}'])
    table('PCA解释方差比例，单位\%。',['方案','PC1','PC2','合计'],rows)
    para(r'分类微调后的表示在第一主成分方向具有较强变化，但方差解释率不等于分类正确率。图中分离或重叠只反映二维投影；不能据此证明高维空间可分/不可分，也不能把最终集投影作为新的选模依据。BERT与GPT-2的表示来源不同，不直接比较主成分坐标数值。')

    page();sub('按词遮挡的局部敏感性')
    figure(['sst2_bert_occlusion_1.png'],
           'BERT固定首个SST-2错例（第112号）的词遮挡。横轴为原正类概率减去删除该词后的正类概率；它是正类概率敏感性，不是预测类别的通用贡献。GPT-2第102号的原图另存于完整素材目录。',height='.30')
    para(r'遮挡按空白词/词组跨度进行，删除整个跨度后重新分词，避免只删一个子词却把残余片段当作完整词。每条最多选24个在可见输入内均匀分布的跨度。未测试的词不能解释为不重要，词间交互也未单独估计。')
    para(r'BERT固定首错例为SST-2第112号：删除inept后正类概率变化约$-0.963$，删除ridiculous约$-0.675$。这说明原输入中的这些负面词对该样本的正类概率有强敏感性，但该句真实标签为正面，提示词面情绪与整体语境可能冲突。它不是完整的因果解释。')
    para(r'GPT-2固定首错例为第102号：删除but后正类概率变化约$-0.909$。删除操作同时改变句法、位置及上下文，不能将此数值直接称作“but造成错误的概率”。长文本删除词还可能让原本在截断边界外的token进入输入，这一额外变化同样限制归因。')
    para(r'IMDB固定BERT错例中，删除character.、and、a等跨度也产生较大变化；这说明局部遮挡对语序和上下文可能敏感，不应只挑看起来符合情感常识的词展示。本文保留按规则生成的原图与JSON，未依据最终解释重新训练。')

    page();sub('注意力分布与因果掩码')
    figure(['sst2_gpt2_attention_1.png'],
           'GPT-2固定首错例（第102号）的末层平均头注意力。该句19个token均展示，未重新归一化。标签下划线表示BPE空白标记；BERT对应原图另存于完整素材目录。',height='.56')
    para(r'横轴是key位置，纵轴是query位置。GPT-2图中的未来位置受因果掩码限制；这一结构性约束由工程测试进一步核验：改变后续token时，前面位置的表示应保持一致。mean pooling不改变该掩码。')
    para(r'原始GPT-2素材中的BPE空白标记在此图以标签下划线显示，属于可读性处理，不改变token位置或权重。注意力强度表示特定层和头平均后的分配，既不能代替词遮挡敏感性，也不能证明某词对预测有因果贡献。不同图的序列长度或采样方式不同时，不能仅凭颜色深浅比较模型优劣。')
    para(r'最终评价后的解释分析只用于审视已冻结模型。注意力、投影或单个错例都不能触发模型更换；如将观察转化为新假设，应在新的开发流程和独立评价协议下另行验证。')

    section('局限、总结与交付')
    para(r'本研究仅使用固定划分和种子2026，未运行多种子置信区间或显著性检验。补充实验分别改变长度、上下文保留或池化，但不同tokenizer、训练数值路径及预训练配方仍可能混杂，不能把小幅差异表述为统计显著优势。')
    para(r'IMDB的长度对照支持保留更多上下文或结尾信息；SST-2的64与128差异很小。最终代表方案的四项Accuracy为92.20\%、91.40\%、94.01\%、93.74\%，对应\macroF{}为0.9220、0.9139、0.9401、0.9374。传统基线提供可解释的成本参考，不能因为它较低就忽略其CPU延迟与部署优势。')
    para(r'后续可在不复用本次最终集调参的前提下，研究多种子稳定性、分块长文本聚合、经训练侧确定的长度分桶和更系统的反讽标注。本文未执行这些实验，相关效果保持未知。词遮挡的分布扰动、PCA投影损失和注意力非因果边界均应在答辩中保留。')
    table('交付文件职责。原始数据、模型权重与运行恢复状态默认不上传Git。',['内容','相对路径'],[
        ['训练/评价/分析源码',r'\path{src/task02_sentiment/}'],['实验配置',r'\path{configs/task02_sentiment/}'],
        ['审计与各阶段指标',r'\path{results/task02_sentiment/}'],['冻结清单与最终预测',r'\path{results/task02_sentiment/final/}'],
        ['本地模型和日志',r'\path{runs/task02_sentiment/}'],['报告源码与编译产物',r'\path{report/task02_sentiment/}']],spec='ll')
    para(r'报告生成只读取已有记录，生成表格和精选图引用，不重新评价最终集。重新执行最终评价入口会校验冻结清单并复用已完成结果；不能通过重复选分或改动预测来优化报告。数值来源、分页检查和文件哈希另保存在报告自检记录中。')
    page()
    add(r'''\subsection*{参考文献}
\begin{enumerate}\small
\item Jacob Devlin, Ming-Wei Chang, Kenton Lee, and Kristina Toutanova. 2019. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. In \textit{Proceedings of NAACL-HLT 2019, Volume 1 (Long and Short Papers)}, pp.\ 4171--4186. Minneapolis, Minnesota: Association for Computational Linguistics. DOI: \href{https://doi.org/10.18653/v1/N19-1423}{10.18653/v1/N19-1423}.
\item Alec Radford, Jeffrey Wu, Rewon Child, David Luan, Dario Amodei, and Ilya Sutskever. 2019. \textit{Language Models are Unsupervised Multitask Learners}. Technical report. San Francisco, California: OpenAI. \href{https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf}{原始技术报告}。
\item Richard Socher, Alex Perelygin, Jean Wu, Jason Chuang, Christopher D. Manning, Andrew Ng, and Christopher Potts. 2013. Recursive Deep Models for Semantic Compositionality Over a Sentiment Treebank. In \textit{Proceedings of EMNLP 2013}, pp.\ 1631--1642. Seattle, Washington: Association for Computational Linguistics. \href{https://aclanthology.org/D13-1170/}{ACL Anthology: D13-1170}.
\item Andrew L. Maas, Raymond E. Daly, Peter T. Pham, Dan Huang, Andrew Y. Ng, and Christopher Potts. 2011. Learning Word Vectors for Sentiment Analysis. In \textit{Proceedings of the 49th Annual Meeting of the Association for Computational Linguistics: Human Language Technologies}, pp.\ 142--150. Portland, Oregon: Association for Computational Linguistics. \href{https://aclanthology.org/P11-1015/}{ACL Anthology: P11-1015}.
\end{enumerate}
\subsection*{本地实验证据（与经典文献分列）}
\begin{itemize}\small
\item 阶段一数据审计与固定划分：\path{results/task02_sentiment/audit/}。
\item 阶段三/四训练、验证和显存记录：\path{results/task02_sentiment/metrics/}。
\item 冻结清单、最终预测、逐类指标、基准与解释：\path{results/task02_sentiment/final/}。
\item 报告数值来源与自检：\path{report_provenance.json}、\path{report_checks.json}。
\end{itemize}''')

    page();add(r'\appendix\section{完整推理基准}')
    para(r'模型简称沿用正文。F32/B16分别为FP32/BF16；b为批量。GPU中位和P95是纯前向批次延迟，吞吐使用平均GPU批次耗时换算。端到端列为另一轮独立重复的中位数，不能逐行相减推断分词开销。原始计时说明与设备信息见benchmark.json。')
    neural=[r for r in benchmark if 'gpu_median_ms' in r]
    def bench_rows(rs):return [[ALIASES[r['id']],r['length'],'F32' if r['precision']=='fp32' else 'B16',r['batch'],f"{r['gpu_median_ms']:.2f}",f"{r['gpu_p95_ms']:.2f}",f"{r['gpu_samples_per_second']:.1f}",f"{r['e2e_median_ms']:.2f}"] for r in rs]
    table('GPU基准前16组。延迟单位ms，吞吐单位条/秒。',['方案','L','精度','b','中位','P95','吞吐','端到端'],bench_rows(neural[:16]),spec='lrlrrrrr')
    para(r'静态长度保证相同方案的各精度/批量测量具有明确输入形状；它不是训练时的动态padding开销。各方案原生长度不同，跨长度比较代表实际部署方案的质量效率权衡，不是固定计算量的纯架构速度排名。')
    page();sub('基准续表与CPU参考')
    table('GPU基准后16组，单位与前表一致。',['方案','L','精度','b','中位','P95','吞吐','端到端'],bench_rows(neural[16:]),spec='lcccrrrr',spacing=7)
    rows=[[ALIASES[r['id']],r['batch'],f"{r['e2e_median_ms']:.2f}",f"{r['samples_per_second']:.1f}"] for r in benchmark if r.get('device')=='cpu']
    table('CPU基线4组：TF-IDF转换及逻辑回归概率输出，未使用GPU。',['方案','b','中位/ms','吞吐/条每秒'],rows)
    para(r'GPU计时每组预热10次、重复30次；端到端重复10次。CPU预热3次、重复20次。固定测量次数不等于充分的性能统计；笔记本功耗、温度与系统调度变化仍会影响重复性。')

    page();add(r'\section{全部最终模型的逐类指标}')
    rows=[]
    for e in entries:
        for c in ['0','1']:
            r=metrics[e['id']]['per_class'][c];rows.append([ALIASES[e['id']],c,f"{r['precision']:.4f}",f"{r['recall']:.4f}",f"{r['f1-score']:.4f}",int(r['support'])])
    table('全部10模型的逐类指标，0为负面、1为正面。',['方案','类别','Precision','Recall','F1','样本数'],rows)
    para(r'SST-2最终评价的负/正样本数为428/444，IMDB为12,500/12,500。此处每一行均来自冻结评价metrics.json，不是不同模型或轮次的逐类最优值拼接。')

    page();add(r'\section{完整训练记录与工程口径}')
    rows=[]
    for n,r in histories.items():
        rows.append([ALIASES[n],r['best_epoch'],f"{r['best_validation']['macro_f1']:.5f}",f"{r['seconds']/60:.1f}",f"{r['peak_allocated_mib']:.1f}",f"{r['peak_reserved_mib']:.1f}"])
    table('12组完整训练：内部验证选模，显存单位MiB。',['方案','最佳轮','验证\macroF','分钟','allocated','reserved'],rows)
    para(r'本表是实际运行记录，不对设置切换进行“理想化”修正。S-B128包含早期微批4/累积4与后续微批16/累积1；I-G512包含关机后恢复、微批8/累积2及后续开启梯度检查点，验证微批改为4。两者均不宜作为无混杂的总训练速度对照。')
    para(r'关机导致中断的第2轮未完成损失记录已按用户要求删除，恢复后的完整轮次记录仍有效。关机停机和丢弃的未完成训练没有计入这里的有效记录分钟，不能把它们解释成模型计算变慢。reserved为缓存分配器统计，不是nvidia-smi板卡总用量；超过物理容量的记录保留为运行边界信息。')
    para(r'完整历史包含每轮训练损失、内部验证Accuracy/Macro-F1及逐类指标；原始配置与实际runtime配置分别保存。每个best目录对应其验证最优轮，不复用冒烟权重，也不根据最终集结果覆盖检查点。')
    add(r'\end{document}')
    REPORT.mkdir(parents=True,exist_ok=True);(REPORT/'figures').mkdir(exist_ok=True)
    for file in set(selected_figures):shutil.copy2(ROOT/'results/task02_sentiment/figures/final'/file,REPORT/'figures'/file)
    from .report_figures import redraw
    redraw()
    (REPORT/'main.tex').write_text('\n'.join(parts)+'\n',encoding='utf8')
    save(REPORT/'report_provenance.json',{'sources':sources,'frozen_manifest_sha256':sha(FINAL/'frozen_manifest.json'),
        'paragraphs':paragraphs,'tables':tables,'selected_figures':sorted(set(selected_figures)),
        'final_models':{e['id']:metrics[e['id']] for e in entries},
        'report_figures':'redrawn from cached metrics/features/explanations; fixed GPT2 attention re-extracted; originals unchanged'})
    print('Report generated; final evaluation was not rerun.',len(paragraphs),'protected paragraphs;',len(set(selected_figures)),'selected images')
if __name__=='__main__':main()
