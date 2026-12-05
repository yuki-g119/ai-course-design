"""Build the report from frozen evidence only; never imports training or answer readers."""
import json,hashlib,py_compile,re,ast
from pathlib import Path
from collections import Counter
import pandas as pd

ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
R=ROOT/'results/task06_forecasting'
sources={}
def read(path):
    path=Path(path);sources[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    return json.loads(path.read_text(encoding='utf8'))
def esc(value):
    text=str(value)
    return ''.join({'_':r'\_','%':r'\%','&':r'\&','#':r'\#','\\':r'\textbackslash{}','{':r'\{','}':r'\}'}.get(c,c) for c in text)
def num(x,d=4):return f'{x:.{d}f}'
out=[]
def add(s):out.append(s)
def para(s):
    # Guard Python's accidental \t interpretation in prose macro names.
    s=s.replace('\texttt',r'\texttt').replace('\times',r'\times').replace('\rfloor',r'\rfloor')
    add(r'\para{'+s+'}')
def section(s):add(r'\clearpage\section{'+s+'}')
def sub(s):add(r'\subsection{'+s+'}')
def table(caption,headers,rows,align=None,size=r'\small'):
    align=align or 'l'+'r'*(len(headers)-1)
    add(r'\begin{table}[H]\centering'+size+r'\setlength{\tabcolsep}{4pt}\caption{'+caption+r'}\begin{tabular}{'+align+r'}\toprule')
    if caption.startswith('测试MAE的调参收益分布'):
        out[-1]=out[-1].replace(r'\begin{tabular}',r'\label{tab:tuning-benefit}\begin{tabular}',1)
    add(' & '.join(headers)+r'\\\midrule')
    for row in rows:add(' & '.join(str(c) for c in row)+r'\\')
    add(r'\bottomrule\end{tabular}\end{table}\FloatBarrier')
def fig(file,caption,height='.39'):
    add(r'\begin{figure}[H]\centering\includegraphics[width=\linewidth,height='+height+r'\textheight,keepaspectratio]{figures/'+file+r'}\caption{'+caption+r'}\end{figure}\FloatBarrier')

audit=read(R/'audit/data_audit.json');env=read(R/'audit/environment.json')
splits={key:read(R/f'splits/{key}.json') for key in audit}
monthly=read(R/'monthly/evaluation_summary.json');mf=read(R/'monthly/frozen_manifest.json')
selection=read(R/'electricity/selection.json');future=read(R/'electricity/future_manifest.json');blind=read(R/'electricity/blind_results.json')
mv=read(R/'monthly/verification.json');ev=read(R/'electricity/final_verification.json')
tuning={(d,n):read(R/f'tuning/monthly/{d}/{n}/result.json') for d in splits if d!='electricity' for n in ['LSTM','NBEATS','NHITS','DLinear','Autoformer','Informer']}
baselines={(d,n):read(ROOT/f'runs/task06_forecasting/monthly/baseline/{d}/{n}/result.json') for d,n in tuning}
states=Counter(t['state'] for study in tuning.values() for t in study['trials'])
assert states=={'COMPLETE':50,'PRUNED':40} and len(tuning)==18
best_end=sum(r['best_step']==300 for r in baselines.values());assert best_end==4
for path in ['STAGE01_RESULTS.md','MONTHLY_STAGE02_RESULTS.md','ELECTRICITY_STAGE03_RESULTS.md']:
    text=(HERE/path).read_text(encoding='utf8');assert text.strip();sources[str((HERE/path).relative_to(ROOT))]=hashlib.sha256((HERE/path).read_bytes()).hexdigest()

add(r'''% Generated from frozen records by build_report.py; do not edit numerical tables manually.
\documentclass[UTF8,a4paper,11pt,fontset=fandol]{ctexart}
\usepackage[margin=2.25cm]{geometry}
\usepackage{graphicx,booktabs,amsmath,float,caption,needspace,listings,xcolor,array,tocloft}
\usepackage[section]{placeins}
\usepackage[hidelinks]{hyperref}
\setmonofont{DejaVuSansMono.ttf}[Path=fonts/,BoldFont=DejaVuSansMono-Bold.ttf,ItalicFont=DejaVuSansMono-Oblique.ttf,BoldItalicFont=DejaVuSansMono-BoldOblique.ttf,Ligatures=NoCommon]
\widowpenalty=10000 \clubpenalty=10000 \displaywidowpenalty=10000
\linespread{1.16}\raggedbottom\pagestyle{plain}
\setlength{\parskip}{3pt}\setlength{\parindent}{2em}
\setlength{\emergencystretch}{3em}
\renewcommand{\arraystretch}{1.16}
\captionsetup{font=small,labelsep=quad,skip=5pt}
\setlength{\intextsep}{8pt}\setlength{\textfloatsep}{9pt}
\setcounter{tocdepth}{1}
\setlength{\cftsecnumwidth}{2.0em}\setlength{\cftbeforesecskip}{5pt}
\renewcommand{\cftsecfont}{\small}\renewcommand{\cftsecpagefont}{\small}
\newcommand{\para}[1]{\begin{samepage}#1\par\end{samepage}}
\let\oldsection\section\renewcommand{\section}{\FloatBarrier\Needspace{7\baselineskip}\oldsection}
\let\oldsubsection\subsection\renewcommand{\subsection}{\FloatBarrier\Needspace{6\baselineskip}\oldsubsection}
\lstdefinestyle{core}{language=Python,basicstyle=\ttfamily\footnotesize,
keywordstyle=\bfseries\color{blue!45!black},commentstyle=\color{gray!80!black},stringstyle=\color{green!30!black},
backgroundcolor=\color{gray!5},frame=single,rulecolor=\color{gray!40},framerule=.3pt,framesep=4pt,
numbers=left,numberstyle=\tiny,numbersep=6pt,xleftmargin=1.8em,xrightmargin=.5em,
columns=flexible,keepspaces=true,showstringspaces=false,breaklines=true,breakatwhitespace=true,
breakindent=1em,numberblanklines=false,
mathescape=false,texcl=false,upquote=true,tabsize=4}
\title{人工智能课程设计：时间序列预测\\月度多模型对比与小时用电量冻结盲测}
\author{2452983 谷俐}\date{}
\begin{document}\maketitle
\begin{abstract}
\para{围绕三个月度序列与小时用电量开展时间序列预测。通过原始数据只读审计、训练前缀缩放与顺序划分，分别建立滚动起点和固定起点递推协议。月度实验完成18组固定基线及18个小预算Optuna研究，共90个trial，其中18个复用已有基线、72个新增尝试，50个完成、40个剪枝。调参在滚动协议8/18组、固定协议6/18组改善测试MAE，表明内部验证收益不保证测试泛化。小时实验以历史双协议MAE等权选定Informer，在模型及未来4416小时预测封存后单次读取独立答案，得到MAE为1469.5802、RMSE为1879.7207、sMAPE为11.6137\%。结果揭示短期精度、长期递推稳定性与季节负荷适配的差异；单种子、小预算和外部协变量缺失限制了结论。}
\end{abstract}
\begingroup\setlength{\parskip}{0pt}\tableofcontents\endgroup
''')
section('任务背景与整体实验架构')
para('子任务6.1在AirPassengers、课程提供的美国销售序列和工业指数上比较六种神经网络及朴素基线；子任务6.2在历史小时负荷上进行回测、冻结和未来外推。研究重点是在可复核的时间边界下比较实际工程方案，保留不利结果，而非把深度模型或调参过程预设为更优。')
para('实验分三阶段推进：环境隔离与Smoke Test确认数据、接口和保存重载；月度固定预算对比后开展小预算搜索；小时历史回测后冻结全部预测，最后执行单次独立计分。第一阶段的2步接口探测与5步最小训练仅是工程验证，不并入正式成绩或模型排名。')
sub('运行环境与实现口径')
table('落盘环境版本；新增时序依赖位于独立环境。',['项目','记录'],[[esc(k),esc(env['packages'][k])] for k in ['torch','numpy','pandas','neuralforecast','optuna','pytorch-lightning','statsmodels']],align='ll')
para('运行于Windows、Python 3.10.8与RTX 4060 Laptop GPU。独立时序环境入口见第7节命令，复用既有GPU运行库，不覆盖原环境。正式训练调用NeuralForecast真实模型类的原生窗口字典forward，使用自定义PyTorch训练器；不能将其表述为NeuralForecast.fit默认训练配方或论文结果复现。')
table('课程名称与实际调用类名；歧义名称保留候选映射。',['课程名称','实际类名','说明'],[['LSTM','LSTM','循环模型'],['NEATS','NBEATS','按课程名称作候选映射'],['NHiTS','NHITS','大小写规范化'],['Dlinear','DLinear','线性分解模型'],['AutoFormer','Autoformer','类名大小写规范化'],['Informer','Informer','稀疏注意力'],['TimeNet','TimesNet','候选对应，不声明算法同义']],align='lll')
section('数据审计、缺口处理与防泄漏划分')
labels={'air_passengers':'AirPassengers','industrial_sales':'销售序列','industrial_index':'工业指数','electricity':'小时用电量'}
table('四份原始CSV的只读审计。时间范围按原始时间戳；缺口含排除的起始小时。',['序列','原始行数','开始','结束','缺口'],[[labels[k],v['rows'],v['start'][:10],v['end'][:10],v['missing_count']] for k,v in audit.items()],align='lrllr')
para('四份CSV均通过升序、重复时间戳、空值、非有限值和非正值检查。课程文件“美国工业销售数据集.csv”的字段\texttt{S4248SM144NCEN}实际为美国啤酒、葡萄酒和蒸馏酒非耐用品批发销售序列，不能泛称全美工业销售总量；工业指数使用\texttt{INDPRO}。小时CSV未注明物理单位，图表以原CSV单位表示。')
table('月度顺序切分；内部验证仅从开发前缀末端取出。',['序列','开发/测试','内部训练/验证','开发末月','测试首月'],[[labels[k],f"{s['development_n']}/{s['test_n']}",f"{s['internal_train_n']}/{s['internal_validation_n']}",s['development_last'][:7],s['test_first'][:7]] for k,s in splits.items() if k!='electricity'],align='lllll')
para('月度开发长度为$\lfloor0.8N\rfloor$，不随机打乱；缩放与训练窗口标签均止于对应训练前缀。内部验证选择配置与检查点后，按冻结步数在完整开发集重新初始化训练，测试段不参与任何月度选择。')
sub('小时缺口与两套数量口径')
para('原始小时记录52571条，其80\%切分为42056/10515条。先固定原始切分时间，再补齐内部网格，得到开发42065小时、回测10518小时；内部训练41897小时、验证168小时。分界为2009年2月16日18:00，不按补齐后的总行数重新取80\%。')
para('完整理论历史区间有52584小时，缺失13小时。其中2004年5月1日00:00不回填，可用网格从01:00开始，共52583小时；内部12个缺口仅使用此前已发生值前向填充并保留observed标记。训练损失与计分排除填补标签；不赋时区，不将春秋缺口直接归因为夏令时，也不跨边界插值。')
fig('electricity/historical_overview.png','盲测前历史范围与缺口总览。曲线为日均值，红线为13个缺口；阴影区分历史选模回测与未来区间。','.18')
para('独立答案覆盖2010年5月1日00:00至10月31日23:00。第一阶段已核验其时间覆盖与数值有效性，未用于训练、调参或误差计分，因此不能声称此前从未接触文件。第三阶段选模与外推不读取答案；全部模型、配置与预测封存后才单次读取计分，之后仅从真值快照复算与制图。')
sub('缺失时间戳逐项核对')
gaps=read(R/'audit/time_gaps.json')
table('小时13个缺口的完整清单；缺失记录本身没有原始CSV行号。',['缺失时间','处理','前一原始行','后一原始行'],[[r['timestamp'],'排除起始' if r['kind']=='leading' else '历史前向填充',r['previous_csv_line'] or '--',r['next_csv_line'] or '--'] for r in gaps if r['dataset']=='electricity'],align='llrr')
para('表中CSV表头计为第1行。内部缺口只复制此前最近记录，不读取下一条记录的目标数值；相邻原始行号仅用于审计定位，不构成插值依据。观察标记在窗口构造、训练损失和指标复算中持续保留。')
section('模型实现、窗口设置与评价协议')
sub('训练配置与可解释的比较对象')
para('月度固定基线回看24个月、预测12个月，训练300步，每25步计算内部验证MAE，随机训练窗口批量64；AdamW初始学习率$10^{-3}$、权重衰减0、梯度裁剪1。LSTM为单层编码器，NBEATS和NHITS使用小型三栈结构，Autoformer和Informer使用单层编码/解码及64维隐藏表征；DLinear使用7点移动平均。比较对象是这些明确预算下的实际配置，不是各模型无限调优后的能力上界。')
para('小时模型回看168小时、预测24小时，最多1000步、每100步内部验证；AdamW学习率$10^{-3}$、权重衰减$10^{-4}$、梯度裁剪1。Informer与TimesNet采用32维隐藏表征和单层结构，传入小时、星期、月份的六列正余弦日历特征；DLinear为25点移动平均的单变量模型。缺口mask虽传入字典，但这三个原生forward不消费该字段，不能声称模型显式使用缺口指示器。')
sub('滚动起点与固定起点')
para('月度滚动预测$h=12$，起点逐月前进，权重冻结但允许使用起点前已发生的真实值；三个序列分别有18、54、239个完整窗口，池化216、648、2868个origin--target配对。重叠目标会重复计数。固定起点从开发末端出发，以12步分块递推覆盖29/65/250步，后续只接入预测，不是直接输出完整尾段的独立预测头。')
para('小时滚动以24小时步进，仅保留完整24步窗口，覆盖10512个配对；固定起点以24步分块递推覆盖全部10518小时，末块裁剪。两者分别有10509和10515个原始观测标签可计分。历史留出段用于代表模型选择，必须称为选模回测；未来独立答案才构成本阶段最终盲测。')
sub('原尺度指标与季节缩放')
para('对相应协议中的有效配对集合$\mathcal I$，令$e_i=\hat y_i-y_i$，所有指标先反归一化再计算。')
add(r'''\begin{samepage}
\begin{align}
\mathrm{MAE}&=\frac{1}{|\mathcal I|}\sum_{i\in\mathcal I}|e_i|,&
\mathrm{RMSE}&=\sqrt{\frac{1}{|\mathcal I|}\sum_{i\in\mathcal I}e_i^2},\\
\mathrm{sMAPE}&=\frac{100\%}{|\mathcal I|}\sum_{i\in\mathcal I}\frac{2|e_i|}{\max(|y_i|+|\hat y_i|,10^{-8})},&
\mathrm{MASE}&=\frac{\mathrm{MAE}}{s_m}.
\end{align}
\end{samepage}''')
para('季节缩放$s_m$为训练前缀中$|y_t-y_{t-m}|$的均值，月度$m=12$、小时$m=168$；小时仅使用两端均为原始观测的配对。月度测试用完整开发前缀，小时历史回测用开发前缀，最终盲测用完整历史前缀。不同阶段分母会变化；MASE大于1不等于必然输给同一未来区间的季节Naive，其分母是训练侧差分尺度。')
section('子任务6.1：月度对比与小预算优化')
para('正式基线18组完成后，才启动18个Optuna study。每study最多5个trial、墙钟上限180秒，每trial上限60秒，按25步检查预算。trial 0显式复用已测基线，其余最多4个新尝试。TPE搜索回看12/24、学习率对数范围$[10^{-4},3\times10^{-3}]$、非DLinear隐藏维32/64，MedianPruner前2个trial不剪枝、100步warmup。超时记为PRUNED并另记原因，不伪造原生TIMEOUT状态。')
para(f'实际完成{len(tuning)}个study、{sum(states.values())}个trial：18个复用基线，72个新增尝试；COMPLETE为{states["COMPLETE"]}、PRUNED为{states["PRUNED"]}。基线纳入候选集合使最佳内部验证不劣于基线，不能把这一设计保证作为泛化提升证据。全部基线与调优检查点冻结后，才统一计算最终测试成绩。')
para('以下B为固定基线，T为冻结调优版本，N为统计基线。每个数据集分别列出双协议，单位沿原始序列；sMAPE以百分数表示。月度固定基线训练窗口数为68、213、953。表中全矩阵结果均保留，不因测试退化回退配置。')
fig('monthly/industrial_sales_optuna.png','销售序列的累计最佳内部验证MAE；trial 0复用已有基线，平段可能来自未改善或剪枝。','.30')
names=['LSTM','NBEATS','NHITS','DLinear','Autoformer','Informer']
for dataset in ['air_passengers','industrial_sales','industrial_index']:
    add(r'\clearpage');sub(labels[dataset]+'：双协议完整成绩')
    for protocol,title in [('rolling','滚动起点'),('fixed','固定起点')]:
        rows=[]
        for row in monthly:
            if row['dataset']!=dataset:continue
            v=row[protocol];rows.append([row['class'],{'baseline':'B','tuned':'T','statistical':'N'}[row['variant']],num(v['mae']),num(v['rmse']),num(v['smape_percent'],4),num(v['mase'])])
        table(labels[dataset]+'：'+title+'，B/T为同模型调参前后对照。',['模型','版本','MAE','RMSE','sMAPE/\%','MASE'],rows,align='llrrrr',size=r'\fontsize{9}{10.3}\selectfont')
    if dataset=='air_passengers':para('AirPassengers的调优NBEATS滚动MAE为23.3613，而固定起点DLinear为33.4464。不同协议对应不同信息条件与加权方式，不能把两张表合成统一模型排名。')
    elif dataset=='industrial_sales':para('销售序列中，基线NHITS的滚动与固定MAE分别为401.0944和608.4084，优于其调优版本。验证阶段选择的参数未稳定迁移到测试，负结果本身说明小预算搜索与单一验证时期的局限。')
    else:para('工业指数中基线NHITS的滚动MAE为2.0310，但Naive的RMSE为3.3388，低于NHITS的3.5547。MAE最优并非所有指标占优；固定起点基线LSTM的MAE为5.0167，显示长递推稳定性与局部精度的差异。')
add(r'\clearpage');sub('调参收益与长期失效案例')
counts={}
for protocol in ['rolling','fixed']:
    pairs=[]
    for dataset,name in tuning:
        rows=[r for r in monthly if r['dataset']==dataset and r['class']==name]
        a=next(r for r in rows if r['variant']=='baseline')[protocol]['mae'];b=next(r for r in rows if r['variant']=='tuned')[protocol]['mae'];pairs.append(b-a)
    counts[protocol]=[sum(x<-1e-10 for x in pairs),sum(abs(x)<=1e-10 for x in pairs),sum(x>1e-10 for x in pairs)]
assert counts['rolling']==[8,1,9] and counts['fixed']==[6,1,11]
table('测试MAE的调参收益分布，不用于再次选择。',['协议','改善','相同','变差'],[['滚动',*counts['rolling']],['固定',*counts['fixed']]])
fig('monthly/air_passengers_fixed.png','AirPassengers固定起点预测：不同模型的基线与调优轨迹；黑线为真实值。','.32')
fig('monthly/industrial_index_fixed.png','工业指数固定起点预测。NBEATS、NHITS等存在递推漂移；差异不能仅归因于单一结构。','.32')
add(r'\clearpage');sub('搜索轨迹与冻结超参数')
para(r'由表~\ref{tab:tuning-benefit}可见，调参在滚动协议下有8/18组改善、1组相同、9组变差；固定协议下有6/18组改善、1组相同、11组变差。AirPassengers的Autoformer滚动MAE由27.2006变为39.6788，仍保留调优版本。工业指数基线NBEATS滚动MAE为2.1288、固定起点为23.7658；无真实反馈的漂移与长期外推风险一致，但两协议跨度及配对权重不同，不能将全部差值都归为误差累积。')
para('4/18组基线的最佳检查点恰在300步预算末端。这只能说明预算内仍可能改善，不能断言已充分收敛，也不能反向断言所有末端检查点均未收敛。每study五个候选、单个末年验证起点不足以稳定估计参数重要性。')
for dataset in ['air_passengers','industrial_sales','industrial_index']:
    rows=[]
    for name in names:
        study=tuning[dataset,name];p=study['best_params'];chosen=read(ROOT/study['selected_run'])
        rows.append([name,num(baselines[dataset,name]['validation_mae']),num(study['validation_mae']),study['best_trial'],p['input_size'],f"{p['learning_rate']:.2e}",p.get('hidden_size','--') if name!='DLinear' else '--',chosen['best_step']])
    table(labels[dataset]+'：仅按内部验证MAE冻结的超参数。',['模型',r'\shortstack{B验证\\MAE}',r'\shortstack{T验证\\MAE}',r'\mbox{trial}','回看','学习率','隐维','步数'],rows,align='lrrcrlrr',size=r'\fontsize{8.5}{10}\selectfont')
section('子任务6.2：历史回测、冻结外推与独立盲测')
para('小时阶段先在内部验证以滚动MAE与固定MAE等权目标保存最佳检查点，再按选定步数在完整开发段重训。随后比较五个候选的历史双协议，按两者原尺度MAE等权平均最低、模型名作为确定性平局规则，选定未来代表。该历史回测用于选模，不能当作未参与选择的独立泛化估计。')
for protocol,title in [('rolling','短期滚动'),('fixed','长跨度固定起点')]:
    table('小时历史'+title+'回测；插补标签不计分。',['模型','MAE','RMSE','sMAPE/\%','MASE'],[[r['class'],num(r[protocol]['mae']),num(r[protocol]['rmse']),num(r[protocol]['smape_percent'],4),num(r[protocol]['mase'])] for r in selection['results']],align='lrrrr')
para('TimesNet滚动MAE为318.9424，短期误差最低；Informer固定起点MAE为783.2299。两项MAE等权后Informer为606.4895，因而在读取未来答案前冻结为代表方案。该选择兼顾局部预测和真实外推场景，不把较低短期误差直接等同于较好半年预测。')
add(r'\clearpage');sub('批间边界、全历史重训与预测封存')
fig('electricity/historical_predictions.png','盲测前历史双协议预测。上图为首周小时预测，下图为全回测区间日均值；固定起点仅反馈预测。','.32')
para('TimesNet原生FFT周期选择使用批内平均频谱。将不同时间起点合批，可能使较晚起点的历史影响较早起点的周期选择；因此正式滚动推理强制每批一个起点。早期合批结果已标记invalid并隔离，未纳入最终选择与表格；训练仍使用训练前缀内随机窗口大批量。修复发生于独立答案读取之前。')
para('Informer、DLinear、TimesNet的内部验证最佳步数分别为900、700、900。按冻结配置与步数从新初始化出发，使用截至2010年4月30日23:00的完整历史重训，缩放也仅拟合此历史。五个候选的未来预测全部先落盘，再封存文件哈希；不只保留事后表现有利的模型。')
table('未来预测格式与封存核验。',['项目','核验结果'],[['每份行数',str(blind['rows'])],['开始',blind['start']],['结束',blind['end']],['时间网格','每小时连续、无时区、无重复'],['缺失与有限性','全部通过'],['极值规则','超出[0,5倍历史最大值]只标记不裁剪'],['五份预测极值标记数',' / '.join(str(r['extreme_count']) for r in future['entries'])]],align='ll')
para('代表预测的完整SHA-256如下，可与JSON及CSV独立核对；它标识封存文件内容，而非模型质量保证。')
rep=next(r for r in future['entries'] if r['representative'])
add(r'\begin{center}\footnotesize\texttt{'+rep['prediction_sha256'][:32]+r'}\\\texttt{'+rep['prediction_sha256'][32:]+r'}\end{center}')
add(r'\clearpage');sub('最终独立盲测')
table('未来4416小时单次盲测；所有方案均在答案读取前封存。',['模型','MAE','RMSE','sMAPE/\%','MASE'],[[r['class'],num(r['mae']),num(r['rmse']),num(r['smape_percent'],4),num(r['mase'])] for r in blind['results']],align='lrrrr')
para('答案工作表包含1463行空时间戳记录，读取时跳过；有效4416个唯一时间戳与预测严格对齐。单次读取后的真值快照用于后续复算与标注为盲测后的制图，不再次打开答案工作簿。代表仍为Informer，未依分数更换配置、检查点或方案。')
fig('electricity/blind_predictions.png','盲测后展示：未来日均预测与首周小时预测。全部预测先封存，黑线仅在最终独立核验后加入。','.40')
section('误差诊断、资源开销与局限性')
sub('误差随步长与周期位置变化')
fig('electricity/historical_error_horizon.png','盲测前误差：左为24小时滚动各lead的MAE，右为固定起点按已过周汇总的MAE；不同信息条件不混排。','.27')
fig('electricity/historical_hour_weekday_errors.png','盲测前Informer小时与星期误差热图。颜色分别显示两种协议的条件MAE，非因果特征重要性。','.29')
para('短期滚动始终接入起点前最新实测负荷，固定起点只能传播此前预测，因此两者的误差随时间呈现不同结构。热图用于定位时段性误差，不能仅凭颜色推断天气、节假日或人为操作的因果作用。')
add(r'\clearpage');sub('残差结构与季节转换')
fig('electricity/historical_residual_acf.png','盲测前代表模型的残差分布与描述性ACF。残差为预测减真实值，插补位置保持缺失，不闭合时间缺口。','.29')
fig('electricity/blind_errors.png','盲测后Informer误差：小时×星期条件MAE与各月MAE。所有展示仅用于诊断，不触发重新训练。','.20')
snapshot=R/'electricity/blind_truth_snapshot.csv';pred=ROOT/rep['prediction']
truth=pd.read_csv(snapshot,parse_dates=['ds']);prediction=pd.read_csv(pred);assert len(truth)==len(prediction)==4416
truth['prediction']=prediction.prediction;truth['ae']=(truth.prediction-truth.truth).abs();truth['bias']=truth.prediction-truth.truth
months=truth.groupby(truth.ds.dt.to_period('M'))[['ae','bias']].mean()
table('盲测后各月误差；偏差为预测减真实值。',['月份','MAE','平均偏差'],[[str(k),num(v.ae),num(v.bias)] for k,v in months.iterrows()],align='lrr')
para('9月平均高估2000.7539，10月高估1286.0226；代表模型历史固定起点MAE为783.2299，未来盲测为1469.5802。两区间起点、跨度、季节覆盖与训练数据量不同，不能把差异直接解释为模型退化或改进。季节负荷转变与递推偏移是合理分析方向；没有实测温度与天气协变量，温度驱动仅是待验证假设。')
add(r'\clearpage');sub('实测资源与收敛边界')
rows=[]
for dataset,name in tuning:
    b=baselines[dataset,name];rows.append([{'air_passengers':'AP','industrial_sales':'销售','industrial_index':'指数'}[dataset],name,b['best_step'],num(b['seconds'],3),num(b['peak_allocated_mib'],2),num(b['peak_reserved_mib'],2)])
table('月度固定基线：选择训练阶段的实际记录，时间与显存不可外推为算力排名。',['数据','模型','最佳步','秒','allocated/MiB','reserved/MiB'],rows,align='llrrrr',size=r'\fontsize{9}{10.5}\selectfont')
table('小时选择训练与最终全历史重训分别计时。',['模型','批量','选择秒','选择A/R MiB','重训秒','重训A/R MiB'],[[n,r['micro_batch'],num(r['seconds'],3),f"{r['peak_allocated_mib']:.2f}/{r['peak_reserved_mib']:.2f}",num(read(ROOT/f'runs/task06_forecasting/electricity/final_refit/{n}/result.json')['seconds'],3),f"{read(ROOT/f'runs/task06_forecasting/electricity/final_refit/{n}/result.json')['peak_allocated_mib']:.2f}/{read(ROOT/f'runs/task06_forecasting/electricity/final_refit/{n}/result.json')['peak_reserved_mib']:.2f}"] for n,r in selection['training'].items()],align='lrrlrl',size=r'\fontsize{8.5}{10}\selectfont')
para('A/R分别表示allocated与reserved峰值，$1\,\mathrm{MiB}=2^{20}$字节。耗时含训练、验证和恢复检查点I/O，小时记录另含GPU采样；不含初始化与张量准备。Informer全历史重训曾因修复滚动推理口径暂停并从保存状态恢复，累计活跃耗时不含暂停间隔，不能冒称连续墙钟计时。')
para('小时批量按实测前反向窗口吞吐选择，DLinear为1024、Informer为512、TimesNet为256。TimesNet选择训练日志中的GPU利用率最高采样93\%；这不是全程平均值或持续100\%保证。极小模型、验证、串行递推与I/O均会限制占用；不通过无效计算凑满GPU。单随机种子、有限步数、单周内部验证、单末年月度验证和缺少外部协变量限制结果稳定性；没有开展显著性检验或预测区间覆盖评估。')
section('复现路径与交付清单')
para('所有命令从项目根目录执行，使用独立环境入口。训练与搜索结果、SQLite study、参数快照、恢复检查点及预测文件按模块分开保留。已盲测的小时运行禁止重新训练和选模；复核只读取封存预测与真值快照，不能再次打开独立答案来试探新方案。')
add(r'''\begin{lstlisting}[style=core,language={},numbers=none]
# Monthly: existing completed runs are reused
.\runs\task06_env\Scripts\python.exe -m src.task06_forecasting.run_monthly --with-tuning
# Hourly: completed blind run verifies saved artifacts only
.\runs\task06_env\Scripts\python.exe -m src.task06_forecasting.run_electricity --with-blind
# Independent verification, without reopening answers
.\runs\task06_env\Scripts\python.exe -m src.task06_forecasting.verify_monthly
.\runs\task06_env\Scripts\python.exe -m src.task06_forecasting.verify_electricity
\end{lstlisting}''')
table('独立复核落盘结果。',['核验项目','数量/状态'],[['月度检查点哈希',mv['frozen_checkpoints_verified']],['月度预测文件复算',mv['prediction_files_verified']],['小时历史检查点',ev['historical_checkpoint_hashes_verified']],['小时最终检查点',ev['final_checkpoint_hashes_verified']],['小时未来预测文件',ev['prediction_files']],['每份未来行数',ev['rows_each']],['小时代表方案未更改','通过'],['独立答案未重复打开','通过']],align='lr')
para('主要交付为本PDF、LaTeX及自动构建脚本，三阶段记录、月度/小时JSON核验结果、冻结清单与预测CSV。18张原始图均保留，正文精选10张；其中小时7张历史图已在盲测前封存，2张盲测后图有明确标记。未嵌入的月度学习曲线与其余周期分析图可作为答辩补充证据，不能把未展示误认为未生成。')
para('数值表直接从JSON生成，来源哈希清单保存于report\_sources.json；附录引用真实源码的语法树等价排版副本，仅规范空格与语句换行，原文件不改动。正文未重跑训练或独立答案计分。后续改进应作为新的、重新定义评价边界的研究，不可覆盖当前冻结结果或将事后探索冒称原始盲测。')
add(r'\clearpage\appendix\section{核心代码与边界说明}')
code_specs=[('splits.py','def boundary(', 'def main(', '顺序切分与窗口数量。实际小时切分另按原始行的时间戳保留边界。'),
            ('evaluate.py','def recursive_blocks(', 'def main(', '固定起点仅把预测回填到buffer，不接入未来真值。'),
            ('electricity.py','def recursive(', 'def seasonal(', '小时递推只生成已知日历特征，目标历史只追加预测。'),
            ('electricity.py','def require_sealed(',None,'盲测读取器之前验证清单、预测、时间索引与检查点哈希。')]
for i,(file,start,end,description) in enumerate(code_specs):
    if i==3:add(r'\clearpage')
    sub(['顺序切分与窗口数','固定起点递推','小时预测与日历特征','封存文件校验'][i]);para(description)
    path=ROOT/'src/task06_forecasting'/file;py_compile.compile(str(path),doraise=True)
    lines=path.read_text(encoding='utf8').splitlines();first=next(i+1 for i,l in enumerate(lines) if l.startswith(start));last=next((i for i,l in enumerate(lines) if i+1>first and end and l.startswith(end)),len(lines))
    original='\n'.join(lines[first-1:last])+'\n'
    tree=ast.parse(original);formatted=ast.unparse(tree)+'\n'
    assert ast.dump(tree)==ast.dump(ast.parse(formatted))
    target=HERE/'appendix_code'/f'part_{i+1}.py';target.parent.mkdir(exist_ok=True)
    target.write_text(formatted,encoding='utf8');py_compile.compile(str(target),doraise=True)
    add(r'\lstinputlisting[style=core]{appendix_code/'+target.name+'}')
add(r'\end{document}')
rendered='\n'.join(out)+'\n'
rendered=rendered.replace(r'\mathcal I',r'\mathcal{I}')
rendered=rendered.replace(r'$1\,\mathrm{MiB}=2^{20}$字节',r'$1\text{ MiB}=2^{20}\text{ 字节}$')
assert 'literate=' not in rendered,'Operators must be rendered natively'
assert 'run_monthly --with-tuning' in rendered
assert 'SeasonalNaive168 & 2451.1433 & 3465.9233 & 19.7704 & 2.3657' in rendered
assert not any(c in rendered for c in '\r\t\b\f'),'Unexpected Python escape in generated LaTeX'
(HERE/'main.tex').write_text(rendered,encoding='utf8')
(HERE/'report_sources.json').write_text(json.dumps({'sources_sha256':sources,'monthly_trials':dict(states),'monthly_improvement_counts':counts,'main_tex_sha256':hashlib.sha256((HERE/'main.tex').read_bytes()).hexdigest()},ensure_ascii=False,indent=2),encoding='utf8')
print('Built main.tex from',len(sources),'frozen records; source snippets syntax-checked.')
