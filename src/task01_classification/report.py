"""根据实际指标生成LaTeX报告；不预填精度。"""
import json,shutil
from .train import ROOT

def main():
    result=ROOT/'results/task01_classification'; report=ROOT/'report/task01_classification'
    rows=json.loads((result/'metrics/comparison.json').read_text())
    chosen=json.loads((result/'metrics/selection.json').read_text())['selected_by_validation']
    for p in (result/'figures').glob('*.png'):
        (report/'figures').mkdir(exist_ok=True); shutil.copy2(p,report/'figures'/p.name)
    names={'resnet_basic':'ResNet-18基础版','resnet_improved':'ResNet-18增强加权','convnext_improved':'ConvNeXt-Tiny增强加权'}
    table='\n'.join(f"{names[r['experiment']]} & {r['validation_macro_f1']:.4f} & {r['test_accuracy']:.4f} & {r['test_macro_f1']:.4f} & {r['seconds']/60:.1f} \\\\" for r in rows)
    best=next(r for r in rows if r['experiment']==chosen)
    delta=rows[1]['test_macro_f1']-rows[0]['test_macro_f1']
    text=r'''\documentclass[UTF8,a4paper,11pt,fontset=fandol]{ctexart}
\usepackage[margin=2.3cm]{geometry}
\usepackage{graphicx,booktabs,amsmath,float,listings}
\usepackage[hidelinks]{hyperref}
\pagestyle{plain}
\setlength{\parskip}{0.3em}
\setlength{\textfloatsep}{9pt}
\newcommand{\fig}[3]{\begin{figure}[htbp]\centering\includegraphics[width=#2\textwidth]{figures/#1}\caption{#3}\end{figure}}
\title{人工智能课程设计：14类工件图像分类\\基于ResNet与ConvNeXt的迁移学习对比}
\author{同济大学机械与能源工程学院}
\date{}
\begin{document}
\maketitle
\begin{abstract}
针对14类汽车零配件训练样本较少、类别不均衡及图像尺寸不统一的问题，建立ResNet-18基础模型，并通过数据增强与类别加权改进训练过程，进一步引入现代卷积架构ConvNeXt-Tiny。所有模型使用同一分层训练/验证划分和训练预算，以验证集Macro-F1选择权重，再统一进行测试。本文结合分类指标、训练曲线、混淆矩阵、特征投影和Grad-CAM分析识别效果与局限。
\end{abstract}
\tableofcontents
\clearpage
\section{任务背景与实验目标}
赛题提供类别编号0--13的工件图像，要求按测试图片编号输出类别。不同类别图片数量与尺寸不一致，工业应用中还存在相似轮廓、视角、遮挡与背景干扰。本实验目标包括：建立真实可运行的迁移学习基线，比较训练策略与新卷积架构，并分析错误原因。
上学期采用ResNet-18/34集成，历史测试Accuracy为0.8444、Macro-F1为0.8383。该结果使用全训练集重训和测试时增强，与本次保留验证集的单模型实验协议不同，因此仅作历史参考，不能据此孤立判断架构优劣。历史测试集也已被查看，本文将其视为课程公开评价集，不声称是完全未见的独立外部测试。
\section{数据审计与预处理}
训练集共290张，测试集360张。14类训练数量依次为10、30、20、10、20、30、30、10、30、20、30、20、10、20。训练图逐张解码验证，并通过SHA-256检查文件完全重复及训练/测试重叠，未发现异常；该检查不能排除不同文件形式的近重复图像。
固定随机种子2026，按类别分层划分232张训练图与58张验证图。测试标签仅供训练方案固定后的评价；全部模型使用同一划分。所有输入统一为224乘224，使用ImageNet均值与标准差归一化。直接缩放便于公平比较，但可能改变零件纵横比，是后续可改进点。
\fig{class_distribution.png}{0.78}{训练集类别分布：最大与最小类别数量比为3:1。}
\section{方法设计与对比设置}
\subsection{迁移学习与网络结构}
ResNet-18通过残差连接缓解深层网络优化困难，作为经典基线。ConvNeXt-Tiny使用现代卷积设计，包括深度卷积、较大的卷积核和LayerNorm等结构。本实验使用Torchvision公开ImageNet预训练权重，替换最后分类层为14类，并微调整个网络。两个模型的预训练配方和参数量不同，故本实验比较的是实际迁移学习方案，不能将全部差异归因为单一结构因素。
\subsection{训练策略对照}
设置三组实验：基础ResNet仅缩放和归一化；改进ResNet增加水平翻转、正负10度旋转与轻度颜色扰动，并使用类别加权交叉熵；ConvNeXt沿用改进策略。两项策略联合改变，因此这一对照只验证策略组合，不能分别归因于增强或加权。
类别权重为$w_c=N/(14n_c)$，仅使用训练子集的类别计数计算。损失为带权交叉熵；少数类样本在优化中获得更大权重。全部模型使用AdamW，初始学习率$10^{-4}$、权重衰减$10^{-4}$、batch size 16、18轮训练、余弦退火和CUDA混合精度。固定种子并关闭cuDNN benchmark，但不保证跨设备逐位一致。
每轮计算验证集Macro-F1，只保存该指标最佳的权重。测试集不参与早停、学习率选择或模型选择。运行设备为RTX 4060 Laptop GPU，显存约8GB。推理耗时包含数据读取及预处理，属于本机端到端参考，不是纯网络延迟基准。
\section{评价指标与实际结果}
Accuracy反映整体正确比例；Macro-F1先对各类计算F1再平均，降低多数类支配评价的影响。对类别$c$，$F1_c=2P_cR_c/(P_c+R_c)$。同时保留每类precision、recall和F1，便于定位薄弱类别。
\begin{table}[htbp]\centering\small
\caption{统一协议下的实际比较；时间为本机训练时间（分钟）。}
\begin{tabular}{lrrrr}\toprule
方案 & 验证F1 & 测试Acc & 测试F1 & 分钟\\\midrule
TABLE
\bottomrule\end{tabular}\end{table}
\fig{comparison.png}{0.9}{测试Accuracy与Macro-F1对比。}
\fig{learning_curves.png}{0.98}{训练损失与验证集Macro-F1。验证集很小，曲线阶梯与波动不能简单理解为稳定提升。}
按照预先规定的验证指标，选定方案为SELECTED，测试Accuracy为ACC，Macro-F1为FONE。改进ResNet相较基础ResNet的测试Macro-F1变化为DELTA。该差值来自单个随机种子，不构成显著性结论；若验证和测试排序不一致，应解释为泛化波动，而不是按测试分数重新选择模型。
\section{可视化与误差分析}
\fig{CHOSEN_confusion.png}{0.83}{验证集选定模型的测试混淆矩阵，类别保持原始编号。}
混淆矩阵中每行代表真实类别，非对角元素展示误分类方向。应结合每类样本量检查召回率，避免只看绝对错误数量。具体每类指标保存在结果目录的classification.json中。
\fig{errors.png}{0.96}{按测试编号排列的前12个错误样本（不足12个则留空），展示真值和预测编号。}
错误图采用固定顺序而非选择最有利案例，帮助检查相似形状、局部纹理、背景和尺度的影响。这里只提供可观察的解释线索，不能凭热图断言因果关系；类别编号未提供可靠中文名称，因此不臆造零件类别名。
\fig{features_pca.png}{0.8}{分类头输入特征的二维PCA投影，颜色表示真实类别。}
PCA保留最大方差方向，二维重叠不等于高维不可分，分离也不代表模型不存在错误。该图用于理解表征，不替代分类指标。
\fig{gradcam.png}{0.99}{Grad-CAM：上行为输入图，下行为预测类别的梯度加权热图，包含正确与错误案例。}
Grad-CAM使用最后卷积特征与预测类别梯度。热区可帮助观察模型是否关注工件主体，背景响应则提示潜在捷径。对错误案例同时检查真实类别与预测类别，不能将注意区域直接称为模型正确识别的证据。
\section{总结与后续改进}
本实验完成数据审计、分层验证、迁移学习、训练策略组合对照与新卷积架构比较，保存实际权重、训练曲线、预测和指标。小样本条件下，预训练表征和合理增强具有实际价值，但更大模型并不必然更适合当前数据。
局限包括验证集仅58张、单随机种子、未单独拆分增强与加权效应、未检查感知近重复、预训练配方不完全一致。后续可在训练集内部做重复分层验证，增加增强/加权独立消融，尝试等比例填充与ViT，最终方案固定后再全训练集重训。不能为了提高报告分数而选择性省略失败实验。
\section{复现与交付}
训练命令为\texttt{python -m src.task01\_classification.train}；评价命令为\texttt{python -m src.task01\_classification.evaluate}。完整代码位于src/task01\_classification，配置位于configs/task01\_classification，权重与训练历史在本地runs/task01，正式指标、提交CSV与图表位于results/task01\_classification。运行前配置本地数据路径并使用已验证的GPU Python环境。
\begin{thebibliography}{9}
\bibitem{resnet} He K, et al. Deep Residual Learning for Image Recognition. CVPR, 2016.
\bibitem{convnext} Liu Z, et al. A ConvNet for the 2020s. CVPR, 2022.
\bibitem{cam} Selvaraju R R, et al. Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. ICCV, 2017.
\bibitem{torch} Torchvision model documentation. \url{https://docs.pytorch.org/vision/main/models.html}.
\end{thebibliography}
\clearpage
\appendix
\section{核心代码与中文说明}
以下仅展示本任务核心步骤，完整实现保存在源码目录中。
\begin{verbatim}
# 先固定分层划分，所有模型使用同一批验证样本
train_idx, val_idx = train_test_split(
    indices, test_size=0.2, random_state=2026,
    stratify=labels)

# 类别权重仅由训练子集统计，避免使用测试信息
weights = train_size / (14 * train_class_counts)
criterion = CrossEntropyLoss(weight=weights)

# 每轮更新权重，并仅按验证Macro-F1保存最佳模型
for epoch in range(18):
    model.train()
    for images, labels in train_loader:
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
    score = evaluate(model, val_loader)["macro_f1"]
    if score > best_score:
        save_checkpoint(model)

# 配置固定后才执行测试，输出number,label预测文件
model.load_state_dict(best_checkpoint)
predictions = predict(model, test_loader)
\end{verbatim}
工程实现还包含混合精度、余弦学习率、数据校验、分类报告、特征投影和Grad-CAM。附录为流程简化展示，正式运行以源码为准。
\end{document}
'''
    text=text.replace('TABLE',table).replace('SELECTED',names[chosen]).replace('CHOSEN',chosen).replace('ACC',f"{best['test_accuracy']:.4f}").replace('FONE',f"{best['test_macro_f1']:.4f}").replace('DELTA',f'{delta:+.4f}')
    detail=json.loads((result/'metrics'/f'{chosen}_classification.json').read_text())
    weak=sorted(((k,v) for k,v in detail.items() if k.isdigit()),key=lambda kv:kv[1]['f1-score'])[:3]
    analysis='薄弱类别为'+ '、'.join(f"类别{k}（召回率{v['recall']:.3f}，F1为{v['f1-score']:.3f}）" for k,v in weak)+'。这些类别应优先补充视角、材质与背景变化样本。'
    text=text.replace('具体每类指标保存在结果目录的classification.json中。','具体每类指标保存在结果目录的classification.json中。'+analysis)
    text=text.replace('该差值来自单个随机种子', '增强加权ResNet虽然验证指标高于基础版，测试指标却下降，提示小验证集选择波动及增强分布与真实样本不匹配的可能性；当前联合对照无法定位具体原因，不能宣称类别加权一定有效。该差值来自单个随机种子')
    text=text.replace('\\section{方法设计与对比设置}', '\\fig{samples.png}{0.98}{14类训练图像示例，类别编号与原始标注保持一致。}\n\\section{方法设计与对比设置}')
    text=text.replace('\\begin{figure}[htbp]', '\\begin{figure}[H]')
    text=text.replace('width=#2\\textwidth', 'width=#2\\textwidth,height=0.32\\textheight,keepaspectratio')
    text=text.replace('\\pagestyle{plain}', '\\pagestyle{plain}\n\\raggedbottom\n\\setlength{\\intextsep}{7pt}')
    text=text.replace('\\texttt{python -m src.task01\\_classification.train}', '\\path{python -m src.task01_classification.train}')
    text=text.replace('\\texttt{python -m src.task01\\_classification.evaluate}', '\\path{python -m src.task01_classification.evaluate}')
    start=text.index('训练命令为')
    end=text.index('\\begin{thebibliography}',start)
    text=text[:start]+r'''从仓库根目录运行以下命令（使用本机GPU环境）：
\begin{verbatim}
python -m src.task01_classification.train
python -m src.task01_classification.evaluate
python -m src.task01_classification.report
\end{verbatim}
完整代码见\path{src/task01_classification}；配置见\path{configs/task01_classification}。
权重和历史见\path{runs/task01}；正式结果与提交文件见\path{results/task01_classification}。
运行前配置本地数据路径。
''' + text[end:]
    text=text.replace('height=0.32\\textheight','height=0.27\\textheight')
    perclass='\n'.join(f"{k} & {detail[str(k)]['precision']:.3f} & {detail[str(k)]['recall']:.3f} & {detail[str(k)]['f1-score']:.3f} & {int(detail[str(k)]['support'])} \\\\" for k in range(14))
    block=r'''\begin{table}[H]\centering\small
\caption{验证集选定模型的逐类测试指标。}
\begin{tabular}{rrrrr}\toprule 类别 & Precision & Recall & F1 & 样本数\\\midrule
''' + perclass + r'''
\bottomrule\end{tabular}\end{table}
'''
    text=text.replace('\\begin{thebibliography}',block+'\\begin{thebibliography}')
    (report/'main.tex').write_text(text,encoding='utf-8')
if __name__=='__main__': main()
