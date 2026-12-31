"""将九份独立课程报告统一字体、分段、页眉页脚与章号标号后，合并为单份总报告 PDF。"""
import argparse
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

import pymupdf

ROOT = Path(r'f:\学习\大三\人工智能')
FINAL_DIR = ROOT / 'report/final'
CH_DIR = FINAL_DIR / 'chapters'
CH_DIR.mkdir(parents=True, exist_ok=True)

TECTONIC = r'C:\Users\lenovo\AppData\Local\Programs\Tectonic\tectonic.exe'
CACHE_DIR = str(ROOT / 'report/task06_forecasting/build/checked')
BUNDLE_URI = (ROOT / 'report/task06_forecasting/build/checked/phase05.zip').resolve().as_uri()

CHAPTERS = [
    (1, '14类工件图像分类', 'report/task01_classification', 'main.tex'),
    (2, 'IMDB本地预训练模型微调', 'report/task02_sentiment', 'main.tex'),
    (3, '非洲动物YOLO目标检测', 'report/task03_detection', 'main.tex'),
    (4, '斯坦福背景语义分割与SAM部署', 'report/task04_segmentation', 'main.tex'),
    (5, '手写数字生成与图像风格迁移', 'report/task05_generation', 'main.tex'),
    (6, '月度序列与逐小时用电量预测', 'report/task06_forecasting', 'main.tex'),
    (7, 'Omniglot小样本学习算法对比', 'report/task07_fewshot', 'main.tex'),
    (8, '基于大模型API的IMDB逐条情感分类', 'report/task02_sentiment/llm_imdb', 'main.tex'),
    (9, '提示词工程与智能体开发实践', 'report/prompt_engineering', 'main.tex'),
]


def run_tectonic(workdir, tex_name, out_dir):
    env = os.environ.copy()
    env['TECTONIC_CACHE_DIR'] = CACHE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [TECTONIC, '-b', BUNDLE_URI, '-C', '--keep-logs', '--keep-intermediates', '-o', str(out_dir), tex_name]
    res = subprocess.run(cmd, cwd=str(workdir), env=env, capture_output=True, text=True, encoding='utf8', errors='replace')
    if res.returncode != 0:
        print(f'TECTONIC FAILED in {workdir}/{tex_name}:\n{res.stdout[-1200:]}\n{res.stderr[-1200:]}')
        raise RuntimeError(f'Tectonic failed for {tex_name}')


def transform_chapter_tex(ch_num, ch_title, src_text, start_page):
    """统一每章的版心、行距、段落缩进、页眉页脚与章前缀标号，并去掉独立封面与小目录。"""
    # 1. 统一页眉页脚与章号标号（注入到 \begin{document} 之前）
    unified_preamble = rf"""
% === 合并总报告统一样式注入（第 {ch_num} 章）===
\usepackage{{fancyhdr}}
\geometry{{a4paper,margin=2.25cm,headheight=15pt}}
\linespread{{1.18}}
\setlength{{\parindent}}{{2em}}
\setlength{{\parskip}}{{3pt}}
\definecolor{{mergedink}}{{HTML}}{{000000}}
\definecolor{{mergedquiet}}{{HTML}}{{000000}}
\definecolor{{ink}}{{HTML}}{{000000}}
\definecolor{{navy}}{{HTML}}{{000000}}
\definecolor{{sea}}{{HTML}}{{000000}}
\definecolor{{accent}}{{HTML}}{{000000}}
\definecolor{{quiet}}{{HTML}}{{000000}}
\ctexset{{
  section={{format=\Large\bfseries\centering\color{{black}},beforeskip=1.2ex plus .4ex minus .2ex,afterskip=0.8ex plus .2ex}},
  subsection={{format=\large\bfseries\raggedright\color{{black}},beforeskip=1.0ex plus .3ex minus .2ex,afterskip=0.5ex plus .2ex}},
  subsubsection={{format=\normalsize\bfseries\raggedright\color{{black}}}},
  appendix={{name={{附录~}},number={{{ch_num}.\Alph{{section}}}}}}
}}
\pagestyle{{fancy}}\fancyhf{{}}
\fancyhead[L]{{\small\color{{black}}同济大学\quad 人工智能课程设计}}
\fancyhead[R]{{\small\color{{black}}第 {ch_num} 章\quad {ch_title}}}
\fancyfoot[C]{{\small\color{{black}}\thepage}}
\renewcommand{{\headrulewidth}}{{0.35pt}}
\fancypagestyle{{plain}}{{\fancyhf{{}}\fancyhead[L]{{\small\color{{black}}同济大学\quad 人工智能课程设计}}\fancyhead[R]{{\small\color{{black}}第 {ch_num} 章\quad {ch_title}}}\fancyfoot[C]{{\small\color{{black}}\thepage}}\renewcommand{{\headrulewidth}}{{0.35pt}}}}
\renewcommand{{\thesection}}{{{ch_num}.\arabic{{section}}}}
\renewcommand{{\thesubsection}}{{{ch_num}.\arabic{{section}}.\arabic{{subsection}}}}
\renewcommand{{\thefigure}}{{{ch_num}-\arabic{{figure}}}}
\renewcommand{{\thetable}}{{{ch_num}-\arabic{{table}}}}
\renewcommand{{\theequation}}{{{ch_num}-\arabic{{equation}}}}
"""

    # 避免重复加载 fancyhdr 报错（若原稿已加载则去掉重复 \usepackage{fancyhdr}）
    if re.search(r'\\usepackage(\[[^\]]*\])?\{[^}]*fancyhdr[^}]*\}', src_text):
        unified_preamble = unified_preamble.replace(r'\usepackage{fancyhdr}', '')

    idx_doc = src_text.index(r'\begin{document}')
    head = src_text[:idx_doc]
    body = src_text[idx_doc + len(r'\begin{document}'):]

    # 2. 去掉各独立稿件的封面、\maketitle、独立小目录及多余的 \thispagestyle{plain}
    body = re.sub(r'\\maketitle\b', '', body)
    body = re.sub(r'\\thispagestyle\{(?:plain|empty)\}', '', body)
    body = re.sub(r'\\begingroup[^\n]*\\tableofcontents\\endgroup', '', body)
    body = re.sub(r'\\tableofcontents\b', '', body)
    body = re.sub(r'\\pagenumbering\{(?:roman|arabic)\}', '', body)

    # 清理独立封面与章首摘要后的多余换页，使各章首页紧凑连贯
    if ch_num == 3:
        body = re.sub(r'\\begin\{center\}.*?\\end\{center\}', '', body, count=1, flags=re.S)
    elif ch_num == 8:
        body = re.sub(r'\\begin\{center\}.*?\\end\{center\}', '', body, count=1, flags=re.S)
        body = re.sub(r'\\vfill\s*\\noindent\{\\small\\color\{quiet\}阅读索引[^\n]*\}\s*\\page', r'\\medskip', body, count=1, flags=re.S)
    elif ch_num == 9:
        # 去掉独立封面段落，直接从摘要开始
        body = re.sub(r'^.*?(?=\{\\noindent\\large\\bfseries\s*摘要\\par\})', '', body, count=1, flags=re.S)
        # 去掉独立小目录残留及阅读评分索引空页
        body = re.sub(r'\\clearpage\s*\{\\small\\setlength\{\\parskip\}\{0pt\}\}\s*\\vspace\{1mm\}\s*\\ReportHead\{阅读与评分索引\}\s*\\input\{reading_index\.tex\}\s*\\clearpage', r'\\medskip', body, count=1, flags=re.S)

    # 去掉第 1-6 章摘要后的多余换页（原用于分隔小目录与正文），消除半空章首页
    if ch_num in (1, 2, 3, 4, 5, 6):
        body = re.sub(r'(\\end\{abstract\}\s*)(?:\\FloatBarrier\s*)?(?:\\clearpage|\\nextpage|\\newpage)', r'\1\\medskip\n', body, count=1)
    elif ch_num == 7:
        body = re.sub(r'\\sheet', r'\\medskip', body, count=1)

    # 强制正文附录节号与小节号与总目录一致（如 附录 6.A 与 6.A.1，避免与正文 6.1.1 重号）
    body = body.replace(
        r'\appendix',
        rf'\appendix\renewcommand{{\thesection}}{{{ch_num}.\Alph{{section}}}}\renewcommand{{\thesubsection}}{{{ch_num}.\Alph{{section}}.\arabic{{subsection}}}}',
    )

    # 3. 全面移除各章参考文献部分及正文中的 \cite 引用，避免残留 [?]
    body = re.sub(r'；任务数据及框架背景见文献\\cite\{[^}]+\}', '', body)
    body = re.sub(r'\\cite(?:\[[^\]]*\])?\{[^}]+\}', '', body)
    # 清理带 \begingroup 包裹的 thebibliography（如第 5 章）
    body = re.sub(r'\\begingroup[^\n]*\\begin\{thebibliography\}.*?\\end\{thebibliography\}\s*\\endgroup', '', body, flags=re.S)
    # 清理其余标准 thebibliography 及配套标题/目录项
    body = re.sub(r'\\renewcommand\{\\refname\}\{[^\n]*\}\s*', '', body)
    body = re.sub(r'\\phantomsection\s*\\addcontentsline\{toc\}\{section\}\{[^\n]*参考文献[^\n]*\}\s*', '', body)
    body = re.sub(r'\\begin\{thebibliography\}.*?\\end\{thebibliography\}', '', body, flags=re.S)
    # 清理第 2 章、第 8 章、第 9 章自定义的参考文献小节
    body = re.sub(r'\\subsection\*\{参考文献\}\s*\\begin\{enumerate\}.*?\\end\{enumerate\}', '', body, flags=re.S)
    body = body.replace(r'\section{结论、局限与参考资料}', r'\section{结论与局限}')
    body = re.sub(r'\\sub\{参考文献与本地证据\}\s*\\begingroup.*?\\endgroup', '', body, flags=re.S)
    body = re.sub(r'\\section\*\{参考文献与本地证据来源\}\s*(?:\\addcontentsline\{toc\}\{section\}\{[^\n]*\}\s*)?\\begin\{enumerate\}.*?\\end\{enumerate\}', '', body, flags=re.S)
    # 清理第 3 章参考文献后残留的“与上述方法背景文献”措辞
    body = body.replace('区分这些本地实验证据与上述方法背景文献', '记录了上述全部本地实验证据的路径与哈希')

    # 4. 统一章首横幅（纯黑居中，不含上方小字与学院名称），并设置连续起始页码
    chapter_banner = rf"""
\setcounter{{page}}{{{start_page}}}
\color{{black}}
\begin{{center}}
{{\LARGE\bfseries 第 {ch_num} 章\quad {ch_title}}}\\[4pt]
\rule{{\linewidth}}{{0.8pt}}
\end{{center}}\smallskip
"""

    # 清理章首紧跟的空白 \clearpage / \newpage
    body = re.sub(r'^\s*(?:\\clearpage|\\newpage|\\nextpage|\\page)\s*', '', body)

    return head + unified_preamble + r'\begin{document}' + chapter_banner + body


def extract_chapter_sections(ch_num, pdf_path, start_page):
    """直接从 Tectonic 生成的 .toc 文件提取全部一级节标号、标题与真实页码。"""
    doc = pymupdf.open(pdf_path)
    n_pages = len(doc)
    doc.close()
    toc_file = pdf_path.with_suffix('.aux')
    found = []
    if toc_file.exists():
        pat = re.compile(r'\\contentsline\s*\{section\}\{\\numberline\s*\{([^}]+)\}(.*?)\}\{(\d+)\}')
        for line in toc_file.read_text(encoding='utf8', errors='ignore').splitlines():
            line_clean = re.sub(r'\\nobreakspace\s*\{\}', ' ', line)
            m = pat.search(line_clean)
            if not m:
                continue
            code = re.sub(r'\s+', ' ', m.group(1).replace('~', ' ')).strip()
            if re.fullmatch(r'[A-Z]', code):
                code = f'附录 {ch_num}.{code}'
            elif re.fullmatch(rf'{ch_num}\.[A-Z]', code):
                code = f'附录 {code}'
            raw_title = m.group(2).strip()
            # 清理 LaTeX 格式命令（保留纯文本标题）
            title = re.sub(r'\\(?:textbf|texttt|mbox|protect|ignorespaces|textsf|emph)\s*', '', raw_title)
            title = title.replace('{', '').replace('}', '').replace(r'\_', '_').replace(r'\&', '&').replace('~', ' ').strip()
            pg = int(m.group(3))
            found.append((code, title, pg))
    return n_pages, found


def build_frontmatter(toc_data, summary_page):
    """生成统一前置部分（罗马页码）：总摘要、总目录与教师评分要求证据索引。"""
    toc_lines = []
    for ch_num, ch_title, start_pg, secs in toc_data:
        toc_lines.append(
            rf'\noindent\textbf{{第 {ch_num} 章\quad {ch_title}}} \dotfill \textbf{{{start_pg}}}\par'
        )
        for code, stitle, spg in secs:
            stitle_esc = stitle.replace('_', r'\_').replace('&', r'\&').replace('%', r'\%')
            toc_lines.append(
                rf'\noindent\hspace{{1.8em}}{{\small {code}\quad {stitle_esc}}} \dotfill {{\small {spg}}}\par'
            )
        toc_lines.append(r'\vspace{1.5pt}')
    toc_lines.append(rf'\noindent\textbf{{综合总结与工程反思}} \dotfill \textbf{{{summary_page}}}\par')
    toc_body = '\n'.join(toc_lines)

    # 提取各章起始页用于评分索引表
    p = {ch_num: start_pg for ch_num, _, start_pg, _ in toc_data}

    tex = rf"""\documentclass[UTF8,a4paper,11pt,fontset=fandol]{{ctexart}}
\usepackage[margin=2.25cm,headheight=15pt]{{geometry}}
\usepackage{{booktabs,array,xcolor,fancyhdr}}
\usepackage[colorlinks=true,urlcolor=black,linkcolor=black,citecolor=black]{{hyperref}}
\definecolor{{mergedink}}{{HTML}}{{000000}}
\definecolor{{mergedquiet}}{{HTML}}{{000000}}
\pagestyle{{fancy}}\fancyhf{{}}
\fancyhead[L]{{\small\color{{black}}同济大学\quad 人工智能课程设计}}
\fancyhead[R]{{\small\color{{black}}总摘要、总目录与课程要求索引}}
\fancyfoot[C]{{\small\color{{black}}\thepage}}
\renewcommand{{\headrulewidth}}{{0.35pt}}
\linespread{{1.18}}\setlength{{\parindent}}{{2em}}\setlength{{\parskip}}{{3pt}}
\begin{{document}}
\pagenumbering{{Roman}}
\color{{black}}

\begin{{center}}
{{\LARGE\bfseries 总\quad 摘\quad 要}}\\[4pt]
\rule{{\linewidth}}{{0.8pt}}
\end{{center}}\medskip

\begingroup\linespread{{1.24}}\selectfont\setlength{{\parskip}}{{5pt}}
本报告整理了同济大学《人工智能》课程设计的全部九项任务，涵盖图像分类、文本情感分析、目标检测、语义分割、图像生成与风格迁移、时间序列预测、小样本学习，以及大模型 API 调用和提示词工程实践。全部本地训练与推理实验均在同一台笔记本电脑（RTX 4060 Laptop 8GB）上完成，大模型调用依托同济大学人工智能服务平台。实验过程中统一固定数据划分并严格隔离测试集，同时如实保留未达预期的对照与失败现象，以便定位算法失效原因。

在计算机视觉任务中，14 类工件分类对比了 ResNet、ConvNeXt 与 \mbox{{Swin-T}}，其中 ConvNeXt-Tiny（C11）在测试集上取得 \textbf{{87.50\%}} 的准确率与 \textbf{{0.8690}} 的 Macro-F1，并对冻结模型开展概率校准诊断（十箱 ECE 为 \textbf{{0.1318}}），分析了高、低置信样本的表现差异；非洲动物检测基于 YOLOv8 开展了四组消融，重点剖析了小目标与密集场景下的漏检成因；斯坦福背景分割在 U-Net 与 DeepLabv3+ 监督对照之外，通过 Python 代码在本地 GPU 上部署了 SAM ViT-B，在真值连通组件框提示与类别先验辅助下，SAM 融合结果的 mIoU 达到 \textbf{{0.8245}}。

在自然语言与大模型任务中，IMDB 情感分类在 25,000 条官方测试集上本地微调 BERT 与 GPT-2 分别取得 \textbf{{94.01\%}} 与 \textbf{{93.74\%}} 的准确率；在固定 1,000 条评测子集上，BERT 与 GPT-2 为 \textbf{{93.20\%}} 与 \textbf{{93.10\%}}，而编写脚本逐条调用 Qwen4-35B-A3B API 的结构化 JSON 策略（Q3）达到 \textbf{{95.90\%}}（分别高出 2.70 与 2.80 个百分点），并将本地微调模型封装为 FastAPI 接口完成了一致性校验；提示词工程部分完成了三版基础提示词的递进优化、旅游规划智能体的两轮同集回归测试，以及企业销售数据查询智能体的八项功能职责划分。

在生成、时序与小样本任务中，MNIST 实验完成了 Vanilla GAN、DCGAN 与 cGAN 公平对照、判别器归一化修复、标签平滑与条件错配补充实验（CM），并开展了十组 VGG19 风格迁移消融；时间序列部分在三个月度数据集上完成六类模型对比与 Optuna 超参数优化，在逐小时用电任务中使用三类神经网络与两个季节基线完成 \textbf{{4,416 小时}}固定起点外推盲测；Omniglot 小样本实验在严格按字母表隔离的划分下，对孪生网络、原型网络与二阶 MAML 进行了 \textbf{{5-way 1-shot / 3-shot}} 配对比较。

\medskip
\noindent\textbf{{关键词：}}图像分类；目标检测；语义分割；SAM 部署；大语言模型 API；生成对抗网络；时间序列预测；小样本学习；提示词工程

\medskip
\noindent\rule{{\linewidth}}{{0.4pt}}\\[6pt]
\noindent\textbf{{代码与数据查阅：}}本课程设计的完整源码（\texttt{{src/}}）、实验配置（\texttt{{configs/}}）、画图与复现脚本（\texttt{{scripts/}}）及轻量评测指标（\texttt{{results/}}）均整理于项目仓库并同步维护于 GitHub（不含大型数据集与模型权重），可直接点击访问：\\[3pt]
\noindent\href{{https://github.com/yuki-g119/ai-course-design}}{{\underline{{\texttt{{https://github.com/yuki-g119/ai-course-design}}}}}}
\endgroup

\clearpage
\begin{{center}}
{{\LARGE\bfseries 总\quad 目\quad 录}}\\[4pt]
\rule{{\linewidth}}{{0.8pt}}
\end{{center}}\smallskip
\begingroup\linespread{{1.02}}\selectfont\setlength{{\parskip}}{{1.2pt}}\small
{toc_body}
\endgroup

\clearpage
\begin{{center}}
{{\LARGE\bfseries 课程要求对照与页码索引}}\\[4pt]
\rule{{\linewidth}}{{0.8pt}}
\end{{center}}\smallskip
下表按课程要求逐项列出九个任务对应的章号、主要方法与实测结果、可视化与代码内容以及正文起始页码，便于快速查阅。
\begin{{table}}[h!]\centering\small\setlength{{\tabcolsep}}{{3.5pt}}\renewcommand{{\arraystretch}}{{1.18}}
\begin{{tabular}}{{cl> {{\raggedright\arraybackslash}}p{{4.5cm}}> {{\raggedright\arraybackslash}}p{{4.4cm}}r}}\toprule
章 & 课程任务 & 核心方法与实测指标 & 可视化与代码证据 & 起始页\\\midrule
1 & 工件图像分类 & ResNet/ConvNeXt/\mbox{{Swin-T}}，C11 87.50\%，ECE 0.1318 & Grad-CAM、PCA、概率校准诊断图、核心代码 & {p[1]}\\
2 & IMDB 本地微调 & BERT/GPT-2 微调，全量 94.01\% / 93.74\% & PCA、词遮挡敏感性、注意力热图、校准图 & {p[2]}\\
3 & 非洲动物检测 & YOLOv8+ 四组消融，227 图 375 框冻结评估 & PR/混淆矩阵、尺寸$\times$密度漏检热图、特征图 & {p[3]}\\
4 & 语义分割与 SAM & U-Net/DeepLabv3+ 及本地代码部署 SAM（框提示融合 0.8245） & 空间特征 PCA、连通区域误差、SAM 源码附录 & {p[4]}\\
5 & 生成与风格迁移 & GAN/DCGAN/cGAN + DF/CF/CM + 10 次 NST & 条件热图、损失分裂曲线、卷积核与生成网格 & {p[5]}\\
6 & 时间序列预测 & 6 类月度模型 + Optuna；3 类神经网 + 2 季节基线 4,416h 盲测 & 月度误差对比、小时$\times$星期热图、ACF、源码 & {p[6]}\\
7 & 小样本学习 & Omniglot 孪生/\mbox{{原型}}/MAML（1-shot/3-shot） & 配对增益分布、任务距离热图、适应曲线 & {p[7]}\\
8 & API 逐条分类 & Qwen4-35B-A3B 四策略（1,000 条子集 Q3 95.90\%）+ FastAPI & 双路径架构、配对区间、延迟 CDF、成本图 & {p[8]}\\
9 & 提示词与智能体 & 三版提示优化 + 旅游两轮回归 + 销售八项职责划分 & 闭环架构图、迁移矩阵、15 份文本记录与 4 张截图 & {p[9]}\\\bottomrule
\end{{tabular}}
\end{{table}}
\end{{document}}
"""
    fm_tex = FINAL_DIR / 'frontmatter.tex'
    fm_tex.write_text(tex, encoding='utf8')
    run_tectonic(FINAL_DIR, 'frontmatter.tex', FINAL_DIR / 'build')
    return FINAL_DIR / 'build/frontmatter.pdf'


def build_summary(summary_page):
    """生成全课程 1 页综合总结与工程反思。"""
    tex = rf"""\documentclass[UTF8,a4paper,11pt,fontset=fandol]{{ctexart}}
\usepackage[margin=2.25cm,headheight=15pt]{{geometry}}
\usepackage{{booktabs,array,xcolor,fancyhdr}}
\definecolor{{mergedink}}{{HTML}}{{000000}}
\definecolor{{mergedquiet}}{{HTML}}{{000000}}
\pagestyle{{fancy}}\fancyhf{{}}
\fancyhead[L]{{\small\color{{black}}同济大学\quad 人工智能课程设计}}
\fancyhead[R]{{\small\color{{black}}综合总结与工程反思}}
\fancyfoot[C]{{\small\color{{black}}\thepage}}
\renewcommand{{\headrulewidth}}{{0.35pt}}
\linespread{{1.18}}\setlength{{\parindent}}{{2em}}\setlength{{\parskip}}{{4pt}}
\begin{{document}}
\setcounter{{page}}{{{summary_page}}}
\color{{black}}
\begin{{center}}
{{\LARGE\bfseries 综合总结与工程反思}}\\[4pt]
\rule{{\linewidth}}{{0.8pt}}
\end{{center}}\smallskip

本课程设计涵盖图像分类、文本情感分析、目标检测、语义分割、图像生成、时间序列预测、小样本学习与提示词工程九项任务，全部本地实验在 RTX 4060 Laptop（8GB）上完成，云端推理依托同济大学人工智能服务平台。回顾九章实验过程，有四点实际体会：

\textbf{{第一，先做好数据清洗与划分隔离，后面的指标才可信。}}任务二中剔除开发侧与官方测试集的 123 条精确重叠、任务三中基于 SHA-256 识别并隔离跨划分完全重复图像、任务六中按时间戳切分 8:2 并在 4,416 小时外推中仅回填预测值、任务七中按字母表 24/6/20 物理隔离，这些前置处理避免了数据泄漏导致的指标虚高。

\textbf{{第二，不能只看单一总分，必须配合可视化与错例排查定位问题。}}任务一中 C11 总体准确率达到 87.50\%，但概率校准诊断显示高置信样本全部正确、低置信区间错误集中；任务五中 DCGAN 损失虽然收敛却退化为近黑图，补充实验 CM 在近重复率 0.00\% 与高特征距离背后实为棋盘格伪影；任务九中纯文本提示在多约束下容易遗漏预算项。把量化指标、热力图与样本网格对照着看，才能查清真正的失效原因。

\textbf{{第三，云端大模型与本地小模型各有适用场景。}}在固定 1,000 条 IMDB 子集上，Qwen4-35B-A3B 配合 JSON 格式约束和全文输入拿到 95.90\% 准确率，分别高出同子集本地 BERT（93.20\%）与 GPT-2（93.10\%）2.70 和 2.80 个百分点；而本地微调模型单条延迟仅 16--18 ms，支持离线运行，也便于通过注意力与词遮挡排查错误。任务四中本地部署的 SAM 在真值连通组件框提示与类别先验辅助下融合 mIoU 达到 0.8245，与端到端监督分割形成交互式提示与全自动推理的直接对照。

\textbf{{第四，工程细节往往决定实验能不能跑稳、复现得了。}}任务八中通过 SQLite 记录逐条请求、绑定校内网卡绕开 403 报错并单次补跑 4 条异常样本，本地 FastAPI 双模型服务完成 384 次一致性核对，任务四中给 SAM 加上显存 OOM 自动降批逻辑，这些踩坑和修复过程本身也是把算法真正跑通的关键。

\vfill
\noindent{{\small\color{{black}}说明：全部源码、评测指标、画图脚本及九份分章源稿均整理于项目仓库并同步维护于 GitHub，便于离线或在线复核。}}
\end{{document}}
"""
    sm_tex = FINAL_DIR / 'summary.tex'
    sm_tex.write_text(tex, encoding='utf8')
    run_tectonic(FINAL_DIR, 'summary.tex', FINAL_DIR / 'build')
    return FINAL_DIR / 'build/summary.pdf'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reuse-chapters', action='store_true', help='复用已编译的各章 PDF 与 aux，仅重建前置页与总 PDF')
    args = parser.parse_args()

    toc_data = []
    ch_pdfs = []
    cur_page = 1

    # 1. 逐章注入统一格式与连续页码并离线编译（或复用已编译章节）
    for ch_num, ch_title, rel_dir, tex_file in CHAPTERS:
        work = ROOT / rel_dir
        out_dir = CH_DIR / f'ch{ch_num:02d}'
        pdf_path = out_dir / f'_merge_ch{ch_num:02d}.pdf'
        if not (args.reuse_chapters and pdf_path.exists()):
            src_text = (work / tex_file).read_text(encoding='utf8')
            merged_tex = transform_chapter_tex(ch_num, ch_title, src_text, cur_page)
            tmp_tex = work / f'_merge_ch{ch_num:02d}.tex'
            tmp_tex.write_text(merged_tex, encoding='utf8')
            try:
                run_tectonic(work, tmp_tex.name, out_dir)
            finally:
                if tmp_tex.exists():
                    tmp_tex.unlink()
        n_pages, secs = extract_chapter_sections(ch_num, pdf_path, cur_page)
        print(f'CH{ch_num:02d} {ch_title}: pages={n_pages} (p.{cur_page}..{cur_page+n_pages-1}), sections={len(secs)}')
        toc_data.append((ch_num, ch_title, cur_page, secs))
        ch_pdfs.append(pdf_path)
        cur_page += n_pages

    summary_page = cur_page
    fm_pdf = build_frontmatter(toc_data, summary_page)
    sm_pdf = build_summary(summary_page)
    cover_pdf = FINAL_DIR / 'cover_from_doc.pdf'

    # 2. 合并最终总报告 PDF 并写入完整层级书签
    merged = pymupdf.open()
    outline = []

    def append_pdf(p, max_pages=None):
        start_idx = len(merged) + 1
        src = pymupdf.open(p)
        if max_pages is not None:
            merged.insert_pdf(src, from_page=0, to_page=max_pages - 1)
            n = min(len(src), max_pages)
        else:
            merged.insert_pdf(src)
            n = len(src)
        src.close()
        return start_idx, n

    # 仅保留原版封面第 1 页（删除第 2、3 页课程要求正文）
    c_start, c_n = append_pdf(cover_pdf, max_pages=1)
    outline.append([1, '封面', c_start])

    fm_start, fm_n = append_pdf(fm_pdf)
    outline.append([1, '总摘要', fm_start])
    if fm_n >= 2:
        outline.append([1, '总目录', fm_start + 1])
    if fm_n >= 3:
        outline.append([1, '课程要求对照与页码索引', fm_start + fm_n - 1])

    body_offset = len(merged)  # 阿拉伯第 1 页对应的物理页偏移
    for (ch_num, ch_title, start_pg, secs), pdf_path in zip(toc_data, ch_pdfs):
        ch_phys, _ = append_pdf(pdf_path)
        outline.append([1, f'第 {ch_num} 章  {ch_title}', ch_phys])
        for code, stitle, abs_pg in secs:
            outline.append([2, f'{code}  {stitle}', body_offset + abs_pg])

    sm_phys, _ = append_pdf(sm_pdf)
    outline.append([1, '综合总结与工程反思', sm_phys])

    merged.set_toc(outline)

    # 为总目录（罗马 II-III 页）与课程要求索引（罗马 IV 页）注入可点击页内跳转链接
    toc_links_added = 0
    for fm_rel in range(1, fm_n - 1):
        pg = merged[fm_start - 1 + fm_rel]
        for b in pg.get_text('dict')['blocks']:
            if b.get('type') != 0:
                continue
            for line in b['lines']:
                txt = ''.join(s['text'] for s in line['spans']).strip()
                m = re.search(r'(\d+)\s*$', txt)
                if m and line['bbox'][1] > 75 and line['bbox'][3] < pg.rect.height - 65:
                    target_body = int(m.group(1))
                    if 1 <= target_body <= summary_page:
                        pg.insert_link({
                            'kind': pymupdf.LINK_GOTO,
                            'from': pymupdf.Rect(line['bbox']),
                            'page': body_offset + target_body - 1,
                        })
                        toc_links_added += 1

    # 为索引页每行章节条目注入可点击跳转链接
    idx_pg = merged[fm_start - 1 + fm_n - 1]
    ch_start_map = {n: sp for n, _, sp, _ in toc_data}
    for b in idx_pg.get_text('dict')['blocks']:
        if b.get('type') != 0:
            continue
        for line in b['lines']:
            txt = ''.join(s['text'] for s in line['spans']).strip()
            m = re.match(r'^([1-9])$', txt)
            if m and line['bbox'][0] < 130 and line['bbox'][1] > 140 and line['bbox'][3] < idx_pg.rect.height - 65:
                ch_n = int(m.group(1))
                if ch_n in ch_start_map:
                    rect = pymupdf.Rect(64, line['bbox'][1], idx_pg.rect.width - 64, line['bbox'][3])
                    idx_pg.insert_link({
                        'kind': pymupdf.LINK_GOTO,
                        'from': rect,
                        'page': body_offset + ch_start_map[ch_n] - 1,
                    })
                    toc_links_added += 1

    # 设置 PDF 阅读器逻辑页码标签（封面 Cover，前置罗马 I..IV，正文阿拉伯 1..N）
    merged.set_page_labels([
        {'startpage': 0, 'prefix': 'Cover', 'style': ''},
        {'startpage': c_n, 'prefix': '', 'style': 'R', 'firstpagenum': 1},
        {'startpage': c_n + fm_n, 'prefix': '', 'style': 'D', 'firstpagenum': 1},
    ])

    out_main = FINAL_DIR / '人工智能课程设计总报告_2452983_谷俐.pdf'
    try:
        merged.save(out_main, garbage=3, deflate=True)
    except Exception:
        out_main = FINAL_DIR / '人工智能课程设计总报告_2452983_谷俐_定稿.pdf'
        merged.save(out_main, garbage=3, deflate=True)
    total_phys = len(merged)
    merged.close()

    # 3. 保存合并核验报告
    info = {
        'output_pdf': str(out_main.relative_to(ROOT)),
        'sha256': hashlib.sha256(out_main.read_bytes()).hexdigest(),
        'total_physical_pages': total_phys,
        'cover_pages': c_n,
        'frontmatter_pages': fm_n,
        'body_pages': summary_page,
        'chapters': [
            {'chapter': n, 'title': t, 'start_page': sp, 'sections': len(s)}
            for n, t, sp, s in toc_data
        ],
    }
    (FINAL_DIR / 'merge_checks.json').write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf8')
    print(f'MERGED_OK: {out_main.name} | total_pages={total_phys} (cover={c_n}, front={fm_n}, body={summary_page})')


if __name__ == '__main__':
    main()
