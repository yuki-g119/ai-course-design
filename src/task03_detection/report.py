"""Generate task-3 report exclusively from frozen local artifacts."""
import csv
import json
import re
import shutil
import hashlib
from pathlib import Path
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from .splits import ROOT, NAMES, verify_source
from .analysis_core import match
from .errors import draw_boxes

BASE = ROOT / "results/task03_detection"
REPORT = ROOT / "report/task03_detection"
FIG = REPORT / "figures"
ORDER = ["B0", "B1", "A1", "R1"]
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
PROV = {"sources": {}, "paragraphs": [], "tables": [], "figures": [], "page_plan": []}

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(rel):
    p = ROOT / rel
    PROV["sources"][p.relative_to(ROOT).as_posix()] = sha(p)
    return json.loads(p.read_text(encoding="utf-8"))

def read_lines(rel):
    p = ROOT / rel
    PROV["sources"][p.relative_to(ROOT).as_posix()] = sha(p)
    return [json.loads(s) for s in p.read_text(encoding="utf-8").splitlines() if s.strip()]

def copy_figure(rel, name):
    p = ROOT / rel
    PROV["sources"][p.relative_to(ROOT).as_posix()] = sha(p)
    with Image.open(p) as image:
        rgba=image.convert('RGBA')
        clean=Image.new('RGBA',rgba.size,'white')
        clean.alpha_composite(rgba)
        clean=clean.convert('RGB')
        if clean.width<2100:
            clean=clean.resize((2100,round(clean.height*2100/clean.width)),Image.Resampling.LANCZOS)
        clean.save(FIG/name,format='PNG',dpi=(300,300))
    return name

def savefig(fig, name):
    fig.savefig(FIG / name, dpi=300, bbox_inches="tight", facecolor="white",transparent=False)
    plt.close(fig)
    with Image.open(FIG/name) as image:
        image.convert('RGB').save(FIG/name,dpi=(300,300))
    return name

def tex(s):
    return str(s).replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")

class Document:
    def __init__(self):
        self.blocks = []
    def add(self, s):
        self.blocks.append(s)
    def page(self, description):
        if PROV["page_plan"]:
            self.add(r"\FloatBarrier\clearpage")
        PROV["page_plan"].append(description)
        self.add("% PAGE PLAN: " + description)
    def p(self, s):
        n = len(PROV["paragraphs"]) + 1
        PROV["paragraphs"].append({"id": n, "tex": s})
        self.add(r"\begin{samepage}\leavevmode\hypertarget{para-" + str(n) + "-start}{}" +
                 s + r"\hypertarget{para-" + str(n) + r"-end}{}\par\end{samepage}")
    def section(self, title):
        self.add(r"\Needspace{6\baselineskip}\section{" + title + "}")
    def sub(self, title):
        self.add(r"\Needspace{5\baselineskip}\subsection{" + title + "}")
    def table(self, caption, headers, rows, cols=None, size=r"\small"):
        assert all(len(row)==len(headers) for row in rows),caption
        PROV["tables"].append({"caption": caption, "headers": headers, "rows": rows})
        col = cols or ("l" + "r" * (len(headers) - 1))
        self.add(r"\begin{table}[H]\centering" + size + r"\setlength{\tabcolsep}{5pt}" +
                 "\n" + r"\caption{" + caption + "}\n" + r"\begin{tabular}{" + col + r"}\toprule" + "\n" +
                 " & ".join(headers) + r"\\\midrule" + "\n" +
                 "\n".join(" & ".join(f"{v:,}" if isinstance(v, int) and abs(v)>=1000 else str(v) for v in row) + r"\\" for row in rows) +
                 "\n" + r"\bottomrule\end{tabular}\end{table}")
    def fig(self, name, caption, height="6.5cm", width=r"0.92\textwidth"):
        caption=caption.replace('B0',r'\texttt{B0}')
        PROV["figures"].append({"file": name, "caption": caption})
        self.add(r"\begin{figure}[H]\centering\includegraphics[width=" + width +
                 ",height=" + height + r",keepaspectratio]{figures/" + name + "}\n" +
                 r"\caption{" + caption + r"}\end{figure}")
    def text(self):
        return "\n\n".join(self.blocks)

PREAMBLE = r"""
\documentclass[UTF8,a4paper,11pt,fontset=windows]{ctexart}
\usepackage[margin=2.2cm,headheight=15pt,headsep=0.6cm,footskip=0.9cm]{geometry}
\usepackage{fontspec}
\setmainfont{Times New Roman}
\setmonofont{DejaVuSansMono}[Path=fonts/,Extension=.ttf,Scale=0.96,BoldFont=*-Bold,ItalicFont=*-Oblique,BoldItalicFont=*-BoldOblique]
\usepackage{graphicx,booktabs,amsmath,amssymb,float,caption,needspace,array,tocloft,xcolor,listings,upquote,fancyhdr}
\usepackage[section]{placeins}
\usepackage{unicode-math}
\setmathfont{Cambria Math}
\usepackage[hidelinks,unicode]{hyperref}
\usepackage{xurl}
\hypersetup{pdftitle={人工智能课程设计：非洲动物图片目标检测},pdfauthor={2452983 谷俐}}
\widowpenalty=10000
\clubpenalty=10000
\displaywidowpenalty=10000
\hyphenpenalty=10000
\exhyphenpenalty=10000
\linespread{1.18}
\raggedbottom
\setlength{\parindent}{2em}
\setlength{\parskip}{3pt}
\setlength{\emergencystretch}{2em}
\renewcommand{\arraystretch}{1.18}
\setlength{\intextsep}{8pt}
\setlength{\textfloatsep}{10pt}
\captionsetup{font=small,labelsep=quad,skip=5pt}
\setcounter{tocdepth}{1}
\setlength{\cftsecnumwidth}{1.8em}
\setlength{\cftsecindent}{0pt}
\setlength{\cftbeforesecskip}{3pt}
\renewcommand{\cftsecfont}{\normalfont}
\renewcommand{\cftsecpagefont}{\normalfont}
\definecolor{navy}{HTML}{163C56}
\definecolor{codebg}{HTML}{F5F6F7}
\definecolor{codeframe}{HTML}{D8DDE2}
\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\small\color{gray}人工智能课程设计 · 任务三}
\fancyhead[R]{\small\color{gray}2452983 谷俐}
\fancyfoot[C]{\small\thepage}
\renewcommand{\headrulewidth}{0.3pt}
\newcommand{\code}[1]{{\small\urlstyle{tt}\nolinkurl{#1}}}
\newcommand{\mapf}{\mbox{mAP@0.5}}
\newcommand{\mapa}{\mbox{mAP@0.5:0.95}}
\lstset{language=Python,basicstyle=\ttfamily\fontsize{8.1}{10.6}\selectfont,
backgroundcolor=\color{codebg},frame=single,rulecolor=\color{codeframe},
numbers=left,numberstyle=\tiny\color{gray},numbersep=8pt,
xleftmargin=1.5em,xrightmargin=0.3em,framexleftmargin=0.5em,
breaklines=true,breakatwhitespace=false,columns=fixed,basewidth=0.53em,keepspaces=true,
showstringspaces=false,showspaces=false,showtabs=false,upquote=true,
mathescape=false,texcl=false,tabsize=4,
keywordstyle=\color{navy}\bfseries,commentstyle=\color{gray},
stringstyle=\color{teal!60!black},aboveskip=8pt,belowskip=8pt}
\begin{document}
"""

def make_plots(summary, frozen, records, histories, benchmark, lock):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.titlesize": 11, "axes.labelsize": 10, "legend.fontsize": 9})
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.6), layout="constrained")
    x = np.arange(4)
    for i, split in enumerate(["train", "val", "test"]):
        axes[0].bar(x + (i - 1)*.23,
                    list(frozen["splits"][split]["class_instances"].values()), .21, label=split)
    axes[0].set(xticks=x, xticklabels=NAMES, ylabel="Instances", title="Frozen class counts")
    axes[0].legend()
    training = [b for r in records if r["split"] == "train" for b in r["boxes"]]
    axes[1].hist([b["relative_area"] for b in training], bins=24, color=COLORS[0], edgecolor="white")
    axes[1].axvline(.01, color=COLORS[1], linestyle="--", label="Relative area = 0.01")
    axes[1].set(xlabel="Bounding-box area / image area", ylabel="Instances", title="Frozen training boxes")
    axes[1].legend()
    savefig(fig, "data_profile.png")

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4))
    for key, color in zip(ORDER, COLORS):
        rows = histories[key]
        epochs = [r["epoch"] for r in rows]
        for ax, metric in zip(axes, ["metrics/mAP50-95(B)", "metrics/mAP50(B)"]):
            ax.plot(epochs, [r["metrics"][metric] for r in rows], color=color, label=key, linewidth=1.3)
        best = summary["experiments"][key]["best_epoch"]
        row = rows[best-1]
        axes[0].scatter(best, row["metrics"]["metrics/mAP50-95(B)"], color=color, s=22, zorder=5)
    for ax, title in zip(axes, ["Validation mAP@0.5:0.95", "Validation mAP@0.5"]):
        ax.set(xlabel="Epoch", ylabel="AP", title=title, xlim=(1,100), ylim=(0,1))
        ax.grid(alpha=.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(.5,1.01), frameon=False)
    fig.subplots_adjust(top=.82,bottom=.15,left=.065,right=.98,wspace=.23)
    savefig(fig,"validation_comparison.png")

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.8), layout="constrained")
    for key,color in [("B1",COLORS[1]),("A1",COLORS[2])]:
        epochs = [r["epoch"] for r in histories[key]]
        axes[0].plot(epochs,[r["metrics"]["metrics/mAP50-95(B)"] for r in histories[key]],label=key,color=color)
        axes[1].plot(epochs,[sum(r["losses"].values()) for r in histories[key]],label=key,color=color)
    for ax in axes:
        ax.axvline(81,color="gray",linestyle="--",linewidth=1)
        ax.axvline(91,color="gray",linestyle=":",linewidth=1)
        ax.set(xlim=(65,100),xlabel="Epoch")
        ax.grid(alpha=.2)
        ax.legend(loc="lower left")
    axes[0].set(title="Validation AP near the intervention",ylabel="mAP@0.5:0.95",ylim=(.72,.82))
    axes[1].set(title="Sum of recorded training loss components",ylabel="Recorded loss sum")
    savefig(fig,"ablation_detail.png")

    matrix = np.array(read("results/task03_detection/evaluation/test/B0/confusion_matrix.json"))
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3), layout="constrained")
    for ax, normal in zip(axes,[False,True]):
        a = matrix/np.maximum(matrix.sum(axis=1,keepdims=True),1) if normal else matrix
        ax.imshow(a,cmap="Blues",vmin=0,vmax=1 if normal else None)
        ax.set(xticks=range(5),yticks=range(5),xticklabels=NAMES+["background"],
               yticklabels=NAMES+["background"],xlabel="Predicted",ylabel="Ground truth",
               title="Row-normalized" if normal else "Counts")
        plt.setp(ax.get_xticklabels(),rotation=30,ha="right",fontsize=9)
        for i in range(5):
            for j in range(5):
                ax.text(j,i,f"{a[i,j]:.2f}" if normal else str(int(a[i,j])),
                        ha="center",va="center",fontsize=9,
                        color="white" if a[i,j] > a.max()/2 else "black")
    savefig(fig,"b0_confusion.png")

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.6), layout="constrained")
    for precision,offset,color in [("FP32",-.18,COLORS[0]),("FP16",.18,COLORS[1])]:
        rows=[next(r for r in benchmark if r["experiment"]==k and r["precision"]==precision) for k in ORDER]
        axes[0].bar(x+offset,[r["latency"]["median_batch_ms"] for r in rows],.34,label=precision,color=color)
        axes[1].bar(x+offset,[r["throughput"]["images_per_second"] for r in rows],.34,label=precision,color=color)
    for ax in axes:
        ax.set(xticks=x,xticklabels=ORDER)
        ax.legend()
        ax.grid(axis="y",alpha=.2)
        ax.set_axisbelow(True)
    axes[0].set(ylabel="Median latency (ms)",title="Batch = 1")
    axes[1].set(ylabel="Throughput (images/s)",title="Batch = 16")
    savefig(fig,"gpu_comparison.png")

    cached = read("results/task03_detection/evaluation/test/B0/predictions.json")
    confidence = lock["selections"]["B0"]["confidence"]
    rules = {
        "small_fn": lambda r,m: any((r["ground_truth"][j][2]-r["ground_truth"][j][0])*
                                   (r["ground_truth"][j][3]-r["ground_truth"][j][1]) < .01 for j in m["fn"]),
        "dense_fn": lambda r,m: len(r["ground_truth"])>=4 and bool(m["fn"])
    }
    extra = {}
    for kind,rule in rules.items():
        for index,r in enumerate(sorted(cached,key=lambda r:r["image"]),1):
            m=match(r,confidence)
            if not rule(r,m):
                continue
            image=Image.open(r["image"]).convert("RGB")
            from matplotlib.patches import Rectangle
            ratio = image.width / image.height
            fig_size = (7.2, 5.5) if ratio < 0.85 else (10.4, 4.2)
            fig, axes=plt.subplots(1,2,figsize=fig_size,layout="constrained")
            for ax, boxes, predicted, misses in [
                (axes[0], r["ground_truth"], False, set(m["fn"])),
                (axes[1], m["predictions"], True, set(m["fp"]))]:
                ax.imshow(image)
                for j, box in enumerate(boxes):
                    color = "#D62728" if j in misses else "#0072B2"
                    ax.add_patch(Rectangle((box[0]*image.width,box[1]*image.height),
                                 (box[2]-box[0])*image.width,(box[3]-box[1])*image.height,
                                 fill=False,edgecolor=color,linewidth=1.7))
                ax.axis("off")
            axes[0].set_title("GT: blue=matched, red=FN",fontsize=11)
            axes[1].set_title("Prediction: blue=TP, red=FP",fontsize=11)
            fig.suptitle(f"B0 | fixed test index {index:03d} | {Path(r['image']).name} | "
                         f"TP={len(m['matches'])}, FP={len(m['fp'])}, FN={len(m['fn'])}",fontsize=11)
            savefig(fig,kind+".png")
            extra[kind]=dict(index=index,image=Path(r["image"]).name,gt=len(r["ground_truth"]),
                             tp=len(m["matches"]),fp=len(m["fp"]),fn=len(m["fn"]),
                             species=", ".join(NAMES[c] for c in sorted({int(g[4]) for g in r["ground_truth"]})))
            break
    PROV["supplementary_case_rules"] = {k: "first lexicographic test image satisfying "+k for k in rules}
    PROV["supplementary_cases"] = extra
    return extra

def make_duplicate_plot(group):
    from matplotlib.patches import Rectangle
    audited = read("results/task03_detection/audit/records.json")
    indexed = {r["image"]: r for r in audited}
    image_path = ROOT / "数据/public/african-wildlife" / group["images"][0]
    PROV["sources"][image_path.relative_to(ROOT).as_posix()] = sha(image_path)
    image = Image.open(image_path).convert("RGB")
    w,h = image.size
    fig, ax = plt.subplots(figsize=(8.2,5),layout="constrained")
    ax.imshow(image)
    for source,color,style in zip(group["images"],["#E64B35","#00BBD4"],["-","--"]):
        label = source.split("/")[1] + " / original annotation"
        for i,b in enumerate(indexed[source]["boxes"]):
            ax.add_patch(Rectangle(((b["cx"]-b["w"]/2)*w,(b["cy"]-b["h"]/2)*h),
                         b["w"]*w,b["h"]*h,fill=False,color=color,linestyle=style,linewidth=2,
                         label=label if i==0 else None))
    ax.set_title(f'G33 | min IoU = {group["min_iou"]:.5f} | max coordinate difference = {group["max_abs_delta"]:.6f}',fontsize=11)
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.01),ncol=2,frameon=False,fontsize=11)
    ax.axis("off")
    savefig(fig,"duplicate_g33.png")

def main():
    verify_source()
    REPORT.mkdir(parents=True,exist_ok=True)
    FIG.mkdir(parents=True,exist_ok=True)
    summary=read("results/task03_detection/FINAL_SUMMARY.json")
    assert summary["status"]=="completed" and summary["frozen_representative"]=="B0"
    frozen=read("results/task03_detection/audit/frozen_summary.json")
    audit=read("results/task03_detection/audit/summary.json")
    duplicate=read("results/task03_detection/audit/duplicate_coordinate_review/summary.json")
    groups=read("results/task03_detection/audit/duplicate_coordinate_review/groups.json")
    records=read("results/task03_detection/audit/frozen_manifest.json")["kept"]
    lock=read("results/task03_detection/evaluation/evaluation_lock.json")
    ablation=read("results/task03_detection/formal/ablation_analysis.json")
    probes=read("results/task03_detection/probe/summary.json")
    smoke=read("results/task03_detection/smoke/smoke_v1.json")
    benchmark=read("results/task03_detection/benchmark/summary.json")
    errors=read("results/task03_detection/errors/selected_cases.json")
    strata=read("results/task03_detection/errors/stratified_recall.json")["strata"]
    features=read("results/task03_detection/features/metadata.json")
    history={k:read_lines(f"results/task03_detection/formal/{k}/epochs.jsonl") for k in ORDER}
    original_hashes=read("results/task03_detection/audit/frozen_source_hashes.json")
    for k in ORDER:
        assert len(history[k])==100
        read(f"results/task03_detection/formal/{k}/status.json")
        read(f"results/task03_detection/evaluation/test/{k}/final_metrics.json")
    extra=make_plots(summary,frozen,records,history,benchmark,lock)
    copy_figure("results/task03_detection/audit/duplicate_coordinate_review/overlays/group_33.png","duplicate_g33_original.png")
    make_duplicate_plot(next(g for g in groups if g["group"]==33))
    copy_figure("results/task03_detection/evaluation/test/B0/framework/BoxPR_curve.png","b0_pr.png")
    copy_figure("results/task03_detection/curves/B0_training.png","b0_training.png")
    copy_figure("results/task03_detection/errors/stratified_recall.png","stratified_recall.png")
    copy_figure("results/task03_detection/errors/error_016.png","fixed_error016.png")
    copy_figure("results/task03_detection/features/feature_01.png","feature_first.png")
    copy_figure("results/task03_detection/features/channels_01.png","channels_first.png")
    source=ROOT/"src/task03_detection/appendix_core.py"
    PROV["sources"][source.relative_to(ROOT).as_posix()]=sha(source)
    source=ROOT/"src/task03_detection/benchmark.py"
    PROV["sources"][source.relative_to(ROOT).as_posix()]=sha(source)

    d=Document()
    d.page("封面、摘要与一级目录")
    d.add(r"\thispagestyle{plain}\begin{center}{\large 同济大学《人工智能》课程设计}\\[6pt]"
          r"{\LARGE\bfseries\color{navy}任务三：非洲动物图片目标检测}\\[6pt]"
          r"{\normalsize 冻结划分下的模型规模、增强时机与分辨率对照}\\[7pt]"
          r"{\large 2452983 谷俐}\end{center}")
    d.add(r"\begin{abstract}")
    d.p(r"面向 buffalo、elephant、rhino、zebra 四类动物，完成只读审计、重复组坐标复核、预训练微调、冻结评价与工程分析。"
        r"以官方 test 优先、开发侧 val 优先的规则隔离重复，冻结划分为 train 1,017、val 222、test 227 张。"
        r"在同一随机种子与有效批量下，完成 B0、B1、A1、R1 四组各100轮对照。仅按验证集\mapa{}锁定代表模型 B0，"
        r"其测试\mapf{}为0.9616、\mapa{}为0.8111；R1测试分数更高，但不据此重选代表。"
        r"B0在冻结阈值下出现22个FP、27个FN；8个小目标召回62.5\%，每图至少4个目标时召回82.26\%。"
        r"FP16、batch=16的纯GPU吞吐达到749.60 images/s；单图时延并非均随FP16下降。"
        r"结果限定于固定划分、单随机种子与保留官方test内部副本的口径；空间响应仅作描述性可视化。")
    d.add(r"\end{abstract}\begingroup\small\setlength{\parskip}{0pt}\tableofcontents\endgroup")

    d.page("1 研究目标；2.1 原始审计")
    d.section("任务背景与研究目标")
    d.p(r"目标检测同时回答动物的类别与空间位置，评价重点包括分类、定位和漏检之间的权衡。"
        r"本任务使用YOLOv8及其COCO预训练权重进行四类适配；任务数据及框架背景见文献\cite{wildlife,yolov8}。"
        r"本地审计记录是数据规模、标签有效性和实验指标的依据，不将在线页面的后续修订替代本次冻结数据。")
    d.p(r"研究围绕三个可控因素展开：扩大模型规模是否有收益、提前关闭Mosaic是否改变训练轨迹、提高输入分辨率是否改善定位。"
        r"除精度外，同时记录耗时、显存、逐类误差与推理速度。所有正式模型独立加载原始预训练权重，"
        r"不继承冒烟模型或其他组的微调权重；测试评价不反向改变配置。")
    d.section("数据审计、跨划分重复隔离与预处理")
    d.sub("原始文件与完整性检查")
    d.p(r"原始目录为数据/\code{public/african-wildlife/}。标签均为YOLO五列格式"
        r"\((c,x_c,y_c,w,h)\)，后四项按图像宽高归一化。类别索引0--3依次为buffalo、elephant、rhino、zebra。"
        r"检查图像可解码性、标签存在性、空文件、五列结构、类别范围及坐标边界，保留审计JSON供追溯。")
    d.table("原始划分及实例数；此表尚未执行重复隔离。",["划分","图像/张","实例/个","buffalo","elephant","rhino","zebra"],
            [[k,audit["splits"][k]["images"],audit["splits"][k]["valid_instances"],
              *audit["splits"][k]["class_instances"].values()] for k in ["train","val","test"]])
    d.p(r"原始共1,504张图像及1,504份五列标签；未检出损坏图像、缺失或空标签、非法坐标、孤立标签及重复标注行。"
        r"这一结论只针对本次审计的结构与范围检查，不等于证明每个框的语义边界都准确。后续坐标叠图复核正是对标注一致性的补充。")
    d.p(r"原始训练图像宽度中位数640像素、高度中位数480像素，尺寸并不统一。"
        r"原始训练目标中，相对面积小于0.01的有51/1,931个；按640等比例缩放后框面积小于\(32^2\)像素的有4个。"
        r"两种小目标定义不同，不能互换，也不将其称为官方COCO small AP。")

    d.page("2.2 重复坐标复核与保留政策")
    d.sub("重复组坐标偏差与叠图复核")
    d.p(r"SHA-256检测得到40个图像重复组，其中20组跨划分、20组位于同一划分。"
        r"跨划分组包括\mbox{train-val 7组}、\mbox{train-test 12组}、\mbox{val-test 1组}。"
        r"按同类别框进行最大IoU匹配，并复核实例数、类别多重集、归一化坐标差与匹配歧义。"
        r"全部40组的实例数和类别一致，未出现歧义匹配；框坐标并不完全一致。")
    d.table("全部40组均已复核；副本配对数与匹配实例比较数不等于组数。",["范围","组数","副本配对","实例比较","最小IoU","均值IoU","最大坐标差"],
            [[name,duplicate[key]["groups"],duplicate[key]["pair_comparisons"],duplicate[key]["iou"]["n"],
              f'{duplicate[key]["iou"]["min"]:.6f}',f'{duplicate[key]["iou"]["mean"]:.6f}',
              f'{duplicate[key]["max_abs_delta_per_instance"]["max"]:.6f}']
             for name,key in [("全部","all"),("跨划分","cross_split"),("同划分","within_split")]],size=r"\footnotesize")
    d.p(r"全部匹配框的最低IoU为0.836651，大于0.836；最大单坐标绝对差为0.101351，"
        r"池化均方根差为0.014391。按预先规定的操作性阈值，11组为轻微调整、22组为中等差异、7组需重点复核，"
        r"没有一组满足纯舍入近似条件。该分档用于安排复核，不是标注真值质量等级。")
    d.fig("duplicate_g33.png",r"G33坐标复核重绘：test的4 (374).jpg与train的4 (342).jpg。红实线、青虚线分别为完整原标签；最小IoU=0.90720、最大坐标差0.044595，不据框的松紧挑选副本。",height="8.7cm")
    d.p(r"叠图显示差异主要体现为框的松紧和边界位置变化，而非新增或消失的实例。"
        r"因此去重按图像身份及划分优先级执行：保留全部官方test；开发侧优先保留val；同一开发划分按固定字典序取唯一代表。"
        r"完整保留代表副本的整份原始标签，不做坐标平均、融合或多数投票。")

    d.page("2.3 冻结划分与输入处理")
    d.sub("冻结结果、哈希边界与预处理")
    d.table("最终冻结划分与实例分布；test保留全部官方图像。",["划分","图像/张","buffalo","elephant","rhino","zebra","实例/个"],
            [[k,frozen["splits"][k]["images"],*frozen["splits"][k]["class_instances"].values(),
              frozen["splits"][k]["instances"]] for k in ["train","val","test"]])
    d.p(r"开发侧剔除train 35张、val 3张，冻结为1,017/222/227张。"
        r"train、val、test之间图像路径交集及图像SHA-256交集均为0。"
        r"同一test划分内仍保留原有重复副本：主结果对应官方227张图像，而非227个完全独立场景。"
        r"本次没有额外报告重复组加权评价，不将未执行的敏感性分析写成结果。")
    d.fig("data_profile.png",r"冻结划分的类别实例数与训练框相对面积分布。右图使用全部1,873个冻结训练实例；虚线仅表示相对面积0.01。",height="6cm")
    d.p(r"派生副本位于\mbox{数据/\code{processed/task03_detection/frozen_v1/}}。"
        r"选中图像及整份标签逐字节复制，清单直接引用副本。"
        r"Ultralytics的标签缓存只写入派生目录，避免自动缓存触及原始目录。"
        r"生成清单及各阶段前后均校验原始3,010个文件内容哈希，最终核验未发生修改。")
    d.p(r"网络输入采用框架的等比例缩放与letterbox处理，训练叠加预训练微调默认的几何和颜色增强。"
        r"正式训练为640或800方形预算，保持动物长宽比并填充边缘；验证按框架矩形批处理执行，"
        r"不把图像强制拉伸成正方形。Mosaic属于运行时训练增强，不改变磁盘上的原始标签。")

    d.page("3.1 单变量矩阵与统一超参数")
    d.section("方法设计、资源探测与评价协议")
    d.sub("预训练微调与四组单变量对照")
    d.p(r"YOLOv8采用单阶段检测流程；本地模型将预训练检测头适配为四类，微调网络可训练参数，DFL固定投影层保留框架默认冻结。"
        r"比较n与s规模，不将其描述为更换了全新的检测架构。Mosaic将多幅图像组合用于训练；"
        r"相关增强背景见文献\cite{yolov4}。关闭时机的实验只改变一个显式配置项，不同时修改MixUp。")
    d.table("四组正式实验；其余共同参数及冻结划分保持一致。",["组别","模型","输入预算","batch/nbs","workers","close\\_mosaic"],
            [["B0","YOLOv8n",r"\(640\times640\)","16/16",4,10],
             ["B1","YOLOv8s",r"\(640\times640\)","16/16",4,10],
             ["A1","YOLOv8s",r"\(640\times640\)","16/16",4,20],
             ["R1","YOLOv8s",r"\(800\times800\)","16/16",4,10]],cols="llcccc")
    d.table("共同训练设置与实际语义。",["项目","冻结值"],[
        ["训练轮数与随机种子","100；2026"],
        ["优化器与目标初始学习率",r"AdamW；\(1\times10^{-3}\)"],
        ["weight decay",r"\(5\times10^{-4}\)"],
        ["warmup / lrf / cos\\_lr","3轮 / 0.01 / False"],
        ["AMP / deterministic / cache","True / True / False"],
        ["验证选模",r"最高val \mapa{}，精确同分取较后轮次"]],cols="ll")
    d.p(r"\code{optimizer=AdamW}与\code{lr0=0.001}均显式传入，并在训练开始检查实际优化器和参数组初始学习率，"
        r"未使用\code{optimizer=auto}。warmup与衰减会改变逐步学习率，不能把\texttt{lr0}解释为所有迭代恒定值。"
        r"实际配置中的偏置组warmup起点为0.1、momentum为0.937，全部参数组学习率逐轮落盘。")
    d.p(r"\code{batch=16,nbs=16}使实际梯度累积步数为1，名义有效批量对齐16。"
        r"每轮末尾不足16张的批次仍保留，因此不声称每次更新恰好包含16张。"
        r"验证与best.pt采用框架默认EMA模型；四组按B0、B1、A1、R1顺序独立运行。")

    d.page("3.2 资源探测与工程边界")
    d.sub("RTX 4060 8GB资源探测")
    d.p(r"环境为Windows、Python 3.10.8、PyTorch 2.12.0+cu126、Ultralytics 8.4.226与RTX 4060 Laptop GPU。"
        r"设备总容量记录为8,187.5 MiB；\mbox{1 MiB = $2^{20}$ 字节}。"
        r"allocated是PyTorch分配量，reserved是缓存保留量，两者均不等于整卡总占用。")
    probe_ids=["workers0","workers2","workers4","n640_b8","s640_b8","s640_b16","s640_b16_w4","s800_b4","s800_b8","s800_b16_w4"]
    pr={r["name"]:r for r in probes}
    rows=[]
    for name in probe_ids:
        r=pr[name]
        rows.append([r["model"].replace("yolov8","")+"/"+str(r["imgsz"]),r["batch"],r["workers"],
                     f'{r["peak_allocated_mib"]:.1f}',f'{r["peak_reserved_mib"]:.1f}',
                     f'{r["steady_images_per_second"]:.2f}',r["actual_accumulate"]])
    d.table("两轮工程探测：固定随机抽取256张train图像；吞吐取第二轮，非正式精度实验。",["模型/预算","batch","workers","alloc./MiB","reserv./MiB","张/秒","累积"],rows,cols="lrrrrrr",size=r"\footnotesize")
    d.p(r"10项探测均通过。n/640、batch=16时，workers 0/2/4的第二轮吞吐分别为58.61/62.48/91.93张/秒；"
        r"再用workers=4复核s/640与s/800的大批量设置。800、batch=16的训练峰值allocated为5,043.1 MiB，"
        r"因此正式四组均采用batch=16、workers=4。这里的最大批量仅指被测范围，并非设备绝对上限。")
    d.p(r"探测统一nbs=16，batch 4/8/16对应稳定累积4/2/1。为避免短探测期间累积尚未稳定，探测warmup为0；"
        r"正式训练仍遵循已冻结的3轮warmup。单次两轮吞吐会受缓存、随机增强和系统负载影响，不能作为长期速度的精确保证。")
    d.p(r"两轮冒烟完整检查128个批次损失，AMP、前反向、权重保存及验证指标导出均通过。"
        r"首次检查脚本因损失接口由张量变为字典而中止，保留失败记录并修正后，从原始权重重新开始。"
        r"该接口失败不属于正式训练失败，冒烟指标也不进入正式模型比较。")

    d.page("3.3 选模、阈值与检测指标")
    d.sub("验证选模、冻结阈值与一次测试评价")
    d.p(r"训练只使用不含test字段的派生配置。每轮验证后以val \mapa{}保存最佳检查点，精确同分时保留较后轮次。"
        r"四组完成后核验best.pt哈希，再在val上统一选择置信度；只有评价锁文件写入后才执行test模型评价。"
        r"此前只读数据审计及哈希检查不属于模型评价。")
    d.add(r"""\begin{samepage}\[
\operatorname{IoU}(A,B)=\frac{|A\cap B|}{|A\cup B|}\qquad
P=\frac{TP}{TP+FP}\qquad R=\frac{TP}{TP+FN}\qquad
F_1=\frac{2PR}{P+R}
\]\end{samepage}""")
    d.p(r"AP由置信度排序后的精确率--召回率曲线计算；\mapf{}在IoU=0.5时对四类AP取均值，"
        r"\mapa{}再对0.50至0.95、步长0.05的十个IoU阈值取均值。"
        r"AP候选统一使用conf=0.001、NMS IoU=0.7、max\_det=300，不以测试集F1峰值选择部署阈值。")
    d.table("val阈值搜索与冻结结果；精确同分取较高置信度。",["组别","固定候选置信度","冻结置信度"],[
        [k,r"0.10、0.15、0.20、0.25、0.30、0.40、0.50",f'{lock["selections"][k]["confidence"]:.2f}'] for k in ORDER],
        cols="lcl",size=r"\footnotesize")
    d.p(r"候选阈值按val的micro-F1最大值选择。最终表的Precision/Recall/F1按置信度降序逐个匹配同类别真值框，"
        r"IoU至少0.5且每个真值最多匹配一次。AP是跨置信度曲线量，P/R是已冻结操作点，两者口径不同但均预先明确。")
    d.p(r"混淆矩阵另采用类别无关的IoU匹配，以展示物种错分与背景项，行是真值、列是预测。"
        r"它和同类别、置信度顺序的操作点匹配并非完全相同规则，不能直接用矩阵对角线反算所有P/R。"
        r"正文使用冻结阈值重绘的矩阵；框架默认阈值矩阵与曲线摘要P/R仅作为补充证据。")
    d.p(r"test每组只执行一次统一推理评价，并在同次前向中保存未手工四舍五入的预测缓存。"
        r"后续分组统计与错例从缓存读取，不重复推理来调阈值。特征图的固定样本前向只用于描述性展示，不重新选模。")

    d.page("4.1 四组正式结果与冻结代表")
    d.section("实验结果与训练过程分析")
    d.sub("验证与测试结果")
    rows=[]
    for k in ORDER:
        s,t=summary["experiments"][k],summary["test"][k]
        op=t["operating_point"]
        rows.append([k,s["best_epoch"],f'{s["best_validation"]["metrics/mAP50-95(B)"]:.5f}',
                     f'{t["map50"]:.4f}',f'{t["map50_95"]:.4f}',f'{op["precision"]:.4f}',f'{op["recall"]:.4f}'])
    d.table("正式结果：验证列为训练期选模口径；测试P/R使用val冻结置信度。",["组别","最佳轮","val AP50--95","test AP50","test AP50--95","test P","test R"],rows,size=r"\footnotesize")
    d.table("实际总耗时及累计峰值显存。",["组别","总分钟","allocated/MiB","reserved/MiB"],[
        [k,f'{summary["experiments"][k]["actual_total_wall_seconds"]/60:.2f}',
         f'{summary["experiments"][k]["peak_allocated_mib"]:.1f}',f'{summary["experiments"][k]["peak_reserved_mib"]:.1f}'] for k in ORDER])
    d.p(r"B0以val \mapa{}=0.79894在四组中排名最高，因此在test前锁定为代表模型。"
        r"其测试\mapf{}=0.9616、\mapa{}=0.8111。R1的测试\mapa{}=0.8246更高，"
        r"这一事实如实报告，但不将代表方案改成R1。验证与测试排序变化表明，单个固定验证集的排序并不保证在另一划分上保持。")
    d.p(r"B1相对B0扩大模型规模，验证最优值从0.79894变为0.79757；测试值却从0.8111提高到0.8217。"
        r"因此本次记录支持不同划分上的排序存在波动，不能笼统归结为“大模型必然更好”或“大模型无效”。"
        r"四组只使用单一随机种子，未进行跨种子显著性检验。")
    d.p(r"计时包含本进程内模型构造、训练、逐轮验证、保存及最终val，不含停机间隔。"
        r"本次四组没有中断恢复或失败重跑；显存是运行中的累计PyTorch峰值，不与短探测、纯GPU推理峰值混为同一口径。"
        r"正式训练均完成100轮，未发生自动减小batch或更换优化器。")

    d.page("4.2 收敛过程与学习率")
    d.sub("训练、验证与数值过程")
    d.fig("validation_comparison.png",r"四组逐轮val曲线；左图圆点为各组按val \mapa{}选中的最佳轮次。所有曲线来自完整100轮记录。",height="6.3cm")
    d.p(r"曲线显示验证性能随训练提高，但最佳点并不统一落在第100轮。"
        r"B0、B1分别选择第90轮，A1选择第79轮，R1选择第88轮；采用最佳检查点可避免把训练终点直接当作泛化最优点。"
        r"曲线仅体现本次单种子轨迹，不用平滑曲线替换原始记录。")
    d.fig("b0_training.png",r"B0完整训练图：三项训练损失、验证AP、验证曲线摘要P/R与三参数组实际学习率（对数坐标）。此图为原始产物，完整数值保存在逐轮JSON中。",height="8.0cm")
    d.p(r"损失与验证指标承担不同角色：训练损失下降不保证验证AP单调提高。"
        r"AMP采用FP16 autocast与GradScaler，逐轮保留缩放尺度；损失检查全部有限，不据此声称梯度从未溢出。"
        r"正式脚本对非有限模型/EMA权重停止并记录错误，禁止静默修补权重。")

    d.page("4.3 Mosaic消融与单变量解释")
    d.sub("提前关闭Mosaic的独立消融")
    d.p(r"B1与A1使用相同的YOLOv8s原始权重、640输入、种子、批量、优化器与划分，仅close\_mosaic为10和20。"
        r"其含义是最后10或20轮关闭Mosaic：A1从第81轮生效，B1从第91轮生效；0表示不提前关闭，不能解释成从未使用Mosaic。")
    d.fig("ablation_detail.png",r"B1与A1在干预附近的验证AP和记录损失之和。虚线为第81轮、点线为第91轮；损失总和仅由已记录三项相加，不替代优化器内部标量定义。",height="6cm")
    d.table("干预后val \mapa{}的描述性分段统计。",["组别","81--90轮均值","81--90轮最大","91--100轮均值","91--100轮最大"],[
        [k,*[f'{ablation["post_intervention_validation"][k][block][field]:.6f}' for block in ["81-90","91-100"] for field in ["mean_map50_95","max_map50_95"]]] for k in ["B1","A1"]],size=r"\footnotesize")
    d.p(r"前80/80轮的训练损失、验证指标及参数组学习率记录完全一致，最大记录差异为0。"
        r"这验证了消融在干预前的控制一致性；比较对象是落盘记录，不是模型参数逐位比较。"
        r"第81轮后训练增强改变，数据与优化轨迹随之分叉。")
    d.p(r"A1的最佳检查点在第79轮，早于干预开始。提前关闭Mosaic后没有刷新其本次最佳val \mapa{}，"
        r"因此不能把A1的最佳权重表现归功于提前关闭。81--90轮A1均值低于B1，而91--100轮均值高于B1，"
        r"说明只看某一个后段或某一终点也会掩盖轨迹差异；本报告保留预定的全程最佳val选模规则。")

    d.page("5.1 B0逐类指标与PR")
    d.section("代表模型（B0）逐类表现、误差解剖与特征可视化")
    d.sub("逐类AP与固定操作点")
    t=summary["test"]["B0"]
    op=t["operating_point"]
    d.table("B0测试逐类指标；P/R/F1使用置信度0.50、同类IoU至少0.5。",["类别","实例","AP50","AP50--95","P","R","F1"],[
        [r["name"],t["class_support"][r["name"]],f'{r["ap50"]:.4f}',f'{r["ap50_95"]:.4f}',
         f'{op["per_class"][r["name"]]["precision"]:.4f}',f'{op["per_class"][r["name"]]["recall"]:.4f}',f'{op["per_class"][r["name"]]["f1"]:.4f}']
        for r in t["per_class"]],size=r"\footnotesize")
    d.p(r"rhino的AP50--95为0.8815，zebra为0.7600，elephant为0.7803；"
        r"四类在AP50上均高于0.94，但严格定位阈值下仍出现差距。"
        r"尤其zebra与elephant的AP50和AP50--95之间存在明显间隔，说明类别检出较好不等于框边界在更严格IoU下同样稳定，"
        r"不能仅凭AP50概括定位质量。")
    d.fig("b0_pr.png",r"B0的原生测试PR曲线。图内AP按框架三位小数显示，表中保留四位；不使用测试曲线峰值修改部署阈值。",height="7.4cm",width=r"0.85\textwidth")
    d.table("B0在冻结阈值下的逐类匹配计数。",["类别","TP","FP","FN"],[
        [name,op["per_class"][name]["tp"],op["per_class"][name]["fp"],op["per_class"][name]["fn"]] for name in NAMES]+[
        ["合计",op["tp"],op["fp"],op["fn"]]])
    d.p(r"B0合计348 TP、22 FP、27 FN，满足\(348+27=375\)个真值目标。"
        r"整体\mbox{micro-\(P=0.9405\)}、\mbox{micro-\(R=0.9280\)}、\mbox{micro-\(F_1=0.9342\)}。"
        r"这些数值与逐类AP采用不同聚合方式，不将micro-P/R误写为四类AP的均值。")

    d.page("5.2 混淆矩阵与分组召回")
    d.sub("混淆矩阵、尺度与场景分组")
    d.fig("b0_confusion.png",r"B0冻结置信度0.50下的计数与行归一化混淆矩阵。类别无关IoU匹配；background行列分别记录未匹配预测和未匹配真值。",height="6.5cm")
    d.fig("stratified_recall.png",r"B0冻结操作点下的分组召回率。柱顶给出目标数，分组为真值框相对面积、每图实例数及框宽高比；均为描述性统计。",height="5.7cm")
    selected_groups=[r for r in strata if (r["dimension"],r["group"]) in [
        ("relative_area","<0.01"),("relative_area",">=0.10"),
        ("instances_per_image","1"),("instances_per_image",">=4"),("bbox_aspect_ratio","<0.5")]]
    d.table("关键薄弱分组的样本量与漏检数。",["分组","目标数","FN","召回/\\%"],[
        [{"<0.01":"相对面积<0.01",">=0.10":r"相对面积\(\ge0.10\)","1":"单图1个目标",">=4":"单图至少4个目标","<0.5":"框宽高比<0.5"}[r["group"]],
         r["gt_instances"],r["false_negatives"],f'{r["recall"]*100:.2f}'] for r in selected_groups],cols="lrrr",size=r"\footnotesize")
    d.p(r"小目标仅8个，其中漏检3个、召回62.5\%，样本量不足以支持稳定的泛化结论。"
        r"单图至少4个目标的62个实例中漏检11个、召回82.26\%，低于单目标场景的98.53\%。"
        r"每图实例数并不等同于遮挡程度；宽高比小于0.5的组也不能直接解释为特定姿态，分组差异不构成因果证据。")

    d.page("5.3 固定编号错误案例")
    d.sub("固定顺序错例与匹配边界")
    d.p(r"代表模型及阈值在test前已固定。将test按图像路径字典序编号，选前8个含FP或FN的图像，"
        r"不按展示效果或对模型有利程度筛选。该顺序可能集中于部分物种，案例不是随机样本，不能据8幅图估计所有错误原因的比例。")
    d.table("固定规则选出的8个错例；编号与缓存一致。",["编号","文件","真值数","TP","FP","FN"],[
        [r["fixed_test_index"],tex(Path(r["image"]).name),r["gt_instances"],r["tp"],r["fp"],r["fn"]] for r in errors["cases"]],cols="rlrrrr")
    d.fig("fixed_error016.png",r"固定编号016：两只buffalo中匹配到1个目标、漏检1个。左侧红框标出FN，右侧预测框覆盖了主体及部分相邻动物区域。",height="7.2cm")
    d.p(r"编号016中两只动物相互贴近，模型仅保留一个高置信度框。"
        r"这幅图支持对重叠实例分离和定位边界进行检查，但不能仅凭可视化判断问题一定来自NMS、数据不足或某一特征层。"
        r"FP/FN还依赖所声明的IoU与置信度边界，不能把所有未匹配框都视为完全没有发现动物。")

    d.page("5.3 补充固定规则的小目标和密集错例")
    d.sub("小目标与多实例补充复核")
    d.p(r"为使尺度与实例数分组对应到可见样本，本报告另从同一冻结预测缓存按固定编号顺序，"
        r"分别取首个包含“小目标FN”的图像及首个“真值至少4个且含FN”的图像。"
        r"规则写入报告来源文件，不根据重绘效果更换样本；不新增模型测试推理。")
    for kind,description in [("small_fn","首个含相对面积小于0.01的FN"),("dense_fn","首个真值至少4个且含FN")]:
        r=extra[kind]
        d.fig(kind+".png",f'{description}的图像：固定编号{r["index"]:03d}，{tex(r["image"])}，'
              f'真值{r["gt"]}个、TP={r["tp"]}、FP={r["fp"]}、FN={r["fn"]}。红色GT框表示FN。',height="6.5cm")
    d.p(r"这些例子与分组表共同表明，低相对面积和多实例图像值得重点复核。"
        r"实例数、遮挡、背景纹理及动物姿态可能同时变化，本次未提供遮挡属性标注或逐因素人工因果标签，"
        r"因此只提出后续验证方向，不给出缺乏证据的错误原因占比。")

    d.page("5.4 特征图与空间响应")
    d.sub("中间层特征与解释边界")
    d.p(r"在固定错例的前4张图像上，对B0第6层C2f输出注册前向hook，展示前8个通道及通道绝对值均值。"
        r"输入先按对应预算letterbox，再按RGB、0--1范围送入模型；空间热图逐图min--max归一化并上采样到输入尺寸。"
        r"它不是类别梯度加权的Grad-CAM，也不是因果归因。")
    d.fig("feature_first.png",r"与编号016对应的第6层平均绝对响应。主体轮廓及局部区域出现较强响应，背景亦非全零；色阶只在本图内相对比较。",height="7.1cm")
    d.fig("channels_first.png",r"同一输入的前8个通道，按固定通道编号展示，不以显著程度筛选通道。各通道图仅用于观察不同空间模式。",height="4.8cm")
    d.p(r"响应可辅助观察模型对轮廓、纹理和背景的表示，但高亮不能直接证明该区域导致了某次预测，"
        r"低响应也不能证明区域没有贡献。样本来自固定错误案例而非全体测试图像，"
        r"逐图归一化还阻止了跨图绝对强度比较；本次没有据此宣称已排除背景捷径。")

    d.page("6 GPU纯前向基准")
    d.section("GPU推理性能基准与计时边界")
    d.p(r"对每个冻结best.pt分别测量FP32和FP16。使用融合后的模型、预分配NCHW零张量与CUDA Event，"
        r"预热后记录事件并在结束时同步；计时包含检测头解码，不含读图、预处理、主机到GPU传输、NMS和文件I/O。"
        r"关闭TF32与cuDNN benchmark，因此这里的FP32与AMP训练计时不是同一个实验口径。")
    d.table("对应输入预算下的纯GPU基准。batch=1预热20次、测100次；batch=16预热10次、测50次。",["组别","精度","预算","中位/ms","P95/ms","batch16 张/秒"],[
        [r["experiment"],r["precision"],r["imgsz"],f'{r["latency"]["median_batch_ms"]:.3f}',
         f'{r["latency"]["p95_batch_ms"]:.3f}',f'{r["throughput"]["images_per_second"]:.2f}'] for r in benchmark],cols="llrrrr",size=r"\footnotesize")
    d.fig("gpu_comparison.png",r"纯GPU单图中位时延与batch=16吞吐，取自同一组CUDA Event原始样本；不表示端到端视频帧率。",height="5.3cm")
    d.p(r"B0的FP16批量吞吐为749.60 images/s，高于FP32的388.35 images/s，"
        r"但单图中位时延由6.834 ms变为7.268 ms；B1亦未出现FP16单图中位数下降。"
        r"因此混合/半精度的收益与批量、算子和调用开销有关，不能宣称每种设置都加速。"
        r"B1与A1结构相同，其短测速度差也不应归因于Mosaic训练策略。")
    d.table("未融合参数量与THOP估算计算量；FLOPs按2×MACs，不是计时器实测。",["组别","参数/百万","估算GFLOPs"],[
        [k,f'{next(r for r in benchmark if r["experiment"]==k)["unfused_parameters"]/1e6:.6f}',
         f'{next(r for r in benchmark if r["experiment"]==k)["estimated_gflops"]:.4f}'] for k in ORDER])

    d.page("7 复现命令与交付")
    d.section("复现与交付")
    d.p(r"本项目以模块化脚本、YAML冻结配置、逐轮JSON/CSV和检查点哈希形成证据链。"
        r"下列目录将原始数据、派生输入、运行权重、正式结果与报告素材分开；完整代码在源码目录，"
        r"附录只给出不重新训练或推理test的只读核验核心。")
    d.add(r"""\begin{lstlisting}[language={},numbers=none]
src/task03_detection/
  audit.py, review_duplicates.py, splits.py
  smoke.py, probe.py, train.py, evaluate.py
  benchmark.py, errors.py, visualize.py
  appendix_core.py
configs/task03_detection/
  frozen.yaml, train.txt, val.txt, test.txt
  formal_proposal.yaml, FORMAL_EXECUTION.md
runs/task03/formal/{B0,B1,A1,R1}/weights/
results/task03_detection/
  formal/, evaluation/, benchmark/, errors/, features/
  FINAL_RESULTS.md, FINAL_SUMMARY.json
report/task03_detection/
  main.tex, main.pdf, figures/, report_checks.json
\end{lstlisting}""")
    d.p(r"首次运行或训练中断恢复使用同一入口，完成组校验best.pt哈希后跳过，未完成组仅从本组last.pt恢复。"
        r"不能在已有队列正常运行时再启动第二个队列。已完成test的评价入口读取缓存；"
        r"若某组test曾开始却未完成，则保留失败标记并停止，禁止静默重复评价。")
    d.add(r"""\begin{lstlisting}[language={},numbers=none]
# From repository root; Python interpreter is fixed.
& 'F:\pytorch_gpu\venv\Scripts\python.exe' -m src.task03_detection.train
& 'F:\pytorch_gpu\venv\Scripts\python.exe' -m src.task03_detection.progress
# Read-only verification; no training/test inference.
& 'F:\pytorch_gpu\venv\Scripts\python.exe' -m src.task03_detection.appendix_core
\end{lstlisting}""")
    d.p(r"正式训练没有失败尝试、NaN/Inf损失、OOM或batch自动变更。日志扫描保留9条提示："
        r"8条关于\code{half}参数的弃用提示、1条读图速度提示。"
        r"这些提示未导致本次流程失败，不将它们改写成“完全没有任何警告”；"
        r"后续升级接口需在另一次工程验证中完成，本报告不重写已冻结实验记录。")
    d.p(r"报告生成与编译是数据只读流程，不重新进行test评价。生成器读取真实记录自动填表，"
        r"保留素材来源SHA-256；编译后检查缺字、溢出、引用、段落跨页及代码符号。"
        r"逐页结构、自检结果和渲染图保存在本报告目录，便于本机答辩追溯。")

    d.page("8 总结、局限与证据来源")
    d.section("总结与后续改进")
    d.p(r"本任务在冻结去重边界下，完成4组独立100轮微调、一次统一test评价、逐类指标、"
        r"FP32/FP16纯GPU基准及固定规则的错误与特征可视化。"
        r"val最高的B0按事先规则成为代表；R1的test最高分完整保留，"
        r"但不改变代表方案。这一流程同时保留精度、成本和选择纪律，而非只展示测试最高值。")
    d.p(r"本次单变量实验没有给出“规模、分辨率或更早关闭增强必然更优”的一致结论。"
        r"A1的最佳权重来自干预前；增加分辨率的R1提高测试AP但增加训练与推理成本。"
        r"性能解释需要区分训练轨迹、被选择的检查点和最终操作点，不能把干预后的任意片段当作全部证据。")
    d.p(r"主要局限包括单随机种子、有限规模的固定验证集、官方test内部保留重复副本，以及小目标仅8个的低样本量。"
        r"密集度和框宽高比分组只是可观测代理变量，尚无遮挡、背景类别等独立标注。"
        r"中间层响应不证明因果关注，纯GPU速度也不能替代含读图和NMS的端到端部署速度。")
    d.p(r"后续应在新的开发协议内增加多种子重复与独立场景测试，检验小目标与密集实例策略，"
        r"并补充人工属性标注、置信度校准和端到端时延。"
        r"这些均为未执行方向，不回填成现有实验结果，也不利用本次test分数继续挑选参数。")
    d.add(r"\renewcommand{\refname}{参考文献与本地证据}")
    d.add(r"""\begin{thebibliography}{9}\small\raggedright
\bibitem{yolov8} Ultralytics. Explore Ultralytics YOLOv8 [EB/OL].
\newline\mbox{\url{https://docs.ultralytics.com/models/yolov8/}}，访问日期：2026-12-06。
本次实现版本为本地日志记录的8.4.226。
\bibitem{wildlife} Ultralytics. African Wildlife Dataset [EB/OL].
\newline\mbox{\url{https://docs.ultralytics.com/datasets/detect/african-wildlife/}}，
访问日期：2026-12-06。实验规模以本地冻结审计为准。
\bibitem{yolov4} Bochkovskiy A, Wang C Y, Liao H Y M.
YOLOv4: Optimal Speed and Accuracy of Object Detection [EB/OL].
arXiv:2004.10934, 2020. \newline\mbox{\url{https://doi.org/10.48550/arXiv.2004.10934}}.
\end{thebibliography}""")
    d.p(r"本地数值证据分为：audit目录中的原始审计、坐标复核与冻结摘要；formal目录中的100轮历史及消融核对；"
        r"evaluation目录中的评价锁、预测缓存、总指标与逐类表；benchmark目录中的CUDA Event原始样本；"
        r"errors与features目录中的固定样本、分组统计与响应元数据。"
        r"报告来源清单区分这些本地实验证据与上述方法背景文献。")

    d.page("附录A 核心代码（1）：选模、单位与冻结检查")
    d.add(r"\appendix")
    d.section("核心代码与中文说明")
    d.p(r"下列\code{appendix_core.py}直接导入正式流程的操作点匹配与源文件校验函数。"
        r"第一部分给出与正式训练相同的val选模规则和吞吐单位换算；第二部分只读核验四组完整轮数、"
        r"best.pt哈希、冻结阈值下的TP/FP/FN及GPU原始样本，不再进行test推理。"
        r"文件已通过\code{py_compile}，并实际执行缓存核验成功。")
    d.add(r"\lstinputlisting[firstline=1,lastline=34]{../../src/task03_detection/appendix_core.py}")
    d.p(r"第18--21行按val AP和轮次进行字典序最大化，与精确同分取较后轮次一致。"
        r"第24--26行的乘号和除号直接来自可执行源文件；输入毫秒，输出images/s。"
        r"源码与PDF使用同一文件，避免手工转写丢失赋值号、星号或逗号。")

    d.page("附录A 核心代码（2）：缓存计数、原始样本与哈希")
    d.add(r"\Needspace{5\baselineskip}\subsection*{A.1 缓存指标与计时样本核验（续）}")
    d.add(r"\lstinputlisting[firstline=35,lastline=200,firstnumber=35]{../../src/task03_detection/appendix_core.py}")
    d.p(r"操作点计数调用\code{analysis_core.operating_metrics}的同类一对一匹配，"
        r"以极小数值容差与冻结总表核对。吞吐量由保存的平均batch毫秒重新计算，"
        r"同时核对原始样本数和全体原始文件哈希；这些检查不生成新的实验分数。")
    d.page("附录A.2 实际CUDA Event计时函数")
    d.add(r"\Needspace{5\baselineskip}\subsection*{A.2 实际GPU计时函数与边界说明}")
    d.p(r"以下直接引用正式\code{benchmark.py}中的完整\code{measure}函数，不手工重写。"
        r"同文件的模型加载、融合及TF32设置在函数外执行；所需numpy、torch导入亦在原文件中。"
        r"本页用于解释已执行的8组基准，编写报告时没有重新运行GPU计时或test评价。")
    d.add(r"\lstinputlisting[firstline=12,lastline=34,firstnumber=12]{../../src/task03_detection/benchmark.py}")
    d.table("计时函数的关键边界。",["位置","语义"],[
        [r"\mbox{第14--15行}","预分配GPU输入；不计入测量"],
        [r"\mbox{第17--20行}","预热、同步并重置显存峰值"],
        [r"\mbox{第23--28行}","事件包围纯前向，最终同步后读毫秒"],
        [r"\mbox{第30--34行}","保存原始样本及统计量、allocated/reserved"]],cols=r"@{}p{0.22\textwidth}p{0.69\textwidth}@{}",size=r"\small")
    d.p(r"该函数在事件外不进行NMS、读图或主机传输；吞吐由batch数乘1000后除以平均batch毫秒得到。"
        r"CUDA Event给出对应流上前向调用边界内的时间，不是完整应用时延，也不是对所有部署后端的速度上限。"
        r"实际调用次数、预热次数、精度、输入预算及原始样本均已保存。")
    d.add(r"\end{document}")
    (REPORT/"main.tex").write_text(PREAMBLE+d.text()+"\n",encoding="utf-8")
    PROV["artifact_inventory"]={p.relative_to(ROOT).as_posix():sha(p) for p in BASE.rglob("*")
                                if p.is_file() and p.suffix.lower() in {".json",".jsonl",".csv",".md",".yaml"}}
    PROV["original_file_count"]=len(original_hashes)
    PROV["final_metrics"]=summary["test"]
    PROV["benchmark"]=benchmark
    PROV["formal_source_configuration"]=summary["experiments"]
    (REPORT/"report_provenance.json").write_text(json.dumps(PROV,ensure_ascii=False,indent=2),encoding="utf-8")
    verify_source()
    print(json.dumps({"planned_pages":len(PROV["page_plan"]),"tables":len(PROV["tables"]),
                      "selected_figures":len(PROV["figures"]),"paragraphs":len(PROV["paragraphs"]),
                      "supplementary_cases":extra},ensure_ascii=True))

if __name__=="__main__":
    main()

