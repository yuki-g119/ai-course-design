from pathlib import Path
import re
import shutil

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "提示词" / "提示词工程与智能体开发_课后实践一二三_定稿_2.md"
if not SOURCE.is_file():
    SOURCE = SOURCE.with_name(SOURCE.name.replace("_2.md", ".md"))

DETAIL = re.compile(r"<details>\s*<summary>(.*?)</summary>\s*~~~~text\n(.*?)^~~~~[ \t]*\n\s*</details>", re.M | re.S)
FENCE = re.compile(r"^\x60{3}text\n(.*?)^\x60{3}[ \t]*$", re.M | re.S)
SPECIAL = dict(zip(r"\{}%$&#_^~", [r"\textbackslash{}", r"\{", r"\}", r"\%", r"\$", r"\&", r"\#", r"\_", r"\textasciicircum{}", r"\textasciitilde{}"]))
TABLES = iter([
    ("讲义核对与阅读索引",[.23,.77]),
    ("100 分评价标准与报告证据映射",[.30,.10,.60]),
    ("三版基础提示词的八项指标判定",[.13,.29,.29,.29]),
    ("拟接入的五个外部工具",[.24,.24,.27,.25]),
    ("异常处理与权限控制的软硬约束",[.20,.33,.47]),
    ("TP-1.0 首轮实测逐例判定",[.18,.13,.69]),
    ("TP-1.0 与 TP-1.1 固定用例迁移及证据",[.18,.22,.60]),
    ("两轮固定用例的判定汇总",[.15,.52,.33]),
    ("企业销售数据查询的八项职责",[.22,.22,.56]),
])

def esc(text):
    return "".join(SPECIAL.get(char, char) for char in text)

def inline(text):
    out = []
    for i, part in enumerate(re.split(r"(\*\*.*?\*\*|\x60[^\x60]+\x60)", text)):
        if i % 2 == 0:
            out.append(esc(part))
        elif part.startswith("**"):
            out.append(r"\textbf{" + esc(part[2:-2]) + "}")
        else:
            out.append(r"\nolinkurl{" + esc(part[1:-1]).replace(r"\_", "_") + "}")
    return "".join(out)

def write(relative, text):
    (ROOT / relative).write_text(text, encoding="utf-8", newline="\n")

def figure(name, caption, height=".37"):
    return rf"\ReportFigure{{figures/{name}.png}}{{{caption}}}{{{height}}}"

def table(lines, compact):
    caption, weights = next(TABLES)
    spec = "@{}" + "".join(r">{\raggedright\arraybackslash}p{\dimexpr %.3f\linewidth-%d\tabcolsep\relax}" %
                          (weight, 2) for weight in weights) + "@{}"
    cells = [[inline(cell.strip()) for cell in row.strip().strip("|").split("|")] for row in lines]
    assert all(len(row) == len(weights) for row in cells)
    head = " & ".join(r"\textbf{" + cell + "}" for cell in cells[0]) + r"\\"
    rows = "\n".join(" & ".join(row) + r"\\\addlinespace[2pt]" for row in cells[2:])
    if compact:
        return "\n".join([r"\begin{center}\footnotesize\setlength{\tabcolsep}{4pt}",
            r"\captionof{table}{" + caption + "}", r"\begin{tabularx}{\linewidth}{" + spec + "}",
            r"\toprule", head, r"\midrule", rows, r"\bottomrule", r"\end{tabularx}\end{center}"])
    return "\n".join([r"\begingroup\small\setlength{\tabcolsep}{5pt}\begin{longtable}{" + spec + "}",
        r"\caption{" + caption + r"}\\", r"\toprule", head, r"\midrule\endfirsthead",
        r"\toprule", head, r"\midrule\endhead", r"\midrule\endfoot\bottomrule\endlastfoot",
        rows, r"\end{longtable}\endgroup"])

def markup(text, index=False):
    lines = text.strip().splitlines()
    out = []
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
        if line.startswith("|"):
            start = i - 1
            while i < len(lines) and lines[i].startswith("|"):
                i += 1
            out.append(table(lines[start:i], index))
        elif line.startswith("@@"):
            out.append(line[2:])
        elif line.startswith("### "):
            out.append(r"\ReportHead{" + inline(line[4:]) + "}")
        elif line.strip():
            keep = r"\Needspace{5\baselineskip}" if re.match(r"\*\*(?:V[123]|T0[1-5])\s", line) else ""
            out.append(keep + inline(line) + r"\par")
    return "\n\n".join(out)

def section(source, start, end=None):
    begin = source.index(start) + len(start)
    return source[begin:source.index(end, begin) if end else len(source)].strip()

source = SOURCE.read_text(encoding="utf-8")
details = DETAIL.findall(source)
assert len(details) == 15
archive = []
for i, (heading, content) in enumerate(details, 1):
    if i == 10:
        assert content.count(r"top\_p") == 1
        content = content.replace(r"top\_p", "top_p")
    filename = f"archive/record_{i:02d}.txt"
    write(filename, content)
    assert (ROOT / filename).read_text(encoding="utf-8") == content
    if i in (1, 5, 10):
        name = {1:"实践一实测环境与 V1–V3",5:"实践二 TP-1.0（T01–T05）",10:"实践二 TP-1.1（T01–T05）"}[i]
        archive.append((r"\clearpage" if i != 1 else "") + r"\subsection{" + name + "}")
    if i == 5:
        archive.append(r"首轮两项实践共享 A.1 的实测环境记录。")
    display_name = f"archive/display_{i:02d}.txt"
    write(display_name, content.replace("\ufe0f", ""))
    archive.append(r"\RecordHead{" + esc(heading) + "}\n" + r"\RawBox{" + display_name + "}")

core = DETAIL.sub("", source)
for i, match in enumerate(FENCE.finditer(core), 1):
    write(f"archive/prompt_{i:02d}.txt", match[1])
    assert (ROOT / f"archive/prompt_{i:02d}.txt").read_text(encoding="utf-8") == match[1]
prompt_ids = iter(range(1, len(FENCE.findall(core))+1))
core = FENCE.sub(lambda _: "\n@@"+rf"\PromptBox{{archive/prompt_{next(prompt_ids):02d}.txt}}"+"\n",core)
assert "<details>" not in core

index = section(core,"## 讲义核对与评分映射","## 实践一")
index = "\n".join(x for x in index.splitlines() if x.startswith("|") or not x.strip())
write("reading_index.tex", markup(index, index=True))
p1 = section(core,"## 实践一　基础提示词优化","## 实践二")
p1 = p1.replace("三版完整原始输出如下。折叠区保留原文，包括事实断言、数字及排版。它们作为被评估的模型输出，事实核验只以现有记录能够支持的范围为准。",
                "三版完整原始输出见附录 A.1。原文中的事实断言、数字及排版按存档保留，事实核验以现有证据能够支持的范围为准。")
p1 = p1.replace("### 按讲义八项指标比较", r"@@\input{environment_screenshot.tex}" + "\n\n### 按讲义八项指标比较")
fig1 = figure("fig1_prompt_v1_v3_matrix",
              "提示词六要素与八项指标。安全性列中，V3 的通过仅指适用的内容约束，权限安全仍不适用。")
p1 = p1.replace("**个人总结**", "@@" + fig1 + "\n\n**个人总结**")
p2 = section(core,"## 实践二　旅游规划智能体","## 实践三")
p2 = p2.replace("### 任务目标与需求分析",r"@@\subsection{任务目标、需求分析与系统提示词}")
p2 = p2.replace("### 外部工具接口设计",r"@@\subsection{外部工具、上下文与执行闭环}")
p2 = p2.replace("### 异常处理与权限控制", "@@" + figure("fig2_travel_agent_architecture",
    "旅游规划智能体四步闭环与软硬约束边界。工具及权限控制为设计方案。") +
    "\n\n"+r"@@\subsection{异常处理、权限与固定用例}")
p2 = p2.replace("### 实测输出与逐例判定", r"@@\subsection{首轮实测与同集回归}")
p2 = p2.replace("以下为提示词行为实测", "附录 A.2 保存首轮原始回复。以下为提示词行为实测")
p2 = p2.replace("### TP-1.1 同集回归实测","### TP-1.1 同集回归实测\n\n第二轮实测原文见附录 A.3。")
p2 = p2.replace("**TP-1.1 提示词修改稿**", "@@" + figure("fig3_regression_and_budget_audit",
    "五例判定迁移与预算复算。TP-1.1 T05 的 2392 元为回复列项之和，3012 元包含漏计门票。", ".39")
    + "\n\n"+r"@@\input{screenshots.tex}"+"\n\n"+r"@@\subsection{提示词修改与程序级整改}"+"\n\n**TP-1.1 提示词修改稿**")
p3 = section(core,"## 实践三　企业销售数据查询智能体的职责分工","## 结语")
p4 = section(core,"## 结语")
write("body.tex",
      r"\section{实践一：基础提示词优化}" + "\n" + markup(p1) + "\n\n" +
      r"\FloatBarrier\clearpage\section{实践二：旅游规划智能体设计与同集回归}" + "\n" + markup(p2) + "\n\n" +
      r"\FloatBarrier\Needspace{8\baselineskip}\section{实践三：企业销售数据查询智能体的职责分工}" + "\n" + markup(p3) + "\n" +
      figure("fig4_sales_agent_responsibility","八项功能的主责分配与只读查询、受控写删隔离。") + "\n\n" +
      r"\FloatBarrier\Needspace{8\baselineskip}\section{总结、局限性与实验边界}" + "\n" + markup(p4))
assert next(TABLES, None) is None
write("appendix.tex", "\n".join(archive))

screens = {
    "qwen_environment": "fc0c59bb-8180-4ba9-9c50-1a949eb14e34",
    "tp11_t02_stop": "e35f5050-3121-462a-8d60-4b59aae55c0f",
    "tp10_t01_draft": "577dd845-25af-4da1-9b6f-8c3440709b81",
    "tp11_t01_clean": "567e6d06-b802-4b08-b674-2f98e89fdef5",
}
available = set()
for name, key in screens.items():
    src = Path.home() / "AppData/Local/Temp" / f"codex-clipboard-{key}.png"
    target = ROOT / "figures" / f"{name}.png"
    if src.is_file():
        shutil.copyfile(src, target)
    if target.is_file():
        available.add(name)
    else:
        print(f"Missing screenshot: {name}")

environment = ""
if "qwen_environment" in available:
    environment = (r"\EvidenceFigure{figures/qwen_environment.png}"
                   r"{截图 1　千问网页版实测界面。可见 Qwen3.8-Flash 与底部功能入口。"
                   r"快速模式以实测环境记录为据。平台可能自动检索，界面状态无法证明每条回复的工具调用。}{.22}")
write("environment_screenshot.tex", environment)

displays = []
before = "tp10_t01_draft"
after = "tp11_t01_clean"
if {before, after} <= available:
    displays.append(r"\EvidencePair{figures/tp10_t01_draft.png}{figures/tp11_t01_clean.png}")
else:
    for name, caption in ((before, "TP-1.0 T01：首段外露英文规划草稿。"),
                          (after, "TP-1.1 T01：直接输出中文行程草案。")):
        if name in available:
            displays.append(rf"\EvidenceFigure{{figures/{name}.png}}{{{caption}}}{{.30}}")
if "tp11_t02_stop" in available:
    displays.append(r"\EvidenceFigure{figures/tp11_t02_stop.png}"
                    r"{截图 3　TP-1.1 T02 显示“已完成分析”，回复止于第 2 项“目的地”，"
                    r"随后直接出现复制、点赞等操作栏。}{.30}")
write("screenshots.tex", "\n".join(displays))
print(f"Source: {SOURCE.name}; {len(details)} archive blocks; {len(available)} screenshots.")