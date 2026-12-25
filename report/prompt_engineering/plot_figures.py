from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch, Patch
import numpy as np

ROOT = Path(__file__).resolve().parent / "figures"
ROOT.mkdir(exist_ok=True)
font = FontProperties(fname=r"C:\Windows\Fonts\msyh.ttc")
plt.rcParams["font.family"] = font.get_name()
plt.rcParams["axes.unicode_minus"] = False
BLUE, TEAL, ORANGE, GREY, INK = "#416884", "#44877e", "#b77743", "#e4ebef", "#243948"
PALE = "#f4f7f9"


def save(fig, name):
    fig.savefig(ROOT / name, dpi=300, bbox_inches="tight", pad_inches=.13, facecolor="white")
    plt.close(fig)


def matrix(ax, labels, values, colors, title):
    ax.set_xlim(0, 3)
    ax.set_ylim(len(labels), 0)
    for y, row in enumerate(values):
        for x, value in enumerate(row):
            bg, fg, label = colors[value]
            ax.add_patch(plt.Rectangle((x+.035, y+.055), .93, .89, color=bg, ec="none"))
            ax.text(x+.5, y+.5, label, color=fg, ha="center", va="center", fontsize=9)
    ax.set_xticks([.5, 1.5, 2.5], ["V1", "V2", "V3"])
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(labels))+.5, labels)
    ax.tick_params(length=0, pad=7)
    ax.set_title(title, loc="left", pad=12, color=INK)
    for spine in ax.spines.values():
        spine.set_visible(False)


fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.5), gridspec_kw={"wspace": .47})
matrix(axes[0], ["角色", "任务", "上下文", "约束", "输出格式", "完成标准"],
       [[0,1,1],[1,1,1],[0,1,1],[0,0,1],[0,0,1],[0,0,1]],
       {0:(PALE,INK,"未明示"),1:("#d2e6ee",INK,"明示")}, "六要素覆盖")
status = {
    "P":("#d0e9e2",INK,"通过"), "H":("#f2dfcc",INK,"部分通过"),
    "N":(GREY,INK,"不适用"), "R":("#e6e2f0",INK,"待复测"),
    "U":("#e9edf1",INK,"不可判定"),
}
matrix(axes[1], ["准确性","完整性","相关性","格式正确性","稳定性","工具调用正确率","任务完成率","安全性"],
       ["HHP","PPP","HHP","NNH","RRR","UUU","PPH","NNP"],status,"八项指标判定")
save(fig, "fig1_prompt_v1_v3_matrix.png")


def canvas(size):
    fig, ax = plt.subplots(figsize=size)
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, message, edge=BLUE, fill=PALE, fontsize=10):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.009,rounding_size=.015",
                                ec=edge,fc=fill,lw=1.15))
    ax.text(x+w/2,y+h/2,message,ha="center",va="center",fontsize=fontsize,color=INK,linespacing=1.45)


def arrow(ax, start, end, color=BLUE, curve=0):
    ax.annotate("",xy=end,xytext=start,
                arrowprops={"arrowstyle":"->","color":color,"lw":1.35,
                            "connectionstyle":f"arc3,rad={curve}"})


fig, ax = canvas((10.2, 4.9))
ax.add_patch(plt.Rectangle((.012,.505),.976,.465,fill=False,ec=TEAL,ls="--",lw=1))
ax.add_patch(plt.Rectangle((.012,.026),.976,.405,fill=False,ec=BLUE,ls="--",lw=1))
box(ax,.035,.80,.93,.13,"提示词软约束   角色与目标 · 行为规范 · 异常与权限边界",TEAL,"#eaf3ef",12)
titles = ["理解意图\n补全必要信息","规划步骤\n发起工具查询","编排行程\n校验时间与预算","答复或降级\n有界重试"]
for i, name in enumerate(titles):
    x=.035+.239*i
    box(ax,x,.54,.21,.13,name,fontsize=11)
    if i<3:
        arrow(ax,(x+.216,.605),(x+.228,.605))
arrow(ax,(.50,.796),(.50,.683),TEAL)
arrow(ax,(.88,.53),(.39,.53),ORANGE,-.17)
ax.text(.64,.456,"信息不足或临时失败",ha="center",va="center",fontsize=9,color=ORANGE)
box(ax,.035,.27,.93,.13,"程序硬约束 / 工具网关   工具白名单 · 参数校验 · 状态与审计 · 拒绝未授权操作",BLUE,"#eaf0f5",11)
arrow(ax,(.38,.528),(.38,.409))
arrow(ax,(.50,.26),(.50,.206))
box(ax,.035,.055,.93,.14,"只读查询：search_attractions · get_weather · search_transport_hotel · estimate_transfer\n预算程序：calculate_budget",BLUE,"white",10)
save(fig,"fig2_travel_agent_architecture.png")

fig, (ax,bx) = plt.subplots(1,2,figsize=(10.3,4.35),gridspec_kw={"width_ratios":[1,1.38],"wspace":.43})
before=[0,0,1,1,1]
after=[1,0,0,0,0]
for i,(p,q) in enumerate(zip(before,after)):
    color=TEAL if q>p else ORANGE if q<p else BLUE
    ax.plot([0,1],[i,i],c="#e8edf1",lw=2,zorder=0)
    ax.annotate("",xy=(.85,i),xytext=(.15,i),arrowprops={"arrowstyle":"->","color":color,"lw":1.6})
    for x,v in ((0,p),(1,q)):
        ax.scatter(x,i,s=300,c=TEAL if v else "#e3ba98",zorder=3)
        ax.text(x,i,"过" if v else "部",color="white" if v else INK,ha="center",va="center",fontsize=9)
ax.set(xlim=(-.25,1.25),ylim=(4.55,-.60),xticks=[0,1],xticklabels=["TP-1.0","TP-1.1"],
       yticks=range(5),yticklabels=[f"T0{i}" for i in range(1,6)])
ax.set_title("五例判定迁移",loc="left",color=INK)
ax.legend(handles=[Patch(color=TEAL,label="通过"),Patch(color="#e3ba98",label="部分通过")],
          loc="upper center",bbox_to_anchor=(.5,-.13),frameon=False,ncol=2,fontsize=8)
original=[1310,2430,2392]
audit=[1230,2430,3012]
for i,(a,b) in enumerate(zip(original,audit)):
    for off,val,col in ((-.15,a,BLUE),(.15,b,TEAL if i!=2 else ORANGE)):
        bx.barh(i+off,val,height=.24,color=col)
        bx.text(val+34,i+off,str(val),va="center",fontsize=9,color=INK)
for i, note in enumerate(("下限差 80 元", "超上限 30 元", "补计 620 元，超上限 612 元")):
    bx.text(65,i+.37,note,fontsize=8,va="center",color=INK)
bx.axvline(2400,ls="--",c="#a05551",lw=1.1)
bx.text(2400,-.54,"2400 元上限",ha="center",color="#a05551",fontsize=8,
        bbox={"facecolor":"white","edgecolor":"none","pad":1.5})
bx.set(xlim=(0,3500),ylim=(2.48,-.69),yticks=range(3),
       yticklabels=["TP-1.0 T01\n下限","TP-1.1 T01\n上限","TP-1.1 T05\n列项 / 含门票"],xlabel="人民币 / 元")
bx.set_title("预算原答与复算",loc="left",color=INK)
bx.legend(handles=[Patch(color=BLUE,label="原报 / 已列项"),Patch(color=TEAL,label="复算"),Patch(color=ORANGE,label="补计门票")],
          loc="upper center",bbox_to_anchor=(.5,-.21),frameon=False,ncol=3,fontsize=8)
for axis in (ax,bx):
    axis.tick_params(length=0,pad=6)
    for spine in axis.spines.values():
        spine.set_visible(False)
save(fig,"fig3_regression_and_budget_audit.png")

fig, ax = canvas((10,4.65))
ax.text(.26,.95,"默认只读主链",color=BLUE,weight="bold",fontsize=12,ha="center")
ax.text(.76,.95,"独立受控写删流程",color=ORANGE,weight="bold",fontsize=12,ha="center")
ax.plot([.54,.54],[.07,.91],"--",color=ORANGE,lw=1.15)
lanes = [
    ("系统提示词","① 理解用户需求 · ⑤ 生成分析报告",""),
    ("外部工具","② 参数化查询数据库（只读账号）",""),
    ("程序代码","③ 计算销售额 · ④ 判断访问权限\n⑧ 检查 JSON 格式","⑥ 修改数据库\n重新鉴权 · 事务执行 · 审计"),
    ("人工确认机制","","⑦ 确认数据删除\n核对对象与影响范围"),
]
for i,(owner,readonly,controlled) in enumerate(lanes):
    y=.73-.208*i
    box(ax,.025,y,.16,.14,owner,BLUE,"#eaf0f5",10)
    if readonly:
        box(ax,.205,y,.31,.14,readonly,TEAL,"#eaf3ef",10)
    if controlled:
        box(ax,.568,y,.40,.14,controlled,ORANGE,"#fbf3eb",10)
    if i in (0,1):
        arrow(ax,(.36,y-.01),(.36,y-.055),TEAL)
arrow(ax,(.77,.265),(.77,.314),ORANGE)
save(fig,"fig4_sales_agent_responsibility.png")