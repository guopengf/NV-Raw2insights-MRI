"""A compact view of the offline and end-to-end paired comparisons."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D
from pilot import ROOT,GUARD


def plot(stats,ep,win):
    fontfile=Path("/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc")
    if fontfile.exists():
        plt.rcParams["font.family"]=font_manager.FontProperties(fname=fontfile).get_name()
    plt.rcParams.update({"axes.unicode_minus":False,"pdf.fonttype":3,"font.size":12,
                         "text.color":"#142b44","xtick.color":"#4c647b","ytick.color":"#193754"})
    teal="#007a7a"
    rust="#b9571c"
    gray="#52677b"
    colors=[teal,rust]
    fig=plt.figure(figsize=(14,6.25),facecolor="white")
    fig.text(.045,.916,"冻结 FlowMoDL 后，哪些改动带来了收益？",fontsize=21,weight="bold")
    fig.text(.046,.85,"18 例训练  /  5 例开发  /  R = 30、40、50  /  每例一个 6 帧 × 8 切片窗口，先按 R 平均，再按扫描等权平均",
             color=gray,fontsize=11.6)
    legend=[Line2D([0],[0],color=c,lw=0,marker="o" if i==0 else "s",markersize=8,label=n)
            for i,(c,n) in enumerate(zip(colors,["动态 Gaussian","静态 UIH"]))]
    fig.legend(handles=legend,ncol=2,frameon=False,bbox_to_anchor=(.97,.977),loc="upper right",
               columnspacing=1.3,handletextpad=.2)
    left=fig.add_axes([.163,.224,.295,.46])
    right=fig.add_axes([.623,.224,.339,.46])
    fig.text(.045,.745,"A   未采点复数残差能量降低比例 G",fontsize=14.5,weight="bold")
    fig.text(.533,.745,"B   接回末级 CG 后，逐例速度 RelErr 改善量",fontsize=14.5,weight="bold")
    for ax in (left,right):
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#dbe3ea",lw=.8,ls="--")
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="both",length=0,pad=8)
        ax.tick_params(axis="x",labelsize=10)
    names=["same","grid","coord","shuffle"]
    labels=["同帧离散核","跨帧离散核","跨帧连续核","连续核打乱坐标"]
    for i,k in enumerate(names):
        for j,method in enumerate(["gaussian","uih"]):
            val=next(x["G"] for x in stats if x["method"]==method and x["head"]==k)*100
            y=3-i+.158-j*.316
            left.barh(y,val,height=.215,color=colors[j])
            left.text(val+.012,y,f"{val:.4f}%",va="center",fontsize=10,color=colors[j])
    left.set_yticks([3,2,1,0],labels)
    left.set_ylim(-.5,3.5)
    left.set_xlim(0,.695)
    left.set_xticks([0,.2,.4,.6])
    left.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f"{x:.1f}%"))
    left.axvline(0,c=gray,lw=1)
    regions={"Aorta":"主动脉","PortalVein":"门静脉","Cerebrovascular":"脑血管"}
    reg=[]
    for n in range(1,6):
        pts=[]
        for j,method in enumerate(["gaussian","uih"]):
            r,=[x for x in ep if x["scan"]==n and x["method"]==method and x["R"]=="all" and x["name"]==win]
            v=-1e3*r["delta_relerr"]
            pts.append(v)
            if j==0:
                reg.append(f"{n:02d}   "+regions.get(r["region"],r["region"]))
        y=5-n
        right.plot(pts,[y+.11,y-.11],lw=1.1,c="#aebfcd",zorder=1)
        for j,v in enumerate(pts):
            yc=y+.11-j*.22
            right.scatter(v,yc,s=68 if j==0 else 56,marker="o" if j==0 else "s",color=colors[j],edgecolors="white",zorder=3)
            if j==0:
                right.text(v+(.10 if v>=0 else -.10),yc+.035,f"{v:+.2f}",
                           ha="left" if v>=0 else "right",va="center",fontsize=10,color=teal)
    right.axvline(0,c="#53697a",lw=1.1)
    right.set_yticks([4,3,2,1,0],reg)
    right.set_ylim(-.5,4.5)
    right.set_xlim(-2.2,2.65)
    right.set_xticks([-2,-1,0,1,2])
    fig.text(.045,.105,"G 越大，未采点预测误差越低。打乱坐标仅在推理时执行。",fontsize=10.7,color=gray)
    fig.text(.533,.105,f"（B8F − {labels[names.index(win)]}）× 1,000，正值表示速度误差降低。",fontsize=10.7,color=gray)
    fig.text(.045,.046,"本图只反映训练域内的开发窗口。每组单次训练，未用于推断独立测试集的泛化性能。",fontsize=10,color=gray)
    for ext in ("png","pdf"):
        fig.savefig(GUARD.check(ROOT/("frozen_geometry."+ext)),dpi=160)
    plt.close(fig)
