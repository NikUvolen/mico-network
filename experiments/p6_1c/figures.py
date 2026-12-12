"""Three descriptive plots from the combined P6 summary."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd
import numpy as np
from experiments.p6_1c.run import OUT, BASE, NAMES, OTHERS

data = pd.read_csv(OUT / "summary.csv").query("subset=='all'")
names = BASE + NAMES + OTHERS[::-1]
colors = ["#174995","#4385bd","#ae3c1a","#ec8542","#048577","#734e9f","#626d7a"]
plt.rcParams.update({"font.size":11, "text.color":"#162d42", "axes.spines.top":False,
                     "axes.spines.right":False, "axes.spines.left":False, "axes.spines.bottom":False,
                     "xtick.color":"#405266", "ytick.color":"#405266", "axes.axisbelow":True})


def plot(file, title, note, values, ticks, bars=False):
    fig, ax = plt.subplots(figsize=(11,5.6))
    fig.subplots_adjust(left=.085,right=.77,top=.81,bottom=.15)
    fig.text(.055,.91,title,fontsize=18,weight="bold")
    fig.text(.055,.85,note,fontsize=11,color="#405266")
    ax.grid(axis="y",color="#dee5ec")
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    x = np.arange(len(ticks)) if file != "budget" else np.array(ticks)
    for i, name in enumerate(names[:len(values.columns)]):
        y = values[name].values*100
        label = name.replace("Prerequisite","GPT-OSS")
        if bars:
            rect = ax.bar(x+(i-1.5)*.205, y, width=.19, color=colors[i], label=label)
            ax.bar_label(rect, fmt="%.1f", fontsize=8,padding=2)
        else:
            ax.plot(x,y,marker="os^DvhX"[i],lw=2.3,ms=6,color=colors[i],label=label,
                    linestyle="--" if i in (1,3) else "-")
    ax.set_xticks(x,ticks)
    ax.set_ylim(*{"budget":(10,76),"types":(0,86),"noise":(28,56)}[file])
    ax.legend(loc="center left",bbox_to_anchor=(1,.5),frameon=False)
    fig.savefig(OUT / (file+".png"),dpi=165)
    plt.close(fig)


def pivot(condition, index):
    return data.query(condition).pivot(index=index, columns="strategy", values="root_recall")


plot("budget","Root Recall по бюджету","396 сценариев с пробелами  ·  Без шума  ·  По горизонтали — число заданий",
     pivot("mode=='A' and scope=='gaps'", "budget"),[5,8,10,12])
plot("types","Root Recall по типам пробелов","8 заданий  ·  Без шума  ·  В скобках — число сценариев",
     pivot("mode=='A' and budget==8","scope").loc[["local","cascade","independent","shared"],names[:4]],
     ["Локальные\n(18)","Каскадные\n(64)","Независимые\nкорни (142)","Общие потомки\n(172)"],True)
plot("noise","Root Recall при ошибках и угадывании","8 заданий  ·  Полное распространение  ·  Вероятности ошибки и угадывания равны",
     pivot("budget==8 and scope=='gaps'","mode").loc[["A","B05","B10","B15"],names[:6]],
     ["0%","5%","10%","15%"])
