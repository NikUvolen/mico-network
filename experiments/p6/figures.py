"""Static report figures from scenario-weighted estimates. No raw trial pooling."""

import argparse
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from mico_network.data_io import ROOT_DIR

NAMES = ["Prerequisite Full", "Prerequisite Strict", "Semantic Full", "Semantic Graph", "Random"]
COLORS = ["#006b64", "#1298ad", "#7054ac", "#c86521", "#576578"]
MARKERS = ["o", "D", "s", "^", "X"]
INK = "#162e44"
MUTED = "#496176"
GRID = "#dce6ec"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": GRID,
        "svg.hashsalt": "P6",
        "svg.fonttype": "none",
    }
)


def canvas(title, text, n, rect=(0.09, 0.21, 0.86, 0.54)):
    fig = plt.figure(figsize=(12, 6.6), facecolor="white")
    fig.text(
        0.055,
        0.923,
        f"P6    /    AL-CPL DATA MINING                                      {n:02d}    •    СИМУЛЯЦИЯ",
        color=COLORS[0],
        weight="bold",
        fontsize=10,
    )
    fig.text(0.055, 0.837, title, weight="bold", fontsize=20)
    fig.text(0.055, 0.783, text, color=MUTED, fontsize=11.5)
    return fig, fig.add_axes(rect)


def save(fig, out, stem, note):
    fig.text(0.055, 0.046, note, fontsize=10, color=MUTED)
    for ext in ["png", "svg"]:
        fig.savefig(out / f"{stem}.{ext}", dpi=180, metadata={"Date": None} if ext == "svg" else {})
    svg = out / f"{stem}.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)


def lines(data, out, noise=False):
    if noise:
        fig, ax = canvas(
            "Как шум ответов меняет полноту поиска",
            "Root Recall   /   8 вопросов, полный каскад. Slip и guess растут одновременно.",
            3,
        )
        table = (
            data.query("scope=='gaps' and budget==8")
            .pivot(index="mode", columns="strategy", values="root_recall")
            .loc[["A", "B05", "B10", "B15"]]
        )
        x = [0, 5, 10, 15]
        ax.set_xticks(x, ["0%", "5%", "10%", "15%"])
        ax.set_ylim(0.1, 0.601)
        ax.set_yticks(np.arange(0.1, 0.61, 0.1))
        stem = "noise"
    else:
        fig, ax = canvas(
            "Сколько корней удаётся обнаружить",
            "Root Recall   /   полный каскад без шума. Первый вопрос входит в бюджет.",
            1,
        )
        table = data.query("scope=='gaps' and mode=='A'").pivot(
            index="budget", columns="strategy", values="root_recall"
        )
        x = table.index.to_list()
        ax.set_xticks(x, [f"{i} вопросов" for i in x])
        ax.set_ylim(0.1, 0.75)
        ax.set_yticks(np.arange(0.1, 0.71, 0.1))
        ax.axvspan(7.85, 8.15, color="#edf5f5", zorder=-1)
        stem = "budget"
    for name, color, marker in zip(NAMES, COLORS, MARKERS):
        ax.plot(
            x,
            table[name],
            label=name,
            color=color,
            marker=marker,
            lw=2.6,
            ms=8,
            markeredgecolor="white",
            linestyle="--" if name == "Random" else "-",
        )
    ax.grid(axis="y", color=GRID, linewidth=0.9)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.tick_params(length=0, pad=9)
    ax.legend(loc="upper center", bbox_to_anchor=(0.49, -0.13), frameon=False, ncol=5, fontsize=10)
    save(
        fig,
        out,
        stem,
        "396 сценариев с пробелами. Сначала усреднены 20 повторов внутри каждого сценария.",
    )


def kinds(data, out):
    labels = [
        "Локальный",
        "Каскадный",
        "Два корня без общих\nпотомков",
        "Два корня с общими\nпотомками",
    ]
    kinds = ["local", "cascade", "independent", "shared"]
    table = (
        data.query("budget==8 and mode=='A' and scope in @kinds")
        .pivot(index="strategy", columns="scope", values="root_recall")
        .loc[NAMES, kinds]
    )
    fig, ax = canvas(
        "Результат зависит от типа пробела",
        "Root Recall   /   8 вопросов, полный каскад без шума. В каждой ячейке средняя доля найденных корней.",
        2,
        (0.227, 0.146, 0.72, 0.48),
    )
    cmap = mpl.colors.LinearSegmentedColormap.from_list("teal", ["#f2f7f8", "#95d7cb", "#005b54"])
    ax.imshow(table, cmap=cmap, aspect="auto", vmin=0.2, vmax=0.8)
    ax.set_xticks(range(4), labels)
    ax.xaxis.tick_top()
    ax.set_yticks(range(5), NAMES)
    ax.tick_params(length=0, pad=11)
    for i, j in np.ndindex(table.shape):
        v = table.iloc[i, j]
        ax.text(
            j,
            i,
            f"{100 * v:.1f}%".replace(".", ","),
            ha="center",
            va="center",
            fontsize=14,
            weight="bold",
            color="white" if v > 0.61 else INK,
        )
    for i in range(4):
        ax.axhline(i + 0.5, color="white", lw=3)
        ax.axvline(i + 0.5, color="white", lw=3)
    save(
        fig,
        out,
        "types",
        "Число сценариев слева направо — 18, 64, 142 и 172. Двойные пробелы составляют 314 из 396 сценариев.",
    )


def dag(data, out):
    fig, ax = canvas(
        "Что меняет добавление helpful к required",
        "Разность Root Recall в процентных пунктах   /   Prerequisite Full минус Prerequisite Strict, 8 вопросов.",
        4,
        (0.266, 0.15, 0.65, 0.56),
    )
    scopes = ["gaps", "local", "cascade", "independent", "shared", "d1", "d2", "d3+"]
    t = (
        data.query("mode=='A' and budget==8")
        .pivot(index="scope", columns="strategy", values="root_recall")
        .loc[scopes]
    )
    diff = 100 * (t[NAMES[0]] - t[NAMES[1]])
    ax.axvline(0, color=INK, lw=1)
    ax.barh(range(8), diff, color=[COLORS[0] if v >= 0 else COLORS[3] for v in diff], height=0.57)
    for i, v in enumerate(diff):
        ax.text(
            v + (0.18 if v >= 0 else -0.18),
            i,
            (f"{v:+.2f}" if v else "0").replace(".", ","),
            weight="bold",
            va="center",
            ha="left" if v >= 0 else "right",
        )
    ax.set_yticks(
        range(8),
        [
            "Все с пробелами",
            "Локальный",
            "Каскадный",
            "Два без общих потомков",
            "Два с общими потомками",
            "1 переход",
            "2 перехода",
            "3 перехода и более",
        ],
    )
    ax.set_xlim(-3, 10.8)
    ax.invert_yaxis()
    ax.tick_params(length=0, pad=6)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    save(
        fig,
        out,
        "dag",
        "Без шума. Сравнение на общих сценариях. Отрицательная разность означает преимущество Strict.",
    )


def controls(data, out):
    fig, ax = canvas(
        "Ложные гипотезы на профилях без пробелов",
        "Среднее число ложных гипотез после 8 вопросов. Оба способа используют одни и те же ответы.",
        5,
        (0.085, 0.255, 0.86, 0.47),
    )
    t = (
        data.query("scope=='control' and budget==8 and strategy=='Prerequisite Full'")
        .set_index("mode")
        .loc[["A", "B05", "B10", "B15"]]
    )
    x = np.arange(len(t))
    for k, (label, col) in enumerate(
        [("Все ошибки", "raw_false"), ("После фильтра Strict", "strict_false")]
    ):
        bars = ax.bar(
            x + (k - 0.5) * 0.33, t[col], width=0.31, label=label, color=["#becdda", COLORS[0]][k]
        )
        ax.bar_label(bars, labels=[f"{v:.2f}".replace(".", ",") for v in t[col]], padding=5)
    ax.set_ylim(0, 1.43)
    ax.set_xticks(
        x,
        [
            f"Slip {slip}%\n{100 * v:.1f}% с ошибкой".replace(".", ",")
            for slip, v in zip([0, 5, 10, 15], t.strict_any_false)
        ],
    )
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=8)
    ax.legend(frameon=False, loc="upper left")
    save(
        fig,
        out,
        "control",
        "Prerequisite Full, 396 контрольных сценариев. Хотя бы одна ошибка всегда оставляет хотя бы одну гипотезу.",
    )


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    data = pd.read_csv(ROOT_DIR / "outputs/p6/results/summary.csv").query("subset=='all'")
    lines(data, out)
    kinds(data, out)
    lines(data, out, True)
    dag(data, out)
    controls(data, out)
    fig, ax = canvas(
        "Сравнение пяти стратегий при бюджете 8",
        "Полный каскад без шума   /   396 сценариев с пробелами. Все доли и F1 указаны в процентах.",
        6,
        (0.05, 0.17, 0.9, 0.52),
    )
    ax.axis("off")
    t = data.query("scope=='gaps' and budget==8 and mode=='A'").set_index("strategy").loc[NAMES]
    t = t[["root_recall", "root_hit", "all_found", "first_capped", "outside", "strict_f1"]]
    rows = [
        [n]
        + [
            f"{v * (100 if k in [0, 1, 2, 5] else 1):.2f}".replace(".", ",")
            for k, v in enumerate(r)
        ]
        for n, r in t.iterrows()
    ]
    table = ax.table(
        cellText=rows,
        colLabels=[
            "Стратегия",
            "Root Recall",
            "Есть корень",
            "Все корни",
            "До первого*",
            "Вне зоны",
            "F1 Strict",
        ],
        bbox=[0, 0, 1, 1],
        colWidths=[0.235, 0.133, 0.137, 0.12, 0.143, 0.12, 0.112],
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    for (i, j), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor(
            INK if i == 0 else "#d7f0eb" if j == 1 else "#f0f5f8" if i % 2 else "white"
        )
        cell.set_text_props(
            color="white" if i == 0 else INK, weight="bold" if i == 0 or j == 1 else "normal"
        )
        if j == 0:
            cell.get_text().set_ha("left")
    save(
        fig,
        out,
        "main",
        "* При пропуске учтены все 8 вопросов. F1 Strict относится к гипотезам после общего фильтра.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
