"""Reproduce the article figures from three frozen records with Matplotlib.

Run python plot_article.py OUTPUT_DIRECTORY from the extracted supplement.
No study script, gallery, network resource, model or participant table is used.
"""
import csv
from fractions import Fraction
import json
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BASE = Path(__file__).resolve().parent
INK = "#142336"
AXIS = "#364654"
GRID = "#C5CFD6"
SERIES = (
    ("all", "Total", INK, "o", "-"),
    ("low", "Lower class", "#17599C", "s", (0, (4.3, 2.2))),
    ("high", "Upper class", "#BE510A", "^", (0, (1.12, 1.6))),
)
UNIT = "1,000 × variance change (items²)"
STYLE = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 9, "axes.labelsize": 9.2, "axes.labelcolor": INK,
    "text.color": INK, "axes.edgecolor": AXIS, "axes.linewidth": .65,
    "xtick.color": AXIS, "ytick.color": AXIS, "axes.labelpad": 5,
    "axes.spines.right": False, "axes.spines.top": False,
    "xtick.major.width": .65, "ytick.major.width": .65,
    "xtick.major.size": 3, "ytick.major.size": 3,
    "pdf.fonttype": 42, "ps.fonttype": 42, "pdf.use14corefonts": False,
    "ps.useafm": False, "savefig.transparent": False, "savefig.bbox": None,
}


def read(name):
    return json.loads((BASE / "records" / (name + ".json")).read_bytes())


def value(rows, figure, group, x, key, fraction):
    number = Fraction(*fraction)
    scaled = float(number) * 1000
    rows.append([figure, group, x, key, number.numerator, number.denominator, scaled])
    return scaled


def signed(x, digits=4):
    return "0" if x == 0 else f"{x:+.{digits}f}".replace("-", "−")


def save(fig, out, n):
    for fmt in ("pdf", "eps"):
        fig.savefig(out / f"Fig{n}.{fmt}", format=fmt, facecolor="white",
                    metadata={"Creator": "Matplotlib"})
    plt.close(fig)


def key(fig, lines):
    handles = []
    for _, label, color, marker, dash in SERIES:
        handles.append(Line2D([], [], label=label, color=color, lw=1.65,
                              ls=dash if lines else "none",
                              marker=None if lines else marker,
                              markersize=5.5, markeredgewidth=.45))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.52, 1),
               frameon=False, borderaxespad=.22, ncol=3, columnspacing=1.8,
               handlelength=2.6 if lines else 1.1, handletextpad=.6, fontsize=9)


def tradeoff(out, rows):
    optima = read("MINIMAX")["3"]
    joint = read("TRADEOFF")["three"]
    p = Fraction(*joint["overall_policy_weight"]["fraction"])
    fig, ax = plt.subplots(figsize=(119/25.4, 79/25.4))
    fig.subplots_adjust(left=.133, right=.949, bottom=.184, top=.855)
    ax.set_axisbelow(True)
    ax.grid(axis="y", lw=.43, color=GRID)
    ax.axhline(0, color=AXIS, lw=.87, zorder=1.6)
    for name, _, color, _, dash in SERIES:
        start_a = value(rows, 1, "A", 1, name, optima[name]["all"]["fraction"])
        start_b = value(rows, 1, "B", 0, name, optima[name]["high"]["fraction"])
        # The class-conditional means match. Variance is affine along this segment.
        ax.plot([0, 1], [start_b, start_a], color=color, ls=dash, linewidth=1.65)
    worst = value(rows, 1, "joint", str(p), "worst", joint["gaps"][0]["fraction"])
    assert joint["gaps"][0]["fraction"] == joint["gaps"][2]["fraction"]
    ax.set(xlim=(0, 1), ylim=(-8.4, 2.95), xlabel="Probability of choosing lottery A",
           ylabel=UNIT, yticks=[-8, -6, -4, -2, 0, 2])
    ax.set_xticks([0, .25, .5, .75, 1], ["0 (B)", "0.25", "0.50", "0.75", "1 (A)"])
    ax.plot([float(p)]*2, [-8.4, worst], color="#536473", lw=.83, ls=(0, (3, 2.5)))
    ax.plot(float(p), worst, "o", ms=6.5, mfc="white", mec=INK, mew=1.35, zorder=5)
    ax.text(float(p)+.034, -5.57, f"Minimax weight {float(p):.4f}",
            va="center", weight="bold", fontsize=8.8)
    ax.text(float(p)+.034, -6.53, "Worst change " + signed(worst, 3),
            va="center", fontsize=8.8)
    key(fig, True)
    save(fig, out, 1)


def waves(out, rows):
    estimates = read("TRANSFER")
    fig, axes = plt.subplots(1, 2, figsize=(119/25.4, 74/25.4))
    fig.subplots_adjust(left=.118, right=.98, top=.773, bottom=.19, wspace=.255)
    for i, (ax, seats) in enumerate(zip(axes, ("3", "5"))):
        ax.set_ylim(4.51, .49)
        ax.set_xlim(-2.18, 2.18)
        ax.set_xticks([-2, -1, 0, 1, 2], ["−2", "−1", "0", "+1", "+2"])
        ax.set_yticks([1, 2, 3, 4], ["1", "2", "3", "4*" if i else "4"])
        ax.tick_params(axis="y", length=0, pad=5)
        ax.spines["left"].set_visible(False)
        ax.text(0, 1.065, "ab"[i], transform=ax.transAxes, fontweight="bold", fontsize=10)
        ax.text(.5, 1.065, ["Three seats", "Five seats"][i], transform=ax.transAxes,
                ha="center", fontsize=9.3, weight="bold")
        ax.axvline(0, color=AXIS, lw=.83, zorder=1)
        for y in (1.5, 2.5, 3.5):
            ax.axhline(y, color=GRID, lw=.5, zorder=0)
        for j, (endpoint, _, color, marker, _) in enumerate(SERIES):
            for wave in "1234":
                record = estimates[seats][wave]
                assert record["blocks"] == (8 if seats == "5" and wave == "4" else 10)
                pair = record[endpoint]["paired"]["joint"]["fractions"]
                if pair[0] != pair[1]:
                    raise ValueError("The record requires an interval, not a single point")
                x = value(rows, 2, seats+" seats", wave, endpoint, pair[0])
                y = int(wave)+(j-1)*.255
                # Only categorical offsets. Horizontal positions are the unjittered estimates.
                ax.plot(x, y, ls="none", marker=marker, color=color, zorder=3,
                        markersize=(5.2, 4.8, 5.7)[j], mew=.43)
                # Mark every value that is very close to zero on this common scale.
                if abs(x) < .1:
                    side = -1 if x < 0 else 1
                    ax.annotate(signed(x), xy=(x, y), xytext=(side*6, 0),
                                textcoords="offset points", color=color, fontsize=8.25,
                                ha="right" if side < 0 else "left", va="center")
    axes[0].set_ylabel("Worker wave")
    fig.text(.55, .026, UNIT, va="bottom", ha="center", fontsize=9.2)
    key(fig, False)
    save(fig, out, 2)


def main(out):
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    with mpl.rc_context(STYLE):
        tradeoff(out, rows)
        waves(out, rows)
    with (out / "plot-data.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["figure", "lottery_or_panel", "weight_A_or_wave", "endpoint",
                         "delta_numerator", "delta_denominator", "plotted_thousandths"])
        writer.writerows(rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else BASE / "rendered")
