"""Draw the README figures from the CSVs in results/.

Usage (from the repo root):
    python core_ml/plot_results.py       # writes results/figures/*.png, light and dark
"""
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parent.parent / "results"
THEMES = {
    "light": dict(surface="#ffffff", text="#191919", muted="#666666", grid="#e4e4e4",
                  series=["#257de0", "#f47230", "#00b894", "#f2a600"]),
    "dark": dict(surface="#191919", text="#efefef", muted="#9c9c9c", grid="#383838",
                 series=["#338ced", "#e76624", "#00a888", "#d28e05"]),
}
MARKERS = ["o", "s", "^", "D"]           # identity never rests on colour alone
CONTEXTS = [512, 1024, 2048]
PES = [("relative", "Relative"), ("alibi", "ALiBi"), ("rope", "RoPE"), ("sinusoidal", "Sinusoidal")]
ATTENTIONS = [("sliding_window", "Sliding window"), ("vanilla", "Vanilla"), ("gqa", "GQA"),
              ("linear", "Linear")]


def read(name):
    with open(RESULTS / f"{name}.csv") as f:
        return list(csv.DictReader(f))


def style(ax, theme, title, top):
    ax.set_facecolor(theme["surface"])
    ax.set_title(title, color=theme["text"], fontsize=11, loc="left", pad=10)
    ax.set_xscale("log", base=2)
    ax.set_xticks(CONTEXTS, [f"{c:,}" for c in CONTEXTS])
    ax.minorticks_off()
    ax.set_ylim(0, top)
    ax.tick_params(colors=theme["muted"], length=0, labelsize=9)
    ax.grid(axis="y", color=theme["grid"], linewidth=1)
    ax.set_axisbelow(True)
    for side, spine in ax.spines.items():
        spine.set_visible(side == "bottom")
        spine.set_color(theme["grid"])


def line(ax, theme, i, label, values):
    ax.plot(CONTEXTS, values, color=theme["series"][i], label=label, linewidth=2,
            marker=MARKERS[i], markersize=8, markeredgecolor=theme["surface"],
            markeredgewidth=1.5, clip_on=False, zorder=5 - i)


def legend(fig, ax, theme, y):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, y), ncols=4,
               frameon=False, labelcolor=theme["text"], fontsize=9.5, handlelength=1.8)


def save(fig, theme, name, mode):
    out = RESULTS / "figures" / f"{name}_{mode}.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=160, facecolor=theme["surface"])
    plt.close(fig)
    print(out.relative_to(RESULTS.parent))


def positional(theme, mode):
    rows = [r for r in read("part3_positional") if r["kind"] == "eval"]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    style(ax, theme, "Validation perplexity by test length, trained at 512 tokens", 270)
    ax.set_xlabel("Test length (tokens)", color=theme["muted"], fontsize=9.5)
    nudge = {"relative": -8, "alibi": 8}      # these two end 3 points apart
    for i, (pe, label) in enumerate(PES):
        values = [mean(float(r["val_ppl"]) for r in rows
                       if r["pe"] == pe and int(r["context_length"]) == c) for c in CONTEXTS]
        line(ax, theme, i, label, values)
        ax.annotate(f"{label} {values[-1]:.0f}", (CONTEXTS[-1], values[-1]),
                    xytext=(11, nudge.get(pe, 0)), textcoords="offset points", va="center",
                    color=theme["text"], fontsize=9.5)
    fig.subplots_adjust(left=0.07, right=0.83, top=0.80, bottom=0.13)
    legend(fig, ax, theme, 0.995)
    save(fig, theme, "positional_extrapolation", mode)


def attention(theme, mode):
    rows = read("part2_attention")
    panels = [("val_ppl", "Validation perplexity", 1, 200),
              ("train_tok_per_s", "Training speed (thousand tokens/s)", 1000, 180),
              ("peak_memory_mb", "Peak training memory (GB)", 1000, 10)]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7))
    for ax, (column, title, scale, top) in zip(axes, panels):
        style(ax, theme, title, top)
        ax.set_xlabel("Context length (tokens)", color=theme["muted"], fontsize=9.5)
        for i, (name, label) in enumerate(ATTENTIONS):
            value = {int(r["context_length"]): float(r[column]) / scale
                     for r in rows if r["attention"] == name}
            line(ax, theme, i, label, [value[c] for c in CONTEXTS])
    fig.subplots_adjust(left=0.04, right=0.98, top=0.76, bottom=0.15, wspace=0.18)
    legend(fig, axes[0], theme, 0.995)
    save(fig, theme, "attention_tradeoffs", mode)


if __name__ == "__main__":
    plt.rcParams["font.family"] = "sans-serif"
    for mode, theme in THEMES.items():
        positional(theme, mode)
        attention(theme, mode)
