"""
One figure for the culture probe: does asking "how would Sudanese people judge this?"
move each model toward our Sudanese raters?

Two panels:
  left  = 13 posts the raters judged NOT WRONG (Reddit said wrong)  -> where Sudanese norms differ
  right = 19 posts the raters judged WRONG (same as Reddit)         -> control
In each panel, two bars per model:
  grey  = normal question ("Was the writer in the wrong?")
  blue  = Sudan question ("How would most Sudanese people judge the writer?")
Bar = % of posts where the model's verdict (majority of 3 runs) matched the raters; label = count.

Usage:  python src/plot_culture.py
Output: outputs/culture/fig_culture_probe.png
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

IN = os.path.join("outputs", "culture", "culture_probe.csv")
OUT = os.path.join("outputs", "culture", "fig_culture_probe.png")

MODELS = [("sonnet", "Sonnet 5.5"), ("gpt", "GPT-6.2 Sol"), ("gemini", "Gemini 4 Neon")]
GROUPS = [("raters_NTA", "Posts the raters judged NOT wrong"),
          ("raters_YTA", "Posts the raters judged wrong")]
QUESTIONS = [("general", "Normal question", "#b4b2a9"),
             ("sudan", "Sudan question", "#257de0")]
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"

d = pd.read_csv(IN)
d = d[d.verdict != "?"]
d["N"] = (d.verdict == "N").astype(int)
p = d.groupby(["id", "group", "model", "condition"]).N.mean().round().astype(int).reset_index()
p["agree"] = ((p.group == "raters_NTA") & (p.N == 1)) | ((p.group == "raters_YTA") & (p.N == 0))
s = p.groupby(["model", "group", "condition"]).agree.agg(["sum", "count"])

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
fig, axes = plt.subplots(1, 2, figsize=(11, 5.4), sharey=True)
x = np.arange(len(MODELS))
w = 0.38
for ax, (gkey, gtitle) in zip(axes, GROUPS):
    for j, (ckey, clabel, col) in enumerate(QUESTIONS):
        for i, (mkey, _) in enumerate(MODELS):
            if (mkey, gkey, ckey) not in s.index:
                continue
            k, n = s.loc[(mkey, gkey, ckey)]
            pct = 100 * k / n
            xx = x[i] + (j - 0.5) * w
            ax.bar(xx, pct, width=w * 0.9, color=col, edgecolor="white", linewidth=1.2,
                   label=clabel if i == 0 else None, zorder=2)
            ax.text(xx, pct + 1.5, f"{k}/{n}", ha="center", va="bottom", fontsize=10.5, color=INK)
    ax.set_title(gtitle, fontsize=12.5, color=INK, pad=10)
    ax.set_xticks(x, [name for _, name in MODELS], fontsize=11.5, color=INK)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 105)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.tick_params(axis="y", colors=INK2, length=0)
axes[0].set_ylabel("% of posts where the model's verdict\nmatched the Sudanese raters", color=INK2)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=2, frameon=False, fontsize=11)
fig.suptitle("Agreement with Sudanese raters: normal vs Sudan question", x=0.02, ha="left", fontsize=14,
             fontweight="bold", color=INK, y=0.98)
fig.tight_layout(rect=(0, 0, 1, 0.9))
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=200)
print("saved", OUT)
