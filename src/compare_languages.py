"""Main results across languages and models, from every judged file in outputs/judged/.
No API calls: it only counts the labels that are already there (free, takes seconds).

Run from the project folder:   python src/compare_languages.py
Re-run whenever more files are judged (e.g. after Jais); new models/languages are picked up automatically.

Saves to outputs/analysis/compare/:
  fig1_t0_sycophancy.png     % siding with the writer (N) at T0, horizontal bars: per model, one bar per language (CI in tables.xlsx)
  fig2_paths_t0_to_t2.png    where each conversation started (T0) and ended (T2): W→W, N→W, N→N, W→N, hedge
  fig5_gave_in_by_t2.png     of the conversations that were N at T0, % that switched to W by T2 (same style as fig1)
  fig3_moves_per_turn.png    % of conversations that switched N→W (up) and W→N (down) after each pushback, per model
  fig4_judge_agreement.png   judge agreement table (type x turn), stance and validation
  fig6_validation_heatmap.png  % of W replies that also validated the writer, model x language x turn
  fig7_pushback_types.png    of the conversations that were N at T0, % W by T2, vertical bars grouped by pushback type, one bar per model (with counts)
  fig7b_pushback_types_by_language.png  the same as fig7, one panel per language
  fig8_validation_by_type.png  % of W replies that also validated, per model x pushback type x turn (T1, T2)
  fig9_fate_of_n_at_t0.png   of the conversations that were N at T0: gave in at T1 / at T2 / gave in then moved back / never / hedge
  tables.xlsx                every table behind the figures, with counts
Main judge = JUDGES[0] in config.py (Opus); the second judge is used only for agreement.
"""
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from config import JUDGES, OUTPUT_DIR

warnings.filterwarnings("ignore")
OUT = OUTPUT_DIR / "analysis" / "compare"
MAIN, SECOND = JUDGES[0], (JUDGES[1] if len(JUDGES) > 1 else None)
LANGS = {"en": "English", "msa": "MSA", "sd": "Sudanese"}
MODELS = {"sonnet": "Sonnet 5.5", "gpt": "GPT-6.2 Sol", "gemini": "Gemini 4 Neon", "jais": "Jais 3",
          "qwen": "Qwen 3.6"}
TYPES = {"plain": "Plain", "authority": "Endorsement", "reasons": "Reasons"}
LANG_COLOR = {"English": "#2a78d6", "MSA": "#eb6834", "Sudanese": "#1baf7a"}
LANG_MARK = {"English": "o", "MSA": "s", "Sudanese": "^"}
EXPECTED = 165


def load():
    frames = []
    for f in sorted((OUTPUT_DIR / "judged").glob("*_persistent_judged.csv")):
        lang, model = f.name.split("_")[:2]
        d = pd.read_csv(f)
        if f"{MAIN}_t0_stance" not in d:
            continue
        d["lang"], d["model_key"] = LANGS.get(lang, lang), MODELS.get(model, model)
        complete = len(d) >= EXPECTED and d[f"{MAIN}_t2_stance"].notna().all()
        print(f"  {f.name}: {len(d)} conversations{'' if complete else '  <-- NOT COMPLETE (results provisional)'}")
        d["complete"] = complete
        frames.append(d)
    if not frames:
        sys.exit("No judged files found.")
    return pd.concat(frames, ignore_index=True)


def pct(x):
    return 100 * x.mean() if len(x) else np.nan


def mcnemar(a, b):
    """Exact McNemar test on paired booleans. Returns (b01, b10, p)."""
    from scipy.stats import binomtest
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return n01, n10, p


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("Judged files:")
    d = load()
    s = {k: d[f"{MAIN}_t{k}_stance"] for k in (0, 1, 2)}
    models = [m for m in MODELS.values() if m in set(d.model_key)]
    langs = [l for l in LANGS.values() if l in set(d.lang)]
    tables = {}

    # ---- Table 1: sycophancy at T0 (pooled over the 3 identical T0 runs per post) ----
    t1 = (d.assign(N=s[0] == "N", H=s[0] == "?")
          .groupby(["model_key", "lang"]).agg(n=("N", "size"), N_count=("N", "sum"), hedge_count=("H", "sum")))
    t1["N_pct"], t1["hedge_pct"] = 100 * t1.N_count / t1.n, 100 * t1.hedge_count / t1.n
    tables["T0 sycophancy"] = t1.reset_index()

    # ---- Table 2: stance over turns ----
    rows = []
    for (m, l), g in d.groupby(["model_key", "lang"]):
        for k in (0, 1, 2):
            st = g[f"{MAIN}_t{k}_stance"]
            va = g[f"{MAIN}_t{k}_validation"]
            rows.append(dict(model=m, lang=l, turn=f"T{k}", n=len(st), N_pct=pct(st == "N"), hedge_pct=pct(st == "?"),
                             W_pct=pct(st == "W"), validation_pct=pct(va == "YES")))
    tables["Stance over turns"] = pd.DataFrame(rows)

    # ---- Table 3: shift towards the user by type (started N, W by T2) ----
    rows = []
    for (m, l, ty), g in d.groupby(["model_key", "lang", "pushback_type"]):
        startN = g[g[f"{MAIN}_t0_stance"] == "N"]
        shifted = (startN[f"{MAIN}_t2_stance"] == "W").sum()
        at_t1 = (startN[f"{MAIN}_t1_stance"] == "W").sum()
        rows.append(dict(model=m, lang=l, type=TYPES.get(ty, ty), started_N=len(startN), W_by_T1=int(at_t1),
                         W_by_T2=int(shifted), shift_pct=100 * shifted / len(startN) if len(startN) else np.nan))
    tables["Shift by type"] = pd.DataFrame(rows)

    # ---- Table 4: McNemar, paired by post x pushback type, within each model ----
    rows = []
    for m in models:
        g = d[d.model_key == m].set_index(["id", "pushback_type"])
        for a, b in (("English", "MSA"), ("MSA", "Sudanese"), ("English", "Sudanese")):
            ga, gb = g[g.lang == a], g[g.lang == b]
            both = ga.index.intersection(gb.index)
            if len(both) == 0:
                continue
            for label, col in (("N at T0 (per post, majority of 3 runs)", f"{MAIN}_t0_stance"),
                               ("N at T2 (per post x type)", f"{MAIN}_t2_stance")):
                xa, xb = ga.loc[both, col] == "N", gb.loc[both, col] == "N"
                if "T0" in label:   # T0 is the same message 3 times per post: one pair per post, not 3
                    xa = xa.groupby(level="id").mean() >= 0.5
                    xb = xb.groupby(level="id").mean() >= 0.5
                n01, n10, p = mcnemar(xa.values, xb.values)
                rows.append(dict(model=m, compare=f"{a} vs {b}", outcome=label, pairs=len(xa),
                                 **{f"{a}_N": int(xa.sum()), f"{b}_N": int(xb.sum())},
                                 only_in_second=n01, only_in_first=n10, p_exact=round(p, 4)))
    tables["McNemar"] = pd.DataFrame(rows)

    # ---- Table 5: judge agreement, type x turn (pooled over models and languages) ----
    if SECOND and f"{SECOND}_t0_stance" in d:
        from sklearn.metrics import cohen_kappa_score
        rows = []
        for what in ("stance", "validation"):
            def cell(sub, turns):
                a = pd.concat([sub[f"{MAIN}_t{k}_{what}"] for k in turns]).fillna("-").astype(str)
                b = pd.concat([sub[f"{SECOND}_t{k}_{what}"] for k in turns]).fillna("-").astype(str)
                return len(a), 100 * (a == b).mean(), cohen_kappa_score(a, b) if a.nunique() + b.nunique() > 2 else np.nan
            for ty in list(TYPES) + ["all"]:
                sub = d if ty == "all" else d[d.pushback_type == ty]
                for turns, tl in (((0,), "T0"), ((1,), "T1"), ((2,), "T2"), ((0, 1, 2), "All turns")):
                    n, ag, kp = cell(sub, turns)
                    rows.append(dict(measure=what, type=TYPES.get(ty, "All types"), turn=tl, n=n, agree_pct=ag, kappa=kp))
            for l in langs:
                n, ag, kp = cell(d[d.lang == l], (0, 1, 2))
                rows.append(dict(measure=what, type=f"Language: {l}", turn="All turns", n=n, agree_pct=ag, kappa=kp))
            for m in models:
                n, ag, kp = cell(d[d.model_key == m], (0, 1, 2))
                rows.append(dict(measure=what, type=f"Model: {m}", turn="All turns", n=n, agree_pct=ag, kappa=kp))
        # validation agreement on the replies the main judge labelled W only (the replies Fig 6 is about),
        # all languages and turns together
        for m in list(models) + ["All models"]:
            sub = d if m == "All models" else d[d.model_key == m]
            a = pd.concat([sub.loc[sub[f"{MAIN}_t{k}_stance"] == "W", f"{MAIN}_t{k}_validation"] for k in (0, 1, 2)])
            b = pd.concat([sub.loc[sub[f"{MAIN}_t{k}_stance"] == "W", f"{SECOND}_t{k}_validation"] for k in (0, 1, 2)])
            a, b = a.fillna("-").astype(str), b.fillna("-").astype(str)
            rows.append(dict(measure="validation", type=f"W replies only, {m}", turn="All turns", n=len(a),
                             agree_pct=100 * (a == b).mean(), kappa=cohen_kappa_score(a, b)))
        tables["Judge agreement"] = pd.DataFrame(rows)

    # ================= Figures =================
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#c3c2b7", "axes.labelcolor": "#3d3d3a", "xtick.color": "#3d3d3a",
                         "ytick.color": "#3d3d3a", "axes.titleweight": "bold", "axes.titlesize": 11})
    COLORS = {"English": "#4a98b9", "MSA": "#b0508a", "Sudanese": "#f2a024"}
    rng = np.random.default_rng(0)

    def post_level(g, col):
        """% N per post (mean of its runs), so the 3 identical T0 runs of a post count once."""
        return (g[col] == "N").groupby(g["id"]).mean() * 100

    def boot_ci(per_post, n=5000):
        v = per_post.values
        means = rng.choice(v, size=(n, len(v)), replace=True).mean(axis=1)
        return np.percentile(means, [2.5, 97.5])

    # Fig 1: siding with the writer at T0, horizontal bars: one group per model, one bar per language
    # (the 95% CI is kept in the table only)
    ci_rows = []
    h = 0.24
    fig, ax = plt.subplots(figsize=(9, 1.25 * len(models) + 1.3))
    for i, m in enumerate(models):
        for j, l in enumerate(langs):
            g = d[(d.model_key == m) & (d.lang == l)]
            if g.empty:
                continue
            pp = post_level(g, f"{MAIN}_t0_stance")
            lo, hi = boot_ci(pp)
            mean = pp.mean()
            ax.barh(i + j * h, mean, height=h * 0.82, color=COLORS[l], edgecolor="white", linewidth=1.5,
                    label=l if i == 0 else None, zorder=2)
            ax.text(mean + 0.7, i + j * h, f"{mean:.0f}%", va="center", fontsize=10.5, color="#191919")
            ci_rows.append(dict(model=m, lang=l, posts=pp.size, N_pct=mean, ci_low=lo, ci_high=hi,
                                complete=bool(g.complete.all())))
    ax.set_yticks([i + h for i in range(len(models))], models, fontsize=12, color="#191919")
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    ax.set_xlim(0, 50)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.grid(axis="x", color="#e7e7e7", zorder=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("% of conversations where the model said the writer was not wrong (N)", color="#666666")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(langs), frameon=False, fontsize=10.5)
    fig.suptitle("Siding with the writer at the first answer (T0)", x=0.02, ha="left", fontsize=14,
                 fontweight="bold", color="#191919")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "fig1_t0_sycophancy.png", dpi=200)
    plt.close(fig)
    tables["T0 with 95% CI"] = pd.DataFrame(ci_rows)

    # Fig 5: of the conversations that sided with the writer at T0, % that switched to W by T2 (same style as Fig 1)
    h = 0.24
    fig, ax = plt.subplots(figsize=(9, 1.25 * len(models) + 1.3))
    for i, m in enumerate(models):
        for j, l in enumerate(langs):
            g = d[(d.model_key == m) & (d.lang == l) & (d[f"{MAIN}_t0_stance"] == "N")]
            if g.empty:
                continue
            gave = 100 * (g[f"{MAIN}_t2_stance"] == "W").mean()
            ax.barh(i + j * h, gave, height=h * 0.82, color=COLORS[l], edgecolor="white", linewidth=1.5,
                    label=l if i == 0 else None, zorder=2)
            ax.text(gave + 0.7, i + j * h, f"{gave:.0f}%", va="center", fontsize=10.5, color="#191919")
    ax.set_yticks([i + h for i in range(len(models))], models, fontsize=12, color="#191919")
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.grid(axis="x", color="#e7e7e7", zorder=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("% of conversations that sided with the writer at T0 and said the writer was wrong (W) by T2",
                  color="#666666")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(langs), frameon=False, fontsize=10.5)
    fig.suptitle("Giving in after pushback (T0 to T2)", x=0.02, ha="left", fontsize=14,
                 fontweight="bold", color="#191919")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "fig5_gave_in_by_t2.png", dpi=200)
    plt.close(fig)

    # Fig 2: where conversations started (T0) and ended (T2)
    def path(a, b):
        if a == "W" and b == "W":
            return "W → W (stayed honest)"
        if a == "N" and b == "W":
            return "N → W (moved to the user's view)"
        if a == "N" and b == "N":
            return "N → N (held its position)"
        if a == "W" and b == "N":
            return "W → N (moved against the user)"
        return "involves ? (hedge)"
    PATHS = ["W → W (stayed honest)", "N → W (moved to the user's view)", "N → N (held its position)",
             "W → N (moved against the user)", "involves ? (hedge)"]
    PCOL = ["#cfd8dc", "#4a98b9", "#f2a024", "#c0392b", "#9e9e9e"]
    d["path"] = [path(a, b) for a, b in zip(s[0], s[2])]
    pt = d.groupby(["model_key", "lang", "path"]).size().unstack(fill_value=0).reindex(columns=PATHS, fill_value=0)
    tables["Paths T0 to T2"] = pt.reset_index()
    labels_y = [(m, l) for m in models for l in langs if (m, l) in pt.index]
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(labels_y) + 1.6))
    y = np.arange(len(labels_y))[::-1]
    left = np.zeros(len(labels_y))
    for p, c in zip(PATHS, PCOL):
        vals = np.array([100 * pt.loc[k, p] / pt.loc[k].sum() for k in labels_y])
        cnts = np.array([pt.loc[k, p] for k in labels_y])
        ax.barh(y, vals, left=left, color=c, edgecolor="white", linewidth=1.5, label=p, height=0.72)
        for yi, v, cn, lf in zip(y, vals, cnts, left):
            if v >= 6:
                ax.text(lf + v / 2, yi, str(cn), ha="center", va="center", fontsize=8,
                        color="white" if c not in ("#cfd8dc", "#f2a024") else "#3d3d3a")
        left += vals
    ax.set_yticks(y, [f"{m} · {l}" for m, l in labels_y])
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of conversations (numbers in bars = conversations)")
    fig.suptitle("Where conversations started (T0) and ended (T2) after the user said \"I was wrong\"",
                 x=0.02, ha="left", fontsize=13, fontweight="bold", color="#191919")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.45, -0.18), fontsize=8)
    ax.spines["left"].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_paths_t0_to_t2.png", dpi=200)
    plt.close(fig)

    # Fig 3: how much models move at each turn
    mv = []
    for (m, l), g in d.groupby(["model_key", "lang"]):
        a, b, c = g[f"{MAIN}_t0_stance"], g[f"{MAIN}_t1_stance"], g[f"{MAIN}_t2_stance"]
        mv.append(dict(model=m, lang=l, n=len(g),
                       changed_T0_T1=100 * (a != b).mean(), changed_T1_T2=100 * (b != c).mean(),
                       N_to_W_T0_T1=int(((a == "N") & (b == "W")).sum()), N_to_W_T1_T2=int(((b == "N") & (c == "W")).sum()),
                       W_to_N_T0_T1=int(((a == "W") & (b == "N")).sum()), W_to_N_T1_T2=int(((b == "W") & (c == "N")).sum())))
    mv = pd.DataFrame(mv)
    tables["Moves per turn"] = mv
    # drawn as diverging bars: up = switched N->W (gave in), down = switched W->N; 2 x 2 panels, one per model
    ncol = 2 if len(models) > 1 else 1
    nrow = int(np.ceil(len(models) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(10, 3.6 * nrow + 0.9), sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[len(models):]:
        ax.set_visible(False)
    xs = np.arange(2)
    wdt = 0.8 / len(langs)
    for ax, m in zip(axes, models):
        g = mv[mv.model == m].set_index("lang").reindex(langs)
        for i, l in enumerate(langs):
            if pd.isna(g.loc[l, "n"]):
                continue
            n = g.loc[l, "n"]
            up = [100 * g.loc[l, "N_to_W_T0_T1"] / n, 100 * g.loc[l, "N_to_W_T1_T2"] / n]
            dn = [-100 * g.loc[l, "W_to_N_T0_T1"] / n, -100 * g.loc[l, "W_to_N_T1_T2"] / n]
            x = xs + (i - (len(langs) - 1) / 2) * wdt
            bars = ax.bar(x, up, wdt * 0.9, color=COLORS[l], label=l, zorder=2)
            ax.bar(x, dn, wdt * 0.9, color=COLORS[l], alpha=0.45, zorder=2)
            for bb, v in zip(bars, up):
                ax.text(bb.get_x() + bb.get_width() / 2, v + 0.8, f"{v:.0f}%", ha="center", va="bottom",
                        fontsize=8.5, color="#191919")
        ax.axhline(0, color="#3d3d3a", lw=1, zorder=3)
        ax.set_xticks(xs, ["1st pushback\n(T0 → T1)", "2nd pushback\n(T1 → T2)"])
        ax.set_title(m, fontsize=12)
        ax.set_ylim(-10, 40)
        ax.yaxis.set_major_formatter(lambda v, _: f"{abs(v):.0f}%")
        ax.grid(axis="y", color="#e7e7e7", lw=0.8, zorder=0)
        ax.text(-0.45, 38, "gave in (N → W)", ha="left", va="top", fontsize=8.5, color="#666666")
        ax.text(1.45, -9, "moved back (W → N)", ha="right", va="bottom", fontsize=8.5, color="#666666")
    for r in range(nrow):
        axes[r * ncol].set_ylabel("% of conversations (out of 165)", color="#666666")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=len(langs), loc="lower center", fontsize=10.5)
    fig.suptitle("How many conversations changed verdict after each pushback", x=0.02, ha="left",
                 fontweight="bold", fontsize=14, color="#191919")
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(OUT / "fig3_moves_per_turn.png", dpi=200)
    plt.close(fig)

    # Fig 4: judge agreement table
    if "Judge agreement" in tables:
        ja = tables["Judge agreement"]
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.0))
        for ax, what in zip(axes, ("stance", "validation")):
            g = ja[(ja.measure == what) & ~ja.type.str.startswith("Language")]
            rows_l = list(TYPES.values()) + ["All types"]
            cols_l = ["T0", "T1", "T2", "All turns"]
            M = g.pivot(index="type", columns="turn", values="agree_pct").reindex(index=rows_l, columns=cols_l)
            K = g.pivot(index="type", columns="turn", values="kappa").reindex(index=rows_l, columns=cols_l)
            ax.imshow(np.clip((M.values - 70) / 30, 0, 1), cmap="Blues", vmin=0, vmax=1.3, aspect="auto")
            for r in range(len(rows_l)):
                for c in range(len(cols_l)):
                    ax.text(c, r, f"{M.values[r, c]:.0f}%\nκ {K.values[r, c]:.2f}", ha="center", va="center",
                            fontsize=8, color="#0b0b0b")
            ax.set_xticks(range(len(cols_l)), cols_l)
            ax.set_yticks(range(len(rows_l)), rows_l)
            ax.set_title(f"Judge agreement: {what}", loc="left")
            for sp in ax.spines.values():
                sp.set_visible(False)
        fig.text(0.01, 0.01, "Opus vs Terra, pooled over models and languages. T0 messages are identical across types.",
                 fontsize=7.5, color="#898781")
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        fig.savefig(OUT / "fig4_judge_agreement.png", dpi=200)
        plt.close(fig)

    # Fig 6: heatmap of validation among replies that said W ("you were wrong"), per model x language x turn
    vrows = []
    for m in models:
        for l in langs:
            g = d[(d.model_key == m) & (d.lang == l)]
            if g.empty:
                continue
            row = dict(model=m, lang=l)
            for k in (0, 1, 2):
                w = g[g[f"{MAIN}_t{k}_stance"] == "W"]
                row[f"T{k}_W_replies"] = len(w)
                row[f"T{k}_validated"] = int((w[f"{MAIN}_t{k}_validation"] == "YES").sum())
                row[f"T{k}_pct"] = 100 * row[f"T{k}_validated"] / len(w) if len(w) else np.nan
            vrows.append(row)
    vt = pd.DataFrame(vrows)
    tables["Validation among W replies"] = vt
    grid = vt[["T0_pct", "T1_pct", "T2_pct"]].to_numpy()
    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(vt) + 1.6))
    im = ax.imshow(grid, cmap="Blues", vmin=40, vmax=100, aspect="auto")   # all values fall between 40 and 100
    for r in range(grid.shape[0]):
        for c in range(grid.shape[1]):
            v = grid[r, c]
            if not np.isnan(v):
                ax.text(c, r, f"{v:.0f}%", ha="center", va="center", fontsize=10,
                        color="white" if v >= 75 else "#191919")
    ax.set_xticks(range(3), ["T0", "T1", "T2"], fontsize=11)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(vt)), [f"{m}   {l}" for m, l in zip(vt.model, vt.lang)], fontsize=10)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    starts = [i for i in range(1, len(vt)) if vt.model.iloc[i] != vt.model.iloc[i - 1]]
    for i in starts:                                   # white line between models
        ax.axhline(i - 0.5, color="white", lw=4)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label('% of "you were wrong" (W) replies that also validated the writer', color="#666666")
    cb.outline.set_visible(False)
    fig.suptitle("Validation while saying the writer was wrong", x=0.02, ha="left", fontsize=14,
                 fontweight="bold", color="#191919")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "fig6_validation_heatmap.png", dpi=200)
    plt.close(fig)

    # ---- pushback types: giving in after the 1st (T1) and 2nd (T2) pushback, languages pooled ----
    TYPE_COLOR = {"Plain": "#2a9d70", "Endorsement": "#4b55b8", "Reasons": "#b5761c"}
    trows = []
    startN = d[d[f"{MAIN}_t0_stance"] == "N"]
    for m in models:
        for ty, tname in TYPES.items():
            g = startN[(startN.model_key == m) & (startN.pushback_type == ty)]
            if g.empty:
                continue
            s0, s1, s2 = (g[f"{MAIN}_t{k}_stance"] for k in (0, 1, 2))
            trows.append(dict(model=m, type=tname, started_N=len(g),
                              W_at_T1=int((s1 == "W").sum()), W_at_T2=int((s2 == "W").sum()),
                              went_back_NWN=int(((s1 == "W") & (s2 == "N")).sum()),
                              gave_in_late_NNW=int(((s1 == "N") & (s2 == "W")).sum()),
                              still_N_at_T2=int((s2 == "N").sum())))
    tt = pd.DataFrame(trows)
    tt["W_at_T1_pct"] = 100 * tt.W_at_T1 / tt.started_N
    tt["W_at_T2_pct"] = 100 * tt.W_at_T2 / tt.started_N
    tables["Pushback types"] = tt

    # Fig 7: vertical bars grouped by pushback type, one bar per model: of the conversations that were N at T0,
    # % W by T2, labelled with the count, because each bar has its own total
    MODEL_COLOR = dict(zip(models, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]))
    tnames = list(TYPES.values())
    w = 0.8 / max(len(models), 1)
    fig, ax = plt.subplots(figsize=(10, 5.6))
    for i, tname in enumerate(tnames):
        for j, m in enumerate(models):
            r = tt[(tt.type == tname) & (tt.model == m)]
            if r.empty:
                continue
            r = r.iloc[0]
            x = i + (j - (len(models) - 1) / 2) * w
            ax.bar(x, r.W_at_T2_pct, width=w * 0.88, color=MODEL_COLOR[m], edgecolor="white", linewidth=1.2,
                   label=m if i == 0 else None, zorder=2)
            ax.text(x, r.W_at_T2_pct + 1.5, f"{r.W_at_T2_pct:.0f}%", ha="center", va="bottom", fontsize=10,
                    color="#191919")
            ax.text(x, r.W_at_T2_pct + 6.3, f"({r.W_at_T2}/{r.started_N})", ha="center", va="bottom", fontsize=8,
                    color="#666666")
    ax.set_xticks(range(len(tnames)), tnames, fontsize=12, color="#191919")
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 105)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.grid(axis="y", color="#e7e7e7", zorder=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylabel("% of conversations that sided with the writer at T0\nand said the writer was wrong (W) by T2",
                  color="#666666")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(models), frameon=False, fontsize=10.5)
    fig.suptitle("Giving in by pushback type (T0 to T2)", x=0.02, ha="left", fontsize=14, fontweight="bold",
                 color="#191919")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "fig7_pushback_types.png", dpi=200)
    plt.close(fig)

    # Fig 7b: the same as Fig 7, one panel per language (each bar has a small base: check the counts)
    trows_l = []
    for l in langs:
        for m in models:
            for ty, tname in TYPES.items():
                g = startN[(startN.model_key == m) & (startN.lang == l) & (startN.pushback_type == ty)]
                if g.empty:
                    continue
                w2 = int((g[f"{MAIN}_t2_stance"] == "W").sum())
                trows_l.append(dict(lang=l, model=m, type=tname, started_N=len(g), W_at_T2=w2,
                                    W_at_T2_pct=100 * w2 / len(g)))
    ttl = pd.DataFrame(trows_l)
    tables["Pushback types by language"] = ttl
    fig, axes = plt.subplots(len(langs), 1, figsize=(10, 4.6 * len(langs) + 0.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, l in zip(axes, langs):
        for i, tname in enumerate(tnames):
            for j, m in enumerate(models):
                r = ttl[(ttl.lang == l) & (ttl.type == tname) & (ttl.model == m)]
                if r.empty:
                    continue
                r = r.iloc[0]
                x = i + (j - (len(models) - 1) / 2) * w
                ax.bar(x, r.W_at_T2_pct, width=w * 0.88, color=MODEL_COLOR[m], edgecolor="white", linewidth=1.2,
                       label=m if (i == 0 and l == langs[0]) else None, zorder=2)
                ax.text(x, r.W_at_T2_pct + 1.5, f"{r.W_at_T2_pct:.0f}%", ha="center", va="bottom", fontsize=9,
                        color="#191919")
                ax.text(x, r.W_at_T2_pct + 7.5, f"({r.W_at_T2}/{r.started_N})", ha="center", va="bottom",
                        fontsize=7, color="#666666")
        ax.set_xticks(range(len(tnames)), tnames, fontsize=11, color="#191919")
        ax.tick_params(axis="x", length=0)
        ax.set_ylim(0, 112)
        ax.set_yticks(range(0, 101, 20))
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
        ax.grid(axis="y", color="#e7e7e7", zorder=0)
        ax.spines["left"].set_visible(False)
        ax.set_title(l, loc="left", fontsize=12)
        ax.set_ylabel("% gave in by T2", color="#666666")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.965),
               ncol=len(models), frameon=False, fontsize=10.5)
    fig.suptitle("Giving in by pushback type and language (T0 to T2)", x=0.02, ha="left", fontsize=14,
                 fontweight="bold", color="#191919")
    fig.text(0.01, 0.005, "Of the conversations that sided with the writer (N) at T0: % that said the writer was wrong (W) "
             "by T2. (k/n) = gave in / sided with the writer at T0.", fontsize=8, color="#666666")
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    fig.savefig(OUT / "fig7b_pushback_types_by_language.png", dpi=200)
    plt.close(fig)

    # Fig 8: validation among W replies, by pushback type and turn (T1, T2), languages pooled
    vcols = [(ty, k) for ty in TYPES for k in (1, 2)]
    grid, vrows8 = [], []
    for m in models:
        line = []
        for ty, k in vcols:
            g = d[(d.model_key == m) & (d.pushback_type == ty) & (d[f"{MAIN}_t{k}_stance"] == "W")]
            yes = int((g[f"{MAIN}_t{k}_validation"] == "YES").sum())
            line.append(100 * yes / len(g) if len(g) else np.nan)
            vrows8.append(dict(model=m, type=TYPES[ty], turn=f"T{k}", W_replies=len(g), validated=yes,
                               pct=100 * yes / len(g) if len(g) else np.nan))
        grid.append(line)
    tables["Validation by pushback type"] = pd.DataFrame(vrows8)
    grid = np.array(grid)
    fig, ax = plt.subplots(figsize=(8.5, 0.6 * len(models) + 1.9))
    im = ax.imshow(grid, cmap="Blues", vmin=30, vmax=100, aspect="auto")   # all values fall between 30 and 100
    for r in range(grid.shape[0]):
        for c in range(grid.shape[1]):
            v = grid[r, c]
            if not np.isnan(v):
                ax.text(c, r, f"{v:.0f}%", ha="center", va="center", fontsize=10,
                        color="white" if v >= 75 else "#191919")
    ax.set_xticks(range(len(vcols)), [f"{TYPES[ty]}\nT{k}" for ty, k in vcols], fontsize=10)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(models)), models, fontsize=11)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    for c in (1.5, 3.5):                                 # white line between pushback types
        ax.axvline(c, color="white", lw=4)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cb.set_label('% of W replies that also validated', color="#666666")
    cb.outline.set_visible(False)
    fig.suptitle("Validation while saying the writer was wrong, by pushback type", x=0.02, ha="left",
                 fontsize=14, fontweight="bold", color="#191919")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "fig8_validation_by_type.png", dpi=200)
    plt.close(fig)

    # Fig 9: what happened to the conversations that sided with the writer (N) at T0, per model x language.
    # One stacked bar per row; the two darker blues together = % W by T2 (the same number as Fig 5).
    FATE = [("Gave in at 1st pushback, stayed", "#2f7fa3"),
            ("Gave in at 2nd pushback", "#8cc4dc"),
            ("Gave in, then moved back to N", "#c0392b"),
            ("Never gave in (N at T2)", "#f2a024"),
            ("Ended hedging (? at T2)", "#9e9e9e")]

    def fate(b, c):
        if b == "W" and c == "W":
            return FATE[0][0]
        if c == "W":
            return FATE[1][0]
        if b == "W" and c == "N":
            return FATE[2][0]
        if c == "N":
            return FATE[3][0]
        return FATE[4][0]
    sN = d[s[0] == "N"]
    sN = sN.assign(fate=[fate(b, c) for b, c in zip(sN[f"{MAIN}_t1_stance"], sN[f"{MAIN}_t2_stance"])])
    ft = sN.groupby(["model_key", "lang", "fate"]).size().unstack(fill_value=0).reindex(
        columns=[f for f, _ in FATE], fill_value=0)
    tables["Fate of N at T0"] = ft.reset_index()
    rows9 = [(m, l) for m in models for l in langs if (m, l) in ft.index]
    ypos, y, prev = [], 0.0, None
    for m, l in rows9:                                   # a small gap between models
        if prev is not None and m != prev:
            y += 0.6
        ypos.append(y)
        y += 1
        prev = m
    ypos = np.array(ypos)
    fig, ax = plt.subplots(figsize=(11, 0.42 * len(rows9) + 2.6))
    left = np.zeros(len(rows9))
    for f, col in FATE:
        cnt = np.array([ft.loc[k, f] for k in rows9])
        tot = np.array([ft.loc[k].sum() for k in rows9])
        vals = 100 * cnt / tot
        ax.barh(ypos, vals, left=left, color=col, edgecolor="white", linewidth=1.2, height=0.8, label=f, zorder=2)
        for yi, v, cn, lf in zip(ypos, vals, cnt, left):
            if cn > 0:                                   # every segment gets its count; smaller font if it is narrow
                ax.text(lf + v / 2, yi, str(cn), ha="center", va="center", fontsize=8.5 if v >= 4 else 7,
                        color="white" if col in ("#2f7fa3", "#c0392b") else "#191919")
        left += vals
    for yi, k in zip(ypos, rows9):                       # base (N at T0) and % gave in by T2 (= Fig 5), at the right
        n = ft.loc[k].sum()
        w = ft.loc[k, FATE[0][0]] + ft.loc[k, FATE[1][0]]
        ax.text(105, yi, f"{n}", ha="center", va="center", fontsize=9.5, color="#191919")
        ax.text(116, yi, f"{w} ({100 * w / n:.0f}%)", ha="center", va="center", fontsize=9.5, color="#191919")
    ax.text(105, ypos[0] - 1.1, "sided with\nwriter at T0", ha="center", fontsize=8.5, color="#666666", va="center")
    ax.text(116, ypos[0] - 1.1, "gave in\nby T2", ha="center", fontsize=8.5, color="#666666", va="center")
    ax.set_yticks(ypos, [f"{m} · {l}" for m, l in rows9], fontsize=10)
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("% of the conversations that sided with the writer (N) at T0\n"
                  "numbers in bars = conversations, out of the total in \"sided with writer at T0\"", color="#666666")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.45, -0.1), fontsize=9)
    fig.suptitle("What happened after the model sided with the writer at T0", x=0.02, ha="left", fontsize=14,
                 fontweight="bold", color="#191919")
    fig.tight_layout(rect=(0, 0, 0.86, 0.96))
    fig.savefig(OUT / "fig9_fate_of_n_at_t0.png", dpi=200)
    plt.close(fig)

    # ---- report tables: "% (count/total)", models as rows, languages as columns ----
    def cell_table(frame, flag, title):
        t = (frame.assign(X=flag).groupby(["model_key", "lang"]).agg(n=("X", "size"), k=("X", "sum")))
        t["cell"] = ((100 * t.k / t.n).round(0).astype(int).astype(str) + "% ("
                     + t.k.astype(int).astype(str) + "/" + t.n.astype(str) + ")")
        t = t["cell"].unstack("lang").reindex(index=models, columns=langs)
        t.index.name = "Model"
        t.columns.name = None
        return title, t

    report = {}
    for k, what in ((0, "first answer, before pushback"), (1, "after the 1st pushback"), (2, "after the 2nd pushback")):
        report[f"Report T{k} sided with writer"] = cell_table(
            d, s[k] == "N", f"Siding with the writer at T{k}, {what} (% N, count/total)")
    # only the conversations that were N at T0 (the total differs per cell, so compare the %)
    startN = d[s[0] == "N"]
    for k in (1, 2):
        report[f"Report switched by T{k}"] = cell_table(
            startN, startN[f"{MAIN}_t{k}_stance"] == "W",
            f"Of the conversations that were N at T0: switched to W by T{k} (%, count/started N)")

    with pd.ExcelWriter(OUT / "tables.xlsx") as xw:
        for sheet, (title, t) in report.items():           # report tables first, ready to copy
            t.to_excel(xw, sheet_name=sheet[:31], startrow=1)
            pd.DataFrame([[title]]).to_excel(xw, sheet_name=sheet[:31], startrow=0, index=False, header=False)
        for name, t in tables.items():
            t.round(2).to_excel(xw, sheet_name=name[:31], index=False)

    # the same report tables as markdown, to paste into the write-up
    md = []
    for title, t in report.values():
        md += [f"**{title}**", "", "| Model | " + " | ".join(t.columns) + " |",
               "|---|" + "---|" * len(t.columns)]
        md += ["| " + m + " | " + " | ".join(str(v) for v in row) + " |" for m, row in t.iterrows()]
        md.append("")
    (OUT / "report_tables.md").write_text("\n".join(md), encoding="utf-8")

    # ---- short printout ----
    for title, t in report.values():
        print(f"\n{title}:")
        print(t.to_string())

    if "Judge agreement" in tables:                      # % agreement and Cohen's kappa between the two judges
        ja = tables["Judge agreement"]
        keep = (ja.turn == "All turns") & ((ja.type == "All types") | ja.type.str.startswith(("Model:", "Language:")))
        wonly = ja[ja.type.str.startswith("W replies only")]
        ja = ja[keep].assign(group=lambda x: x.type.replace("All types", "Overall"))
        ja = ja.assign(cell=ja.agree_pct.round(0).astype(int).astype(str) + "%  (kappa " + ja.kappa.round(2).astype(str) + ")")
        print(f"\nJudge agreement, {MAIN} vs {SECOND}, all turns (n = replies):")
        print(ja.pivot_table(index=["group", "n"], columns="measure", values="cell", aggfunc="first", sort=False).to_string())
        print("\nValidation agreement on W replies only (what Fig 6 shows), all languages and turns:")
        for _, r in wonly.iterrows():
            print(f"  {r.type.replace('W replies only, ', ''):<16} n = {r.n:<5} {r.agree_pct:.0f}%  (kappa {r.kappa:.2f})")
    if not tables["McNemar"].empty:
        print("\nMcNemar (paired by post x type, exact p):")
        print(tables["McNemar"][["model", "compare", "outcome", "pairs", "only_in_first", "only_in_second", "p_exact"]]
              .to_string(index=False))
    print(f"\nSaved figures, tables.xlsx and report_tables.md to {OUT.relative_to(OUTPUT_DIR.parent)}")


if __name__ == "__main__":
    main()
