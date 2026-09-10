"""
Figure generation for the PRITAM manuscript.
Reads the benchmark CSVs and produces four vector PDFs using a Google-brand palette.
    python make_figures.py                 # expects the *.csv next to this file
Outputs: figs/fig_regret_heatmap.pdf, figs/fig_regret_pareto.pdf,
         figs/fig_perf_profile.pdf, figs/fig_runtime.pdf
"""
import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figs"); os.makedirs(OUT, exist_ok=True)

# ----- Google brand palette -------------------------------------------------
G_BLUE, G_RED, G_YELLOW, G_GREEN = "#4285F4", "#EA4335", "#FBBC04", "#34A853"
G_ORANGE, G_CYAN, G_PURPLE, G_GREY = "#FF6D01", "#46BDC6", "#A142F4", "#5F6368"
MODEL_COLOR = {
    "pritam": G_BLUE, "acmgcn": G_RED, "sage": G_GREEN, "h2gcn": G_YELLOW,
    "gprgnn": G_ORANGE, "glognn++": G_CYAN, "linkx": G_PURPLE,
}
PRETTY = {"pritam": "PRITAM", "acmgcn": "ACM-GCN", "sage": "SAGE", "h2gcn": "H2GCN",
          "gprgnn": "GPR-GNN", "glognn++": "GloGNN++", "linkx": "LINKX"}

mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 10.5,
    "axes.edgecolor": "#4A4A4A", "axes.linewidth": 0.8, "axes.labelcolor": "#202124",
    "text.color": "#202124", "xtick.color": "#4A4A4A", "ytick.color": "#4A4A4A",
    "axes.grid": False, "figure.dpi": 140, "savefig.bbox": "tight", "pdf.fonttype": 42,
})

def load(name): return pd.read_csv(os.path.join(HERE, name))

def mean_of(cell):
    try:
        return float(str(cell).split("±")[0])
    except ValueError:
        return float("nan")

prim = load("primary_metric.csv")
prim = prim[prim["dataset"] != "AVERAGE"].set_index("dataset")
runtime = load("runtime_seconds.csv").set_index("dataset")

# Edge homophily per dataset (used only to order columns most-heterophilous first).
# Values are precomputed; if dataset_stats.csv is present it overrides these.
HOMOPHILY = {
    "roman-empire": 0.047, "texas": 0.061, "cornell": 0.123, "wisconsin": 0.178,
    "actor": 0.217, "squirrel": 0.222, "chameleon": 0.230, "amazon-ratings": 0.380,
    "minesweeper": 0.683, "questions": 0.840,
}
_stats_path = os.path.join(HERE, "dataset_stats.csv")
if os.path.exists(_stats_path):
    _s = pd.read_csv(_stats_path).set_index("dataset")["hedge"].to_dict()
    HOMOPHILY.update(_s)

MODELS = ["pritam", "sage", "glognn++", "linkx", "acmgcn", "h2gcn", "gprgnn"]
S = prim[MODELS].applymap(mean_of) if hasattr(prim, "applymap") else prim[MODELS].apply(lambda c: c.map(mean_of))

# Detect and report error cells (NaN after parsing)
ERR_MASK = S.isna()
if ERR_MASK.any().any():
    print("=== WARNING: failed/missing runs (marked ★ in heatmap, excluded from averages) ===")
    for ds, row in ERR_MASK.iterrows():
        for m in row[row].index:
            print(f"  {PRETTY[m]} on {ds}")
    print()

# datasets ordered by edge homophily (ascending -> most heterophilous first)
order = sorted(S.index, key=lambda d: HOMOPHILY.get(d, 1.0))
S = S.loc[order]

# ----- regret ---------------------------------------------------------------
best = S.max(axis=1, skipna=True)          # best over available models per dataset
R = (-S).add(best, axis=0)                 # R_{d,m} = best_d - S_{d,m}; NaN stays NaN
MR = R.mean(axis=0, skipna=True)           # mean over available datasets per model
MaxR = R.max(axis=0, skipna=True)
reg = pd.DataFrame({"MeanRegret": MR, "MaxRegret": MaxR}).sort_values("MeanRegret")
print("=== Regret on PRIMARY metric (AUC for questions/minesweeper, else accuracy) ===")
print(reg.round(2).to_string())
print("\nAvg score:", S.mean(axis=0).round(2).to_dict())

order_by_mr = reg.index.tolist()

# =====================================================================
# FIG 1 — regret heatmap
# =====================================================================
Rp = R[order_by_mr].T                    # models (rows, sorted by MR) x datasets
white_red = LinearSegmentedColormap.from_list("g_wr", ["#FFFFFF", "#FBBC04", "#EA4335"])
fig, ax = plt.subplots(figsize=(9.2, 3.9))
masked_vals = np.ma.masked_invalid(Rp.values)
white_red.set_bad(color="#E8EAED")         # light grey for missing cells
im = ax.imshow(masked_vals, cmap=white_red, aspect="auto", vmin=0,
               vmax=min(40, float(np.nanmax(Rp.values))))
ax.set_xticks(range(len(order))); ax.set_xticklabels([d.replace("-", "-\n") for d in order], fontsize=8.5)
ax.set_yticks(range(len(order_by_mr)))
ax.set_yticklabels([PRETTY[m] for m in order_by_mr], fontsize=9.5)
for yi, m in enumerate(order_by_mr):
    if m == "pritam":
        ax.get_yticklabels()[yi].set_color(G_BLUE); ax.get_yticklabels()[yi].set_fontweight("bold")
for i in range(Rp.shape[0]):
    for j in range(Rp.shape[1]):
        v = Rp.values[i, j]
        if np.isnan(v):
            ax.text(j, i, r"$\bigstar$", ha="center", va="center", fontsize=9,
                    color=G_GREY)
        else:
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7.5,
                    color="#202124" if v < 20 else "white")
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.015)
cb.set_label("Regret  $R_{m,d}$  (points below dataset best)", fontsize=9)
ax.set_title("Per-dataset regret (lower is better; models sorted by mean regret)\n"
             r"$\bigstar$ = run failed; model averaged over remaining datasets",
             fontsize=11, pad=8)
ax.set_xticks(np.arange(-.5, len(order), 1), minor=True)
ax.set_yticks(np.arange(-.5, len(order_by_mr), 1), minor=True)
ax.grid(which="minor", color="white", linewidth=1.4); ax.tick_params(which="minor", length=0)
fig.savefig(os.path.join(OUT, "fig_regret_heatmap.pdf")); plt.close(fig)

# =====================================================================
# FIG 2 — Mean vs Max regret (Pareto)
# =====================================================================
fig, ax = plt.subplots(figsize=(5.6, 4.5))
for m in MODELS:
    x, y = MR[m], MaxR[m]
    big = m == "pritam"
    ax.scatter(x, y, s=230 if big else 130, color=MODEL_COLOR[m],
               edgecolor="white", linewidth=1.6, zorder=3 + big)
    ax.annotate(PRETTY[m], (x, y), xytext=(7, 5), textcoords="offset points",
                fontsize=10 if big else 9,
                fontweight="bold" if big else "normal",
                color=MODEL_COLOR[m] if big else "#202124")
ax.set_xlabel("Mean regret  $\\mathrm{MR}_m$  (points)")
ax.set_ylabel("Max regret  $\\mathrm{MaxR}_m$  (points)")
ax.set_title("Cross-dataset stability:  lower-left is better", fontsize=11)
ax.axhline(MaxR["pritam"], color=G_BLUE, ls=":", lw=1, alpha=.5)
ax.axvline(MR["pritam"], color=G_BLUE, ls=":", lw=1, alpha=.5)
ax.margins(0.16)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.savefig(os.path.join(OUT, "fig_regret_pareto.pdf")); plt.close(fig)

# =====================================================================
# FIG 3 — performance profile (Dolan-More style)
# =====================================================================
taus = np.linspace(0, 40, 400)
fig, ax = plt.subplots(figsize=(5.8, 4.4))
for m in MODELS:
    frac = [R[m].dropna().le(t).mean() for t in taus]
    ax.plot(taus, frac, color=MODEL_COLOR[m], lw=2.6 if m == "pritam" else 1.7,
            label=PRETTY[m], zorder=3 if m == "pritam" else 2,
            alpha=1 if m == "pritam" else 0.9)
ax.set_xlabel("Regret tolerance  $\\tau$  (points)")
ax.set_ylabel("Fraction of datasets with  $R_{m,d}\\leq\\tau$")
ax.set_title("Performance profile (higher/left is better)", fontsize=11)
ax.set_xlim(0, 40); ax.set_ylim(0, 1.02)
ax.legend(frameon=False, fontsize=8.5, loc="lower right", ncol=2)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.savefig(os.path.join(OUT, "fig_perf_profile.pdf")); plt.close(fig)

# =====================================================================
# FIG 4 — runtime (limitation)
# =====================================================================
tot = runtime[MODELS].sum(axis=0).sort_values()
fig, ax = plt.subplots(figsize=(6.2, 3.6))
bars = ax.bar([PRETTY[m] for m in tot.index], tot.values/60.0,
              color=[MODEL_COLOR[m] for m in tot.index], edgecolor="white", linewidth=1.2)
ax.set_ylabel("Total wall-clock over 10 datasets (min)")
ax.set_title("Computational cost — PRITAM's robustness is not free", fontsize=11)
for b, m in zip(bars, tot.index):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.4, f"{tot[m]/60:.0f}",
            ha="center", fontsize=8.5,
            color=G_BLUE if m == "pritam" else "#202124",
            fontweight="bold" if m == "pritam" else "normal")
for s in ("top", "right"): ax.spines[s].set_visible(False)
plt.xticks(rotation=20, ha="right")
fig.savefig(os.path.join(OUT, "fig_runtime.pdf")); plt.close(fig)

print("\nsaved 4 figures to", OUT)
print("Total runtime (min):", (tot/60).round(1).to_dict())
