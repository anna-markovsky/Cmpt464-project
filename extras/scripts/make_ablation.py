"""Build a clean ablation figure for the deck."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
CSV = PROJECT / "experiments" / "new" / "grid_search_optimizer" / "grid_search_metrics.csv"
OUT = PROJECT / "extras" / "report" / "Images" / "Fine-Tuning" / "optimizer"
OUT.mkdir(parents=True, exist_ok=True)

rows = list(csv.DictReader(open(CSV)))
shapes = ["Sphere", "Smooth_Cushion", "Sharp_Cube", "Octahedron", "Elongated_Cylinder"]

# pick top 5 configurations by overall avg algebraic error
def avg_err(r): return float(r["Avg_Alg_Error"])
rows_sorted = sorted(rows, key=avg_err)
top = rows_sorted[:5]
labels = [
    f"$\\lambda$={r['Lambda_Weight']}, {r['Loss']}, $f$={r['F_Scale']}"
    for r in top
]

# build per-shape errors (mm: x1000 for readability)
err = np.array([[float(r[f"Alg_Err_{s}"]) * 1000 for s in shapes] for r in top])

# Two-panel layout: bars per shape (left), aggregated avg error (right)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2),
                               gridspec_kw={"width_ratios": [3, 1.3]})
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 11})

# Color palette — clean academic
palette = ["#1B2A4E", "#0F766E", "#0D9488", "#94A3B8", "#C0392B"]
hatches = ["", "//", "..", "xx", "--"]
nshape = len(shapes)
ngroup = len(top)
width = 0.16
x = np.arange(nshape)

for i in range(ngroup):
    ax1.bar(x + (i - (ngroup - 1) / 2) * width, err[i],
            width=width, color=palette[i], edgecolor="white",
            linewidth=0.6, label=labels[i],
            hatch=hatches[i])

ax1.set_xticks(x)
ax1.set_xticklabels([s.replace("_", "\n") for s in shapes], fontsize=11)
ax1.set_ylabel(r"Algebraic error  ($\times 10^{-3}$)", fontsize=12)
ax1.set_title("Per-shape error of the top 5 (loss, $f$-scale, $\\lambda_w$) configurations",
              fontsize=12.5, pad=10)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.grid(axis="y", ls=":", alpha=0.4)
ax1.legend(loc="upper left", fontsize=9, frameon=False, ncol=1)

# Right panel: avg error
mean_err = err.mean(axis=1)
bars = ax2.barh(np.arange(ngroup), mean_err,
                color=palette, edgecolor="white", linewidth=0.6)
for b, h in zip(bars, hatches):
    b.set_hatch(h)
ax2.set_yticks(np.arange(ngroup))
ax2.set_yticklabels(labels, fontsize=10)
ax2.invert_yaxis()
ax2.set_xlabel(r"Mean error ($\times 10^{-3}$)", fontsize=12)
ax2.set_title("Mean across\n5 shapes", fontsize=12.5, pad=10)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.grid(axis="x", ls=":", alpha=0.4)
for b, v in zip(bars, mean_err):
    ax2.text(v + 0.5, b.get_y() + b.get_height() / 2, f"{v:.1f}",
             va="center", fontsize=9, color="#334155")

fig.suptitle(
    "Optimiser ablation — superquadric fitter knobs",
    fontsize=14, fontweight="bold", y=1.005, color="#1B2A4E"
)
plt.tight_layout()
plt.savefig(OUT / "eval_ablation_clean.png", dpi=170, bbox_inches="tight")
plt.close(fig)
print("Wrote", OUT / "eval_ablation_clean.png")
