"""Build a clean noise-sweep ablation figure for the deck."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT / "experiments" / "new"
OUT = PROJECT / "extras" / "report" / "Images" / "Fine-Tuning" / "optimizer"
OUT.mkdir(parents=True, exist_ok=True)

noise_levels = ["0.00", "0.10", "0.20", "0.30", "0.40"]
shapes_per_noise = ["Sharp_Cube", "Octahedron", "Elongated_Cylinder"]

# For each noise file, find the best avg-error configuration and read its f1 + alg-err per shape.
data = {}
for nl in noise_levels:
    csv_file = ROOT / f"grid_search_ransac_{nl}_run_01" / "ransac_grid_metrics.csv"
    if not csv_file.exists():
        continue
    rows = list(csv.DictReader(open(csv_file)))
    rows_sorted = sorted(rows, key=lambda r: float(r["Avg_Alg_Error"]))
    best = rows_sorted[0]
    data[nl] = best

# Plot — F1 vs noise per shape, plus avg algebraic error.
fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 11})

palette = {"Sharp_Cube": "#0F766E", "Octahedron": "#1B2A4E",
           "Elongated_Cylinder": "#C0392B"}
markers = {"Sharp_Cube": "o", "Octahedron": "s", "Elongated_Cylinder": "^"}

ax = axs[0]
for s in shapes_per_noise:
    ys = []
    xs = []
    for nl in noise_levels:
        if nl not in data:
            continue
        # F1 column name e.g. "F1_Sharp_Cube_withnoise_0.10"
        # except clean which is "withnoise_0.00"
        key = f"F1_{s}_withnoise_{nl}"
        if key in data[nl]:
            ys.append(float(data[nl][key]))
            xs.append(float(nl))
    ax.plot(xs, ys, marker=markers[s], color=palette[s], lw=2.0, ms=8,
            label=s.replace("_", " "))
ax.set_xlabel(r"Noise level  $\sigma_{\text{noise}}$", fontsize=12)
ax.set_ylabel(r"F$_1$ (inlier classification)", fontsize=12)
ax.set_title("Inlier $F_1$ vs. noise — best configuration per noise",
             fontsize=12.5, pad=10)
ax.set_ylim(0, 1.05)
ax.grid(True, ls=":", alpha=0.4)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(loc="lower left", fontsize=10, frameon=False)

ax = axs[1]
for s in shapes_per_noise:
    xs = []
    ys = []
    for nl in noise_levels:
        if nl not in data:
            continue
        key = f"Alg_Err_{s}_withnoise_{nl}"
        if key in data[nl]:
            ys.append(float(data[nl][key]) * 1000)
            xs.append(float(nl))
    ax.plot(xs, ys, marker=markers[s], color=palette[s], lw=2.0, ms=8,
            label=s.replace("_", " "))
ax.set_xlabel(r"Noise level  $\sigma_{\text{noise}}$", fontsize=12)
ax.set_ylabel(r"Algebraic error  ($\times 10^{-3}$)", fontsize=12)
ax.set_title("Algebraic error vs. noise", fontsize=12.5, pad=10)
ax.grid(True, ls=":", alpha=0.4)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(loc="upper left", fontsize=10, frameon=False)

fig.suptitle("Robustness of the GAIR-RANSAC inner loop to outlier injection",
             fontsize=14, fontweight="bold", color="#1B2A4E", y=1.005)
plt.tight_layout()
plt.savefig(OUT / "eval_noise_clean.png", dpi=170, bbox_inches="tight")
plt.close(fig)
print("Wrote", OUT / "eval_noise_clean.png")
