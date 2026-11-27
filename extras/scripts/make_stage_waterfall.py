"""Build a clean stage-progress waterfall for the report."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
OUT_DIR = PROJECT / "extras" / "report" / "Images" / "Sequential"
OUT_DIR.mkdir(parents=True, exist_ok=True)

stages = [
    "Baseline",
    "S1: ε, F1_Tau",
    "S2: residual",
    "S3: m, n_min",
    "S4: λ_w, f_scale",
    "S5: chamfer_max",
    "S6: graph thresh.",
    "S7: nat/mps/pat.",
    "S8: λ_surf",
    "S9: ε×λ_w retune",
]
# Best Chamfer at the end of each stage (from the report tables).
chamfer = [0.00411, 0.00411, 0.00405, 0.00364, 0.00343,
           0.00375, 0.00361, 0.00246, 0.00250, 0.00299]

fig, ax = plt.subplots(figsize=(10, 4.3))
x = np.arange(len(stages))
# Bars coloured by whether the stage improved on the previous best
prev_best = chamfer[0]
colors = []
for c in chamfer:
    if c < prev_best:
        colors.append("#0F766E")
        prev_best = c
    elif c == prev_best:
        colors.append("#94A3B8")
    else:
        colors.append("#C0392B")

bars = ax.bar(x, [c * 1000 for c in chamfer], color=colors, width=0.7,
              edgecolor="white", linewidth=0.8)
for b, c in zip(bars, chamfer):
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.05,
            f"{c*1000:.2f}", ha="center", va="bottom",
            fontsize=9, color="#1B2A4E")
# Best-so-far line
running = []
m = chamfer[0]
for c in chamfer:
    m = min(m, c); running.append(m * 1000)
ax.plot(x, running, color="#1B2A4E", lw=1.8, marker="o", ms=6,
        label="Best-so-far Chamfer", zorder=3)

ax.set_xticks(x)
ax.set_xticklabels(stages, rotation=22, ha="right", fontsize=9.5)
ax.set_ylabel(r"Chamfer distance  ($\times 10^{-3}$)", fontsize=11)
ax.set_title("Average Chamfer per stage of the greedy grid search "
             "(10-mesh STL probe)", fontsize=12, color="#1B2A4E")
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.grid(axis="y", ls=":", alpha=0.4)
ax.legend(loc="upper right", fontsize=10, frameon=False)
ax.set_ylim(0, max(chamfer) * 1000 * 1.35)
plt.tight_layout()
out = OUT_DIR / "A2_stage_waterfall.png"
plt.savefig(out, dpi=160, bbox_inches="tight")
plt.close(fig)
print("wrote", out)
