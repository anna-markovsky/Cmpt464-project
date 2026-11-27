"""Build a prettier per-shape Chamfer + inlier-ratio plot (replaces C1).

Reads the best row from
  experiments/staged_grid_search_stl/stage7_misc/stage7_misc_metrics.csv
and writes
  extras/report/Images/Sequential/C1_per_shape_breakdown.png
"""
from __future__ import annotations
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
CSV = (PROJECT / "experiments" / "staged_grid_search_stl" /
       "stage7_misc" / "stage7_misc_metrics.csv")
OUT = PROJECT / "extras" / "report" / "Images" / "Sequential"
OUT.mkdir(parents=True, exist_ok=True)


def safe(x):
    try:
        v = float(x)
        if not np.isfinite(v):
            return None
        return v
    except Exception:
        return None


rows = list(csv.DictReader(open(CSV)))
rows = [r for r in rows if r["Avg_Chamfer"] not in ("", "nan", "inf", "N/A")]
rows.sort(key=lambda r: float(r["Avg_Chamfer"]))
best = rows[0]
config_label = best["Config"]
avg_ch = float(best["Avg_Chamfer"])

shape_ids = sorted({c.split("_", 1)[1]
                    for c in best.keys() if c.startswith("Chamf_")})
ch = [safe(best.get("Chamf_" + s)) for s in shape_ids]
inl = [safe(best.get("InlRat_" + s)) for s in shape_ids]
np_  = [safe(best.get("NumPrim_" + s)) for s in shape_ids]

# Colour palette identical to the per-shape STL grid in the deck
palette = plt.cm.tab10.colors

fig, (axL, axR) = plt.subplots(1, 2, figsize=(13, 4.5))

# --- Left: Chamfer ---------------------------------------------------------
bars = axL.bar(range(len(shape_ids)),
               [(c if c is not None else 0.0) * 1000 for c in ch],
               color=[palette[i % 10] for i in range(len(shape_ids))],
               edgecolor="white", linewidth=0.8)
for b, c in zip(bars, ch):
    label = "N/A" if c is None else f"{c*1000:.2f}"
    axL.text(b.get_x() + b.get_width() / 2,
             b.get_height() + 0.05,
             label, ha="center", va="bottom", fontsize=9,
             color="#1B2A4E")
axL.set_xticks(range(len(shape_ids)))
axL.set_xticklabels(shape_ids, rotation=30, ha="right", fontsize=10)
axL.set_ylabel(r"Chamfer distance  ($\times 10^{-3}$)", fontsize=11)
axL.set_title("Per-shape Chamfer (globally best config)",
              fontsize=12, color="#1B2A4E", pad=8)
axL.axhline(avg_ch * 1000, color="#666", ls="--", lw=1,
            label=f"mean = {avg_ch*1000:.2f}")
axL.legend(loc="upper left", fontsize=9, frameon=False)
axL.spines["top"].set_visible(False); axL.spines["right"].set_visible(False)
axL.grid(axis="y", ls=":", alpha=0.4)
axL.set_ylim(0, max((c or 0) for c in ch) * 1000 * 1.25)

# --- Right: inlier ratio --------------------------------------------------
ir_vals = [(i if i is not None else 0.0) for i in inl]
bars2 = axR.bar(range(len(shape_ids)), ir_vals,
                color=[palette[i % 10] for i in range(len(shape_ids))],
                edgecolor="white", linewidth=0.8)
for b, v in zip(bars2, inl):
    label = "N/A" if v is None else f"{v:.3f}"
    axR.text(b.get_x() + b.get_width() / 2,
             b.get_height() + 0.01,
             label, ha="center", va="bottom", fontsize=9,
             color="#1B2A4E")
axR.set_xticks(range(len(shape_ids)))
axR.set_xticklabels(shape_ids, rotation=30, ha="right", fontsize=10)
axR.set_ylabel("Inlier ratio", fontsize=11)
axR.set_title("Per-shape inlier ratio (globally best config)",
              fontsize=12, color="#1B2A4E", pad=8)
mean_ir = np.mean([i for i in inl if i is not None])
axR.axhline(mean_ir, color="#666", ls="--", lw=1,
            label=f"mean = {mean_ir:.3f}")
axR.legend(loc="lower left", fontsize=9, frameon=False)
axR.spines["top"].set_visible(False); axR.spines["right"].set_visible(False)
axR.grid(axis="y", ls=":", alpha=0.4)
axR.set_ylim(0, 1.05)

fig.suptitle(f"Best config: {config_label}  (Avg Chamfer = {avg_ch:.5f})",
             fontsize=13, color="#1B2A4E", weight="bold", y=1.02)
plt.tight_layout()
out = OUT / "C1_per_shape_breakdown.png"
plt.savefig(out, dpi=170, bbox_inches="tight")
plt.close(fig)
print("wrote", out)
