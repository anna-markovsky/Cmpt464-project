"""
Generate publication-quality plots from the staged grid search results.

Produces figures saved as PNG in experiments/staged_grid_search_stl/plots/:

  A1  — Best Chamfer per stage (all 9 stages)
  B1  — Stage 1 heatmap: eps × f1_tau → Chamfer
  B2  — Stage 1 heatmap: eps × f1_tau → InlierRatio
  B3  — Stage 1 heatmap: eps × f1_tau → Avg_Prims
  B4  — Stage 2 bar: radial vs algebraic
  B5  — Stage 3 heatmap: m × min_inliers → Chamfer
  B6  — Stage 4 heatmap: f_scale × lambda_weight → Chamfer
  B7  — Stage 5 line: chamfer_max → Chamfer
  B8  — Stage 6 heatmap: gnct × gcct → Chamfer
  B9  — Stage 7 faceted heatmap: nat × mps per patience → Chamfer
  B10 — Stage 8 heatmap: lambda_surface × n_surface_samples → Chamfer
  B11 — Stage 9 heatmap: eps × lambda_weight → Chamfer
  C1  — Per-shape Chamfer + InlierRatio for globally best config
  D1  — Scatter: Chamfer vs InlierRatio (all configs, colour=stage)

Usage:
    python plot_staged_grid_search.py
"""

import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# ─── paths ───────────────────────────────────────────────────────────────────
SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
EXP_DIR      = PROJECT_ROOT / "experiments" / "staged_grid_search_stl"
PLOT_DIR     = EXP_DIR / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

# ─── style ───────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":    "sans-serif",
    "font.size":      11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "figure.dpi":     150,
    "savefig.bbox":   "tight",
    "savefig.pad_inches": 0.15,
})

CMAP          = "YlOrRd_r"   # lower = better for Chamfer
CMAP_COVERAGE = "YlGn"       # higher = better for inlier ratio
CMAP_PRIMS    = "Blues"      # primitive count

ALL_STAGE_NAMES = [
    "stage1_eps_tau",
    "stage2_residual_type",
    "stage3_inliers_m",
    "stage4_lambda_fscale",
    "stage5_chamfer_max",
    "stage6_graph",
    "stage7_misc",
    "stage8_surface",
    "stage9_joint_eps_lambda",
]

STAGE_LABELS = [
    "S1\neps+tau",
    "S2\nresidual",
    "S3\ninliers+m",
    "S4\nλ+fscale",
    "S5\nchmax",
    "S6\ngraph",
    "S7\nmisc",
    "S8\nsurface",
    "S9\njoint",
]


# ─── helpers ─────────────────────────────────────────────────────────────────
def load_csv(stage_name):
    path = EXP_DIR / stage_name / f"{stage_name}_metrics.csv"
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def to_float(val, default=np.nan):
    try:
        return float(val)
    except (ValueError, TypeError):
        return default


def _parse(v):
    if v == "None" or v is None:
        return None
    try:
        return float(v)
    except ValueError:
        return v


def _save(fig, fname):
    fig.savefig(PLOT_DIR / fname)
    plt.close(fig)
    print(f"  [OK] {fname}")


# ─── A1: Best Chamfer per stage ──────────────────────────────────────────────
def plot_a1():
    with open(EXP_DIR / "best_config.json") as f:
        cfg = json.load(f)

    stages   = cfg["stage_summary"]
    chamfers = [s["chamfer"] for s in stages]

    fig, ax = plt.subplots(figsize=(10, 4.5))
    colors = plt.cm.viridis(np.linspace(0.25, 0.85, len(chamfers)))
    bars   = ax.bar(STAGE_LABELS[:len(chamfers)], chamfers,
                    color=colors, edgecolor="black", linewidth=0.6, width=0.6)

    for bar, val in zip(bars, chamfers):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(chamfers) * 0.01,
                f"{val:.5f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_ylabel("Best Avg Chamfer Distance")
    ax.set_title("Best Chamfer Distance After Each Optimisation Stage")
    ax.set_ylim(0, max(chamfers) * 1.18)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    _save(fig, "A1_chamfer_per_stage.png")


# ─── generic heatmap ─────────────────────────────────────────────────────────
def plot_heatmap(stage_name, xkey, ykey, metric, title, cmap, fmt=".4f",
                 xlabel=None, ylabel=None, filename=None, annotate=True):
    rows   = load_csv(stage_name)
    x_vals = sorted(set(_parse(r[xkey]) for r in rows), key=lambda x: (x is None, x))
    y_vals = sorted(set(_parse(r[ykey]) for r in rows), key=lambda y: (y is None, y))

    grid = np.full((len(y_vals), len(x_vals)), np.nan)
    for r in rows:
        xi = x_vals.index(_parse(r[xkey]))
        yi = y_vals.index(_parse(r[ykey]))
        grid[yi, xi] = to_float(r[metric])

    figw = max(5, len(x_vals) * 1.2 + 1)
    figh = max(4, len(y_vals) * 0.9 + 1)
    fig, ax = plt.subplots(figsize=(figw, figh))
    im = ax.imshow(grid, cmap=cmap, aspect="auto", origin="lower")

    ax.set_xticks(range(len(x_vals)))
    ax.set_xticklabels([str(v) for v in x_vals])
    ax.set_yticks(range(len(y_vals)))
    ax.set_yticklabels([str(v) for v in y_vals])
    ax.set_xlabel(xlabel or xkey)
    ax.set_ylabel(ylabel or ykey)
    ax.set_title(title)

    if annotate:
        vmin, vmax = np.nanmin(grid), np.nanmax(grid)
        for i in range(len(y_vals)):
            for j in range(len(x_vals)):
                val = grid[i, j]
                if not np.isnan(val):
                    norm_val = (val - vmin) / (vmax - vmin + 1e-12)
                    color    = "white" if norm_val < 0.4 else "black"
                    ax.text(j, i, format(val, fmt),
                            ha="center", va="center", fontsize=8.5,
                            fontweight="bold", color=color)

    fig.colorbar(im, ax=ax, shrink=0.85)
    fname = filename or f"{stage_name}_{metric}_heatmap.png"
    _save(fig, fname)


# ─── B1/B2/B3: Stage 1 ───────────────────────────────────────────────────────
def plot_b1():
    plot_heatmap("stage1_eps_tau", "eps", "f1_tau", "Avg_Chamfer",
                 "Stage 1: eps × f1_tau → Avg Chamfer", CMAP,
                 xlabel="eps", ylabel="f1_tau", filename="B1_s1_chamfer_heatmap.png")


def plot_b2():
    plot_heatmap("stage1_eps_tau", "eps", "f1_tau", "Avg_InlRat",
                 "Stage 1: eps × f1_tau → Inlier Ratio", CMAP_COVERAGE,
                 xlabel="eps", ylabel="f1_tau", filename="B2_s1_inlrat_heatmap.png")


def plot_b3():
    plot_heatmap("stage1_eps_tau", "eps", "f1_tau", "Avg_Prims",
                 "Stage 1: eps × f1_tau → Avg Primitives", CMAP_PRIMS,
                 fmt=".1f", xlabel="eps", ylabel="f1_tau",
                 filename="B3_s1_prims_heatmap.png")


# ─── B4: Stage 2 bar ─────────────────────────────────────────────────────────
def plot_b4():
    rows    = load_csv("stage2_residual_type")
    labels  = [r["residual_type"] for r in rows]
    chamfer = [to_float(r["Avg_Chamfer"]) for r in rows]
    inlrat  = [to_float(r["Avg_InlRat"])  for r in rows]
    prims   = [to_float(r["Avg_Prims"])   for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    colors = ["#3b82f6", "#f97316"]

    for ax, vals, ylabel, title in zip(
        axes,
        [chamfer, inlrat, prims],
        ["Avg Chamfer", "Avg Inlier Ratio", "Avg Primitives"],
        ["Chamfer Distance (↓)", "Inlier Ratio (↑)", "Primitive Count"],
    ):
        bars = ax.bar(labels, vals, color=colors, edgecolor="black", linewidth=0.6, width=0.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() * 1.02,
                    f"{v:.5f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("Stage 2: Residual Type Comparison", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save(fig, "B4_s2_residual_type.png")


# ─── B5: Stage 3 ─────────────────────────────────────────────────────────────
def plot_b5():
    plot_heatmap("stage3_inliers_m", "m", "min_inliers", "Avg_Chamfer",
                 "Stage 3: m × min_inliers → Avg Chamfer", CMAP,
                 xlabel="m (RANSAC iterations)", ylabel="min_inliers",
                 filename="B5_s3_chamfer_heatmap.png")


# ─── B6: Stage 4 ─────────────────────────────────────────────────────────────
def plot_b6():
    plot_heatmap("stage4_lambda_fscale", "f_scale", "lambda_weight", "Avg_Chamfer",
                 "Stage 4: f_scale × lambda_weight → Avg Chamfer", CMAP,
                 xlabel="f_scale", ylabel="lambda_weight",
                 filename="B6_s4_chamfer_heatmap.png")


# ─── B7: Stage 5 line ────────────────────────────────────────────────────────
def plot_b7():
    rows = load_csv("stage5_chamfer_max")
    vals = sorted([(to_float(r["chamfer_max"]), to_float(r["Avg_Chamfer"])) for r in rows])
    x, y = zip(*vals)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(x, y, "o-", color="#6366f1", linewidth=2, markersize=8, markeredgecolor="black")
    for xi, yi in zip(x, y):
        ax.annotate(f"{yi:.5f}", (xi, yi), textcoords="offset points",
                    xytext=(0, 10), ha="center", fontsize=9, fontweight="bold")

    ax.set_xlabel("chamfer_max threshold")
    ax.set_ylabel("Avg Chamfer Distance")
    ax.set_title("Stage 5: Effect of chamfer_max on Fitting Quality")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    _save(fig, "B7_s5_chamfer_max.png")


# ─── B8: Stage 6 ─────────────────────────────────────────────────────────────
def plot_b8():
    plot_heatmap("stage6_graph",
                 "graph_normal_coherency_thresh",
                 "graph_coherency_consistency_thresh",
                 "Avg_Chamfer",
                 "Stage 6: Normal Coherency × Consistency → Avg Chamfer", CMAP,
                 xlabel="graph_normal_coherency_thresh",
                 ylabel="graph_coherency_consistency_thresh",
                 filename="B8_s6_graph_heatmap.png")


# ─── B9: Stage 7 faceted heatmap ─────────────────────────────────────────────
def plot_b9():
    """Stage 7 has 3 axes; show one heatmap panel per no_improve_patience value."""
    rows = load_csv("stage7_misc")

    nat_vals = sorted(set(_parse(r["normal_angle_thresh"]) for r in rows))
    mps_vals = sorted(set(_parse(r["min_patch_size"])      for r in rows))
    pat_vals = sorted(set(_parse(r["no_improve_patience"]) for r in rows))

    n_panels = len(pat_vals)
    fig, axes = plt.subplots(1, n_panels,
                             figsize=(max(4, len(mps_vals) * 1.1 + 1) * n_panels, max(4, len(nat_vals) * 0.9 + 1)),
                             squeeze=False)

    all_vals = [to_float(r["Avg_Chamfer"]) for r in rows if not np.isnan(to_float(r["Avg_Chamfer"]))]
    vmin = np.min(all_vals) if all_vals else 0.0
    vmax = np.percentile(all_vals, 90) if all_vals else 1.0

    for col, pat in enumerate(pat_vals):
        ax    = axes[0, col]
        grid  = np.full((len(nat_vals), len(mps_vals)), np.nan)
        panel = [r for r in rows if _parse(r["no_improve_patience"]) == pat]
        for r in panel:
            xi = mps_vals.index(_parse(r["min_patch_size"]))
            yi = nat_vals.index(_parse(r["normal_angle_thresh"]))
            grid[yi, xi] = to_float(r["Avg_Chamfer"])

        im = ax.imshow(grid, cmap=CMAP, aspect="auto", origin="lower",
                       vmin=vmin, vmax=vmax)
        ax.set_xticks(range(len(mps_vals)))
        ax.set_xticklabels([str(v) for v in mps_vals])
        ax.set_yticks(range(len(nat_vals)))
        ax.set_yticklabels([str(v) for v in nat_vals])
        ax.set_xlabel("min_patch_size")
        ax.set_ylabel("normal_angle_thresh" if col == 0 else "")
        ax.set_title(f"patience={int(pat)}")

        for i in range(len(nat_vals)):
            for j in range(len(mps_vals)):
                val = grid[i, j]
                if not np.isnan(val):
                    norm_val = (val - vmin) / (vmax - vmin + 1e-12)
                    color    = "white" if norm_val < 0.4 else "black"
                    ax.text(j, i, f"{val:.5f}",
                            ha="center", va="center", fontsize=8, fontweight="bold", color=color)

        fig.colorbar(im, ax=ax, shrink=0.85)

    fig.suptitle("Stage 7: normal_angle_thresh × min_patch_size → Avg Chamfer\n(panels = no_improve_patience)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    _save(fig, "B9_s7_misc_heatmap.png")


# ─── B10: Stage 8 ────────────────────────────────────────────────────────────
def plot_b10():
    plot_heatmap("stage8_surface", "lambda_surface", "n_surface_samples", "Avg_Chamfer",
                 "Stage 8: lambda_surface × n_surface_samples → Avg Chamfer", CMAP,
                 xlabel="lambda_surface", ylabel="n_surface_samples",
                 filename="B10_s8_surface_heatmap.png")


# ─── B11: Stage 9 ────────────────────────────────────────────────────────────
def plot_b11():
    plot_heatmap("stage9_joint_eps_lambda", "eps", "lambda_weight", "Avg_Chamfer",
                 "Stage 9: eps × lambda_weight → Avg Chamfer (joint re-tune)", CMAP,
                 xlabel="eps", ylabel="lambda_weight",
                 filename="B11_s9_joint_heatmap.png")


# ─── C1: Per-shape breakdown for globally best config ────────────────────────
def plot_c1():
    """Find the row with the globally lowest Avg_Chamfer across all stages."""
    best_row        = None
    best_chamfer    = np.inf
    best_stage_name = None

    for sname in ALL_STAGE_NAMES:
        for r in load_csv(sname):
            v = to_float(r["Avg_Chamfer"])
            if not np.isnan(v) and v < best_chamfer:
                best_chamfer    = v
                best_row        = r
                best_stage_name = sname

    if best_row is None:
        print("  [SKIP] C1 — no valid rows found")
        return

    # Discover shape names from column headers
    shapes = [k[len("Chamf_"):] for k in best_row if k.startswith("Chamf_")]

    chamfer_vals = [to_float(best_row.get(f"Chamf_{s}", np.nan))  for s in shapes]
    inlrat_vals  = [to_float(best_row.get(f"InlRat_{s}", np.nan)) for s in shapes]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(max(10, len(shapes) * 1.2 + 2), 4.5))
    colors = plt.cm.tab10(np.linspace(0, 1, len(shapes)))

    ax1.bar(shapes, chamfer_vals, color=colors, edgecolor="black", linewidth=0.6)
    for i, v in enumerate(chamfer_vals):
        if not np.isnan(v):
            ax1.text(i, v * 1.02, f"{v:.5f}", ha="center", va="bottom",
                     fontsize=8, fontweight="bold", rotation=45)
    ax1.set_ylabel("Chamfer Distance")
    ax1.set_title("Per-Shape Chamfer (Globally Best Config)")
    ax1.set_xlabel("STL Model")
    ax1.tick_params(axis="x", rotation=30)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.bar(shapes, inlrat_vals, color=colors, edgecolor="black", linewidth=0.6)
    for i, v in enumerate(inlrat_vals):
        if not np.isnan(v):
            ax2.text(i, v + 0.012, f"{v:.3f}", ha="center", va="bottom",
                     fontsize=8, fontweight="bold", rotation=45)
    ax2.set_ylabel("Inlier Ratio")
    ax2.set_title("Per-Shape Coverage (Globally Best Config)")
    ax2.set_xlabel("STL Model")
    ax2.set_ylim(0, 1.15)
    ax2.tick_params(axis="x", rotation=30)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    cfg_str = best_row.get("Config", "?")
    fig.suptitle(
        f"Best Config: {cfg_str}  (from {best_stage_name}, Avg Chamfer={best_chamfer:.5f})",
        fontsize=11, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    _save(fig, "C1_per_shape_breakdown.png")


# ─── D1: Scatter all configs ─────────────────────────────────────────────────
def plot_d1():
    colors = plt.cm.Set1(np.linspace(0, 1, len(ALL_STAGE_NAMES)))
    labels = [
        "S1: eps+tau", "S2: residual", "S3: inliers+m",
        "S4: λ+fscale", "S5: chmax", "S6: graph",
        "S7: misc", "S8: surface", "S9: joint",
    ]

    fig, ax = plt.subplots(figsize=(9, 6))
    for sname, label, color in zip(ALL_STAGE_NAMES, labels, colors):
        rows    = load_csv(sname)
        chamfer = [to_float(r["Avg_Chamfer"]) for r in rows]
        inlrat  = [to_float(r["Avg_InlRat"])  for r in rows]
        ax.scatter(inlrat, chamfer, c=[color], label=label, s=55, alpha=0.75,
                   edgecolors="black", linewidths=0.4)

    ax.set_xlabel("Avg Inlier Ratio")
    ax.set_ylabel("Avg Chamfer Distance")
    ax.set_title("All Configurations: Chamfer vs Coverage (all stages)")
    ax.legend(fontsize=8, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    _save(fig, "D1_chamfer_vs_inlrat_scatter.png")


# ─── main ─────────────────────────────────────────────────────────────────────
def main():
    print(f"Saving plots to: {PLOT_DIR}\n")
    plot_a1()
    plot_b1()
    plot_b2()
    plot_b3()
    plot_b4()
    plot_b5()
    plot_b6()
    plot_b7()
    plot_b8()
    plot_b9()
    plot_b10()
    plot_b11()
    plot_c1()
    plot_d1()
    n = len(list(PLOT_DIR.glob("*.png")))
    print(f"\nDone — {n} plots saved to {PLOT_DIR}")


if __name__ == "__main__":
    main()
