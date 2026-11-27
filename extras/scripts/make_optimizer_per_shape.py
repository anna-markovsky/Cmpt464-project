"""Build prettier per-shape error charts from the optimizer grid search.

Reads:
  experiments/new/grid_search_optimizer/grid_search_metrics.csv        -- no-noise
  experiments/new/grid_search_optimizer_withnoise_0.00/grid_search_metrics.csv -- noisy

Writes (both as side-by-side panels: per-shape bars + heatmap):
  extras/report/Images/Fine-Tuning/optimizer/grid_search_per_shape.png
  extras/report/Images/Fine-Tuning/optimizer/noise_grid_per_shape.png
"""
from __future__ import annotations
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
OUT = PROJECT / "extras" / "report" / "Images" / "Fine-Tuning" / "optimizer"
OUT.mkdir(parents=True, exist_ok=True)

SHAPES = ["Sphere", "Smooth_Cushion", "Sharp_Cube", "Octahedron", "Elongated_Cylinder"]
SHAPE_LABEL = ["Sphere", "Smooth\nCushion", "Sharp\nCube", "Octahedron", "Elongated\nCylinder"]


def load_rows(path: Path, prefix: str):
    rows = list(csv.DictReader(open(path)))
    out = []
    for r in rows:
        rec = dict(
            lw=float(r["Lambda_Weight"]),
            loss=r["Loss"],
            fs=float(r["F_Scale"]),
            avg=float(r["Avg_Alg_Error"]),
            per_shape=[float(r[f"{prefix}{s}"]) for s in SHAPES],
        )
        out.append(rec)
    return out


def per_shape_chart(rows, title, out_path, *, top_n=5, ymax=None):
    rows = sorted(rows, key=lambda r: r["avg"])[:top_n]
    err = np.array([r["per_shape"] for r in rows]) * 1000  # to x10^-3

    fig = plt.figure(figsize=(12.5, 5.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[3, 1.4], wspace=0.25)
    ax_b = fig.add_subplot(gs[0])
    ax_t = fig.add_subplot(gs[1]); ax_t.axis("off")

    palette = ["#1B2A4E", "#0F766E", "#0D9488", "#94A3B8", "#C0392B"]
    hatches = ["", "//", "..", "xx", "--"]
    nshape = len(SHAPES)
    ngroup = len(rows)
    width = 0.16
    x = np.arange(nshape)

    labels = [f"$\\lambda$={r['lw']:.1f}, {r['loss']}, $f$={r['fs']:.1f}"
              for r in rows]
    for i in range(ngroup):
        ax_b.bar(x + (i - (ngroup - 1) / 2) * width, err[i],
                 width=width, color=palette[i], edgecolor="white",
                 linewidth=0.6, label=labels[i], hatch=hatches[i])
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(SHAPE_LABEL, fontsize=10)
    ax_b.set_ylabel(r"Algebraic error  ($\times 10^{-3}$)", fontsize=11)
    ax_b.set_title(f"Top-{top_n} configurations by average algebraic error",
                   fontsize=12, pad=8, color="#1B2A4E")
    if ymax is not None:
        ax_b.set_ylim(0, ymax)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.grid(axis="y", ls=":", alpha=0.4)
    ax_b.legend(loc="upper left", fontsize=9, frameon=False)

    # Right panel: a compact summary table
    rank_cells = [["#", "Config", "Mean ×10⁻³"]]
    for i, r in enumerate(rows):
        rank_cells.append([str(i + 1), labels[i].replace("$", "").replace("\\", ""),
                           f"{r['avg'] * 1000:.2f}"])
    tbl = ax_t.table(cellText=rank_cells[1:], colLabels=rank_cells[0],
                     loc="upper left", cellLoc="left",
                     colWidths=[0.06, 0.62, 0.30])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1.0, 1.4)
    for k, cell in tbl.get_celld().items():
        cell.set_edgecolor("#CBD5E1")
        if k[0] == 0:
            cell.set_facecolor("#1B2A4E")
            cell.set_text_props(color="white", weight="bold")
    ax_t.set_title("Ranking", fontsize=11, color="#1B2A4E", loc="left")

    fig.suptitle(title, fontsize=13.5, color="#1B2A4E", weight="bold",
                 y=1.01)
    plt.tight_layout()
    plt.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("  wrote", out_path)


if __name__ == "__main__":
    clean = load_rows(
        PROJECT / "experiments" / "new" / "grid_search_optimizer" /
        "grid_search_metrics.csv", "Alg_Err_")
    noisy = load_rows(
        PROJECT / "experiments" / "new" / "grid_search_optimizer_withnoise_0.00" /
        "grid_search_metrics.csv", "Avg_Alg_Err_")

    per_shape_chart(clean,
                    "Optimizer ablation -- no noise",
                    OUT / "grid_search_per_shape.png", top_n=5)
    per_shape_chart(noisy,
                    "Optimizer ablation -- $\\sigma_{\\text{noise}}=0.20$",
                    OUT / "noise_grid_per_shape.png", top_n=5)
    print("Done.")
