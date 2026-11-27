"""Render comparison plots for all 10 STL probe meshes.

Produces, for each ``<id>.stl`` in ``src/data/stl_files``:
    <id>__comparison.png  -- input cloud (left) vs. extracted clusters (right).

The output naming and folder layout match what
``extras/report/main.tex`` expects: the files are written to both

  * ``figures/`` (top-level project folder used by the report's
    \\graphicspath)
  * ``extras/report/Images/`` (the self-contained Overleaf bundle)
  * ``extras/presentation/figs/`` (the Beamer deck)

so a single run is enough to refresh all three locations.

Two configurations are available:

* ``CONFIG_FULL``   - the staged-search final values from Table 5 of
                      the report; produces the same numbers as
                      ``experiments/staged_grid_search_stl/stage7_misc``.
                      Each mesh takes ~30-90 s on a developer laptop.

* ``CONFIG_QUICK``  - reduced budget; takes ~5-15 s per mesh but
                      may leave several meshes empty
                      (1005276, 39643, 44102, 52073, 90279).

By default ``CONFIG = CONFIG_FULL``. The user can pass
``--quick`` on the CLI to use the reduced-budget variant when the
machine is slow or the goal is just a quick visual sanity check.

Usage:
    python render_all_stls.py            # full budget, all 10 meshes
    python render_all_stls.py 37384      # full budget, one mesh
    python render_all_stls.py --quick    # quick budget, all 10
"""
from __future__ import annotations
import sys, time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

THIS = Path(__file__).resolve()
PROJECT = THIS.parents[2]
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT))

from sq_fitting.io import load_stl_as_point_cloud
from sq_fitting.solvers import sequential_RANSAC


# -- Output folders ----------------------------------------------------------
OUT_DIRS = [
    PROJECT / "figures",
    PROJECT / "extras" / "report" / "Images",
    PROJECT / "extras" / "presentation" / "figs",
]
for d in OUT_DIRS:
    d.mkdir(parents=True, exist_ok=True)


# -- Configurations ----------------------------------------------------------
# Full-budget settings: identical to Table 5 in the report
# (and to the ``experiments/staged_grid_search_stl/stage7_misc`` final row).
CONFIG_FULL = dict(
    eps=0.05, max_models=10, min_inliers=25, m=200, seed=0,
    verbose=False, plot_intermediate=False, improvement_plot=False,
    lambda_weight=0.3, loss="soft_l1", f_scale=0.5,
    no_improve_patience=40, refinement_mode="e1_e2",
    max_aspect_ratio=12.0, normal_angle_thresh=60.0,
    chamfer_max=0.15, residual_type="radial",
    graph_normal_coherency_thresh=0.5,
    graph_coherency_consistency_thresh=0.85,
    mss_size=40, local_k_patches=12,
    lambda_size=0.05, lambda_surface=0.0, n_surface_samples=200,
    min_cc_size=20, min_patch_size=20, cc_merge_dist=None,
)
N_POINTS_FULL = 2000

# Reduced-budget settings (~5-15 s per mesh; matches the renders that
# fit inside the 45 s sandbox timeout I used during development).
CONFIG_QUICK = dict(
    eps=0.08, max_models=2, min_inliers=15, m=30, seed=42,
    verbose=False, plot_intermediate=False, improvement_plot=False,
    lambda_weight=0.3, loss="soft_l1", f_scale=0.5,
    no_improve_patience=40, refinement_mode="e1_e2",
    max_aspect_ratio=12.0, normal_angle_thresh=75.0,
    chamfer_max=0.20, residual_type="radial",
    graph_normal_coherency_thresh=0.5,
    graph_coherency_consistency_thresh=0.85,
    mss_size=40, local_k_patches=10,
    lambda_size=0.05, lambda_surface=0.0, n_surface_samples=100,
    min_cc_size=15, min_patch_size=10,
)
N_POINTS_QUICK = 500


STL_IDS = ["1005276", "131969", "1344040", "37384", "39643",
           "44102", "488050", "52073", "678267", "90279"]


def render_one(stl_path: Path, config, n_points: int):
    points, normals = load_stl_as_point_cloud(str(stl_path),
                                              n_points=n_points, seed=42)
    pmin = points.min(axis=0)
    scale = float((points.max(axis=0) - pmin).max())
    points_norm = (points - pmin) / scale
    t0 = time.time()
    models = sequential_RANSAC(points_norm, normals, **config)
    dt = time.time() - t0

    fig = plt.figure(figsize=(13, 5))
    cmap = plt.cm.tab10
    ax_in = fig.add_subplot(1, 2, 1, projection="3d")
    ax_in.scatter(points_norm[:, 0], points_norm[:, 1], points_norm[:, 2],
                  c="dimgrey", s=6, alpha=0.7)
    ax_in.set_title(f"Input cloud ({len(points_norm)} pts)")
    ax_in.set_xlabel("x"); ax_in.set_ylabel("y"); ax_in.set_zlabel("z")

    ax_ex = fig.add_subplot(1, 2, 2, projection="3d")
    assignment = np.full(len(points_norm), -1, dtype=int)
    for i, m in enumerate(models or []):
        assignment[m["inlier_indices"]] = i
    unassigned = assignment == -1
    if unassigned.any():
        ax_ex.scatter(points_norm[unassigned, 0], points_norm[unassigned, 1],
                      points_norm[unassigned, 2],
                      c="lightgrey", s=6, alpha=0.5, label="unassigned")
    for i in range(len(models or [])):
        mask = assignment == i
        ax_ex.scatter(points_norm[mask, 0], points_norm[mask, 1], points_norm[mask, 2],
                      c=[cmap(i % 10)], s=10, alpha=0.95, label=f"Primitive {i+1}")
    ax_ex.set_title(f"Extracted ({len(models or [])} primitives, {dt:.1f}s)")
    ax_ex.legend(loc="upper right", fontsize=7, markerscale=2)
    ax_ex.set_xlabel("x"); ax_ex.set_ylabel("y"); ax_ex.set_zlabel("z")

    plt.tight_layout()
    for d in OUT_DIRS:
        fig.savefig(d / f"{stl_path.stem}__comparison.png",
                    dpi=120, bbox_inches="tight")
    plt.close(fig)
    return len(models or []), dt


def main(argv):
    quick = "--quick" in argv
    argv = [a for a in argv if not a.startswith("--")]
    explicit_ids = argv[1:]
    config, n_points = ((CONFIG_QUICK, N_POINTS_QUICK) if quick
                        else (CONFIG_FULL, N_POINTS_FULL))
    todo = explicit_ids or STL_IDS
    label = "QUICK" if quick else "FULL"
    print(f"[{label}] n_points={n_points} m={config['m']} "
          f"max_models={config['max_models']}")
    print(f"[{label}] meshes: {todo}")
    for sid in todo:
        stl = PROJECT / "src" / "data" / "stl_files" / f"{sid}.stl"
        if not stl.exists():
            print(f"[skip] {sid}: file not found"); continue
        try:
            n, dt = render_one(stl, config, n_points)
            print(f"[ok ] {sid}: {n} primitives in {dt:.1f}s")
        except Exception as exc:
            print(f"[err] {sid}: {exc}")


if __name__ == "__main__":
    main(sys.argv)
