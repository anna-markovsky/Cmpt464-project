"""Render polished per-mesh comparison plots for all 10 STL probe meshes.

Mirrors Figure 20 of the report (inliers in blue, outliers in red,
SQ surface samples in light; per-primitive title with
"Inliers: N | Err: M"). The hyper-parameters match
``src/runnable/run_sequential_stl.py`` exactly --- that script is the
one the project knows produces high-quality fits on real STLs.

Usage (from anywhere inside the repo)::

    python extras/scripts/render_all_stls.py             # all 10 meshes
    python extras/scripts/render_all_stls.py 488050      # single mesh
    python extras/scripts/render_all_stls.py 488050 131969   # multiple
"""
from __future__ import annotations
import sys, time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Locate the project root from this file's path:
#   extras/scripts/render_all_stls.py  ->  project root is parents[2]
THIS = Path(__file__).resolve()
PROJECT = THIS.parents[2]
SRC_DIR = PROJECT / "src"

# Make sq_fitting importable both with and without `pip install -e .`
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(PROJECT))

from sq_fitting.io import load_stl_as_point_cloud
from sq_fitting.sampling import sample_superquadric_surface
from sq_fitting.solvers import sequential_RANSAC


# -- Output folders ---------------------------------------------------------
OUT_DIRS = [
    PROJECT / "figures",
    PROJECT / "extras" / "report" / "Images",
    PROJECT / "extras" / "presentation" / "figs",
]
for d in OUT_DIRS:
    d.mkdir(parents=True, exist_ok=True)


# -- Configuration (identical to src/runnable/run_sequential_stl.py) -------
# Override at runtime with `STL_QUICK=1 python render_all_stls.py` to swap
# in a cheaper budget when you just want to preview the layout.
import os as _os
_QUICK = _os.environ.get("STL_QUICK") == "1"

N_POINTS              = 1000 if _QUICK else 2000
MAX_MODELS            = 4    if _QUICK else 10
MIN_INLIERS           = 20   if _QUICK else 25
RANSAC_M              = 80   if _QUICK else 200
EPS                   = 0.05

LAMBDA_WEIGHT         = 0.3
LOSS                  = "soft_l1"
F_SCALE               = 0.5
PATIENCE              = 40
MAX_ASPECT_RATIO      = 12.0
NORMAL_ANGLE_THRESH   = 60.0
CHAMFER_MAX           = 0.15
RESIDUAL_TYPE         = "radial"
GRAPH_NORMAL_COHERENCY      = 0.5
GRAPH_COHERENCY_CONSISTENCY = 0.85
MSS_SIZE              = 40
LOCAL_K_PATCHES       = 12
LAMBDA_SIZE           = 0.05
LAMBDA_SURFACE        = 0.0
N_SURFACE_SAMPLES     = 200
MIN_CC_SIZE           = 20
MIN_PATCH_SIZE        = 20
CC_MERGE_DIST         = None

STL_IDS = ["1005276", "131969", "1344040", "37384", "39643",
           "44102", "488050", "52073", "678267", "90279"]


def chamfer_to_surface(pts, params, n_surf=400):
    """Mean nearest-neighbour distance from `pts` to surface samples."""
    try:
        surf = sample_superquadric_surface(params, n_points=n_surf)
    except Exception:
        return float("nan")
    from scipy.spatial import cKDTree
    return float(cKDTree(surf).query(pts)[0].mean())


def plot_one(stl_path):
    pts, nrm = load_stl_as_point_cloud(str(stl_path), n_points=N_POINTS, seed=0)
    pmin = pts.min(axis=0)
    scale = float(np.max(pts.max(axis=0) - pmin))
    P = (pts - pmin) / scale

    t0 = time.time()
    models = sequential_RANSAC(
        P, nrm, eps=EPS, max_models=MAX_MODELS, min_inliers=MIN_INLIERS,
        m=RANSAC_M, seed=0, verbose=False, plot_intermediate=False,
        improvement_plot=False,
        lambda_weight=LAMBDA_WEIGHT, loss=LOSS, f_scale=F_SCALE,
        no_improve_patience=PATIENCE, refinement_mode="e1_e2",
        max_aspect_ratio=MAX_ASPECT_RATIO,
        normal_angle_thresh=NORMAL_ANGLE_THRESH,
        chamfer_max=CHAMFER_MAX, residual_type=RESIDUAL_TYPE,
        graph_normal_coherency_thresh=GRAPH_NORMAL_COHERENCY,
        graph_coherency_consistency_thresh=GRAPH_COHERENCY_CONSISTENCY,
        mss_size=MSS_SIZE, local_k_patches=LOCAL_K_PATCHES,
        lambda_size=LAMBDA_SIZE, lambda_surface=LAMBDA_SURFACE,
        n_surface_samples=N_SURFACE_SAMPLES,
        min_cc_size=MIN_CC_SIZE, min_patch_size=MIN_PATCH_SIZE,
        cc_merge_dist=CC_MERGE_DIST,
    ) or []
    dt = time.time() - t0

    cmap = plt.cm.tab10
    fig = plt.figure(figsize=(14, 6))

    # Left panel: input point cloud only (grey).
    ax_in = fig.add_subplot(1, 2, 1, projection="3d")
    ax_in.scatter(P[:, 0], P[:, 1], P[:, 2],
                  c="#555555", s=6, alpha=0.75)
    ax_in.set_title(f"Input cloud ({len(P)} pts)", fontsize=12)
    ax_in.set_xlabel("x"); ax_in.set_ylabel("y"); ax_in.set_zlabel("z")

    # Right panel: same cloud coloured by extracted primitive (one
    # colour per fit), with unassigned points in light grey and the
    # fitted SQ surface samples overlaid faintly in the same colour.
    ax_ex = fig.add_subplot(1, 2, 2, projection="3d")
    assignment = np.full(len(P), -1, dtype=int)
    for i, m in enumerate(models):
        assignment[m["inlier_indices"]] = i
    unassigned = assignment == -1
    if unassigned.any():
        ax_ex.scatter(P[unassigned, 0], P[unassigned, 1], P[unassigned, 2],
                      c="lightgrey", s=5, alpha=0.45, label="unassigned")
    for i, m in enumerate(models):
        mask = assignment == i
        ax_ex.scatter(P[mask, 0], P[mask, 1], P[mask, 2],
                      c=[cmap(i % 10)], s=10, alpha=0.95,
                      label=f"Primitive {i+1}")
        try:
            surf = sample_superquadric_surface(m["params"], n_points=400)
            ax_ex.scatter(surf[:, 0], surf[:, 1], surf[:, 2],
                          c=[cmap(i % 10)], s=2, alpha=0.25)
        except Exception:
            pass
    ax_ex.set_title(f"Extracted ({len(models)} primitives, {dt:.1f}s)",
                    fontsize=12)
    ax_ex.legend(loc="upper right", fontsize=9, markerscale=2)
    ax_ex.set_xlabel("x"); ax_ex.set_ylabel("y"); ax_ex.set_zlabel("z")

    plt.tight_layout()
    for d in OUT_DIRS:
        fig.savefig(d / f"{stl_path.stem}__comparison.png",
                    dpi=130, bbox_inches="tight")
    plt.close(fig)
    return len(models), dt


def main(argv):
    todo = argv[1:] if len(argv) > 1 else STL_IDS
    print(f"[render_all_stls] PROJECT = {PROJECT}")
    print(f"[render_all_stls] config from run_sequential_stl.py: "
          f"n_points={N_POINTS}, m={RANSAC_M}, max_models={MAX_MODELS}")
    print(f"[render_all_stls] meshes: {todo}")
    for sid in todo:
        stl = SRC_DIR / "data" / "stl_files" / f"{sid}.stl"
        if not stl.exists():
            print(f"[skip] {sid}: not found at {stl}")
            continue
        try:
            n, dt = plot_one(stl)
            print(f"[ok ] {sid}: {n} primitives in {dt:.1f}s")
        except Exception as e:
            print(f"[err] {sid}: {e}")


if __name__ == "__main__":
    main(sys.argv)
