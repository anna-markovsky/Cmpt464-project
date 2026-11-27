"""
Report figures – stl_files dataset.

Runs sequential RANSAC (+ competitive reassignment + primitive fission)
on every STL file in src/data/stl_files/ and saves one 3-panel figure
per file to
    experiments/report_figures/stl/

Parameters match the tuned table in the project report.
"""

import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC_DIR))

from sq_fitting.io import load_stl_as_point_cloud
from sq_fitting.solvers import sequential_RANSAC, competitive_reassignment, primitive_fission
from sq_fitting.sampling import sample_superquadric_surface


# ---------------------------------------------------------------------------
# Tuned parameters (from report Table)
# ---------------------------------------------------------------------------
EPS                         = 0.08
F1_TAU                      = 0.40
RESIDUAL_TYPE               = "radial"
RANSAC_M                    = 300
MIN_INLIERS                 = 20
LAMBDA_WEIGHT               = 0.30
F_SCALE                     = 0.50
CHAMFER_MAX                 = 0.20
GRAPH_NORMAL_COHERENCY      = 0.50
GRAPH_COHERENCY_CONSISTENCY = 0.85
NORMAL_ANGLE_THRESH         = 75.0
MIN_PATCH_SIZE              = 10
PATIENCE                    = 40
LAMBDA_SURFACE              = 0.0
N_SURFACE_SAMPLES           = 100

# Fixed parameters
MAX_MODELS         = 10
MSS_SIZE           = 40
LOCAL_K_PATCHES    = 12
REFINE_MAX_ITERS   = 15
INNER_RANSAC_ITERS = 5
LOSS               = "soft_l1"

# Not in table – kept at validated defaults
LAMBDA_SIZE      = 0.05
MIN_CC_SIZE      = 20
MAX_ASPECT_RATIO = 12.0
CC_MERGE_DIST    = None

# Competitive reassignment
CR_ITERS           = 3
CR_SURFACE_SAMPLES = 500

# Primitive fission
FISSION_BIMODALITY = 2.5
FISSION_GAP        = 3.0

# Dataset
N_POINTS = 2000
STL_DIR  = SRC_DIR / "data" / "stl_files"

CMAP    = plt.cm.tab10
OUT_DIR = SRC_DIR.parent / "experiments" / "report_figures" / "stl"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _style_ax(ax, title, fontsize=9):
    ax.set_title(title, fontsize=fontsize, pad=4)
    ax.set_xlabel("x", fontsize=7, labelpad=2)
    ax.set_ylabel("y", fontsize=7, labelpad=2)
    ax.set_zlabel("z", fontsize=7, labelpad=2)
    ax.tick_params(labelsize=5, pad=1)
    ax.set_box_aspect([1, 1, 1])
    ax.view_init(elev=22, azim=45)


def _assignment_array(models, n_pts):
    a = np.full(n_pts, -1, dtype=int)
    for i, m in enumerate(models):
        a[m["inlier_indices"]] = i
    return a


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
stl_files = sorted(STL_DIR.glob("*.stl"))
if not stl_files:
    print(f"No STL files found in {STL_DIR}")
    sys.exit(1)

for stl_path in stl_files:
    print(f"\n{'='*60}\nProcessing  {stl_path.name} ...")

    # --- load & normalise ---------------------------------------------------
    pts, nrm = load_stl_as_point_cloud(str(stl_path), n_points=N_POINTS, seed=0)

    origin = pts.min(axis=0)
    scale  = float(np.max(pts.max(axis=0) - origin))
    pts_n  = (pts - origin) / scale

    print(f"  {len(pts_n)} points | "
          f"bbox {(pts_n.max(0)-pts_n.min(0)).round(3).tolist()}")

    # --- run RANSAC + refinement --------------------------------------------
    models = sequential_RANSAC(
        pts_n, nrm,
        eps=EPS, max_models=MAX_MODELS, min_inliers=MIN_INLIERS,
        m=RANSAC_M, seed=0, verbose=True, plot_intermediate=False,
        improvement_plot=False,
        f1_tau=F1_TAU,
        lambda_weight=LAMBDA_WEIGHT, loss=LOSS, f_scale=F_SCALE,
        no_improve_patience=PATIENCE,
        refinement_mode="e1_e2",
        refinement_max_iters=REFINE_MAX_ITERS,
        inner_ransac_iters=INNER_RANSAC_ITERS,
        max_aspect_ratio=MAX_ASPECT_RATIO,
        normal_angle_thresh=NORMAL_ANGLE_THRESH,
        chamfer_max=CHAMFER_MAX,
        residual_type=RESIDUAL_TYPE,
        graph_normal_coherency_thresh=GRAPH_NORMAL_COHERENCY,
        graph_coherency_consistency_thresh=GRAPH_COHERENCY_CONSISTENCY,
        mss_size=MSS_SIZE, local_k_patches=LOCAL_K_PATCHES,
        lambda_size=LAMBDA_SIZE,
        lambda_surface=LAMBDA_SURFACE, n_surface_samples=N_SURFACE_SAMPLES,
        min_cc_size=MIN_CC_SIZE, min_patch_size=MIN_PATCH_SIZE,
        cc_merge_dist=CC_MERGE_DIST,
    )

    if models:
        models = competitive_reassignment(
            models, pts_n, normals=nrm, eps=EPS,
            n_iters=CR_ITERS, n_surface_samples=CR_SURFACE_SAMPLES,
            min_inliers=MIN_INLIERS, lambda_weight=LAMBDA_WEIGHT,
            loss=LOSS, f_scale=F_SCALE, residual_type=RESIDUAL_TYPE,
            lambda_size=LAMBDA_SIZE, max_aspect_ratio=MAX_ASPECT_RATIO,
            verbose=True,
        )

    if models:
        models = primitive_fission(
            models, pts_n, normals=nrm, eps=EPS,
            min_inliers=MIN_INLIERS,
            bimodality_factor=FISSION_BIMODALITY, gap_factor=FISSION_GAP,
            max_aspect_ratio=MAX_ASPECT_RATIO,
            lambda_weight=LAMBDA_WEIGHT, loss=LOSS, f_scale=F_SCALE,
            residual_type=RESIDUAL_TYPE, lambda_size=LAMBDA_SIZE,
            verbose=True,
        )
        models = competitive_reassignment(
            models, pts_n, normals=nrm, eps=EPS,
            n_iters=CR_ITERS, n_surface_samples=CR_SURFACE_SAMPLES,
            min_inliers=MIN_INLIERS, lambda_weight=LAMBDA_WEIGHT,
            loss=LOSS, f_scale=F_SCALE, residual_type=RESIDUAL_TYPE,
            lambda_size=LAMBDA_SIZE, max_aspect_ratio=MAX_ASPECT_RATIO,
            verbose=True,
        )

    print(f"  → {len(models)} primitives (final)")

    stem = stl_path.stem

    # --- figure : 3 panels --------------------------------------------------
    #   col 0 : input cloud (grey)
    #   col 1 : extracted point assignment (coloured by primitive)
    #   col 2 : fitted SQ surfaces + grey cloud
    fig = plt.figure(figsize=(15, 5))
    fig.suptitle(f"STL  {stem}", fontsize=11, fontweight="bold", y=1.01)

    # -- col 0 : input cloud -------------------------------------------------
    ax0 = fig.add_subplot(1, 3, 1, projection="3d")
    ax0.scatter(pts_n[:, 0], pts_n[:, 1], pts_n[:, 2],
                c="dimgrey", s=5, alpha=0.7)
    _style_ax(ax0, f"Input cloud  ({len(pts_n)} pts)")

    # -- col 1 : extracted ---------------------------------------------------
    ax1 = fig.add_subplot(1, 3, 2, projection="3d")
    asn = _assignment_array(models, len(pts_n))
    ax1.scatter(pts_n[asn == -1, 0], pts_n[asn == -1, 1], pts_n[asn == -1, 2],
                c="lightgrey", s=4, alpha=0.35, label="unassigned")
    for i in range(len(models)):
        mask = asn == i
        ax1.scatter(pts_n[mask, 0], pts_n[mask, 1], pts_n[mask, 2],
                    c=[CMAP(i % 10)], s=7, alpha=0.9, label=f"P{i+1}")
    ax1.legend(loc="upper right", fontsize=6, markerscale=2, framealpha=0.6)
    _style_ax(ax1, f"Extracted  ({len(models)} primitives)")

    # -- col 2 : fitted SQ surfaces ------------------------------------------
    ax2 = fig.add_subplot(1, 3, 3, projection="3d")
    ax2.scatter(pts_n[:, 0], pts_n[:, 1], pts_n[:, 2],
                c="lightgrey", s=3, alpha=0.25)
    for i, m in enumerate(models):
        try:
            surf = sample_superquadric_surface(m["params"], n_points=600)
        except Exception:
            continue
        ax2.scatter(surf[:, 0], surf[:, 1], surf[:, 2],
                    c=[CMAP(i % 10)], s=3, alpha=0.65, label=f"P{i+1}")
    ax2.legend(loc="upper right", fontsize=6, markerscale=2, framealpha=0.6)
    _style_ax(ax2, f"Fitted SQ surfaces  ({len(models)})")

    plt.tight_layout()
    out = OUT_DIR / f"{stem}_result.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")

print(f"\nAll STL report figures saved to:\n  {OUT_DIR}/")
