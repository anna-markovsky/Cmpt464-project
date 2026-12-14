import sys
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
# Allow running as `python src/runnable/run_sequential_ply.py`
SRC_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC_DIR))

from sq_fitting.io import load_stl_as_point_cloud
from sq_fitting.solvers import sequential_RANSAC, global_multi_model_RANSAC
from sq_fitting.visualization import plot_superquadric_fit, plot_sphere_fit
from sq_fitting.process_ply import process_ply


# -- Configuration ------------------------------------------------------------
# Mirrors run_sequential_synthetic.py — same pipeline tuning applies to real
# STL meshes as to the synthetic dataset.
# Ardilla : 37384
# Circles Together: 1344040
# Bird: 131969

STL_FILE    = SRC_DIR / "data" / "ply_files" / "surface_points.ply" #This is hardcoded to sofa TODO: make this robust and not hardcoded
PRIMITIVE_TYPE = "superquadric"
N_POINTS    = 2000     # points sampled from the STL surface
MAX_MODELS  = 15       # extra slots absorb chamfer/coverage skip retries
MIN_INLIERS = 15       # stop if best model has fewer inliers
RANSAC_M    = 1000      # RANSAC iterations per primitive (run in parallel). Higher than synthetic default — STLs of curved open surfaces (e.g. heart lobes) often need more trials to find an MSS sample that yields a non-degenerate fit.
EPS         = 0.025     # inlier threshold in normalised [0,1] coords
LAMBDA_WEIGHT       = 0.3
LOSS                = "soft_l1"
F_SCALE             = 0.5
PATIENCE            = 40
MAX_ASPECT_RATIO    = 12.0  # tolerates flat coins (~10:1) and bricks (~4:1)
NORMAL_ANGLE_THRESH = 75.0
CHAMFER_MAX         = 0.15
RESIDUAL_TYPE       = "radial"   # "algebraic" (ε∈[0.3,1.3], smooth shapes only) or "radial" (ε∈[0.1,2.0], handles sharp cubes/bricks/octahedra)
GRAPH_NORMAL_COHERENCY = 0.5     # |n_i·n_j| < this is a candidate edge to drop. 0.0 disables coherency.
GRAPH_COHERENCY_CONSISTENCY = 0.1  # ADAPTIVE mode: low-coherency edge cut only when both endpoints sit in *smooth* regions. Sharp single-primitive corners survive (mixed normals lower local consistency); inter-primitive junctions still cut.
MSS_SIZE              = 40       # total points per RANSAC minimal sample (~4× the 11 SQ params)
LOCAL_K_PATCHES       = 12       # MSS draws from this many nearest patches around a random seed
LAMBDA_SIZE           = 0.05     # Solina volume penalty (radial residual only): pulls SQ to its tightest covering size
LAMBDA_SURFACE        = 0.0      # surface→data half of chamfer in the LSQ loss: 0 disables (over-smooths sharp ε)
N_SURFACE_SAMPLES     = 200      # # of surface samples per Jacobian when lambda_surface > 0
MIN_CC_SIZE           = 20       # connectivity filter: keep ALL graph-CCs with ≥ this many inliers (legacy was largest CC only)
MIN_PATCH_SIZE        = 20       # patch granularity
CC_MERGE_DIST         = None     # merge spatially-close CCs into one primitive cluster (handles thin primitives split by graph radius). None → 1.5×graph_radius (auto). 0 → disable.


# -- Run sequential GAIR-RANSAC ----------------------------------------------
# Import and normalize the .ply file
points_norm, normals, spacing = process_ply(STL_FILE)
EPS = 2.5 * spacing
models = global_multi_model_RANSAC(
    primitive_type="superquadric",
    data=points_norm,
    normals=normals,
    eps=EPS,
    max_models=MAX_MODELS,
    m=RANSAC_M,
    seed=42,
    min_inliers=MIN_INLIERS,
    verbose=True,
    residual_type="algebraic",
)
#models = sequential_RANSAC(
#    primitive_type=PRIMITIVE_TYPE,
#    data=points_norm,
#    normals=normals,
#    eps=EPS,
#    max_models=MAX_MODELS,
#    min_inliers=MIN_INLIERS,
#   m=RANSAC_M,
#    seed=0,
#    verbose=True,
#   plot_intermediate=True,
#    improvement_plot=False,
#    lambda_weight=LAMBDA_WEIGHT,
#    loss=LOSS,
#    f_scale=F_SCALE,
#    no_improve_patience=PATIENCE,
#    refinement_mode="e1_e2",
#    max_aspect_ratio=MAX_ASPECT_RATIO,
#    normal_angle_thresh=NORMAL_ANGLE_THRESH,
#    chamfer_max=CHAMFER_MAX,
#    residual_type=RESIDUAL_TYPE,
#    graph_normal_coherency_thresh=GRAPH_NORMAL_COHERENCY,
#    graph_coherency_consistency_thresh=GRAPH_COHERENCY_CONSISTENCY,
#    mss_size=MSS_SIZE,
#    local_k_patches=LOCAL_K_PATCHES,
#    lambda_size=LAMBDA_SIZE,
#    lambda_surface=LAMBDA_SURFACE,
#    n_surface_samples=N_SURFACE_SAMPLES,
#    min_cc_size=MIN_CC_SIZE,
#    min_patch_size=MIN_PATCH_SIZE,
#    cc_merge_dist=CC_MERGE_DIST,
#)

print(f"\nExtracted {len(models)} primitives.")
for i, m in enumerate(models):
    p = m["params"]
    print(f"  Primitive {i+1}: {m['n_inliers']} inliers | "
          f"scales=({p[0]:.3f},{p[1]:.3f},{p[2]:.3f}) | ")
        #  f"shape=({p[3]:.2f},{p[4]:.2f})")


# -- Visualise ----------------------------------------------------------------

# Comparison plot: full point cloud (greyscale) on the left, extracted-
# primitive assignment on the right. Mirrors the synthetic runner — there's
# no ground truth for an arbitrary STL, but seeing which points each fit
# claimed reveals segmentation quality at a glance.
fig_cmp = plt.figure(figsize=(14, 6))
cmap = plt.cm.tab10

ax_in = fig_cmp.add_subplot(1, 2, 1, projection="3d")
ax_in.scatter(points_norm[:, 0], points_norm[:, 1], points_norm[:, 2],
              c="dimgrey", s=6, alpha=0.7)
ax_in.set_title(f"Input cloud ({len(points_norm)} pts)")
ax_in.set_xlabel("x"); ax_in.set_ylabel("y"); ax_in.set_zlabel("z")

ax_ex = fig_cmp.add_subplot(1, 2, 2, projection="3d")
assignment = np.full(len(points_norm), -1, dtype=int)
for i, m in enumerate(models):
    assignment[m["inlier_indices"]] = i
unassigned_mask = assignment == -1
ax_ex.scatter(
    points_norm[unassigned_mask, 0], points_norm[unassigned_mask, 1], points_norm[unassigned_mask, 2],
    c="lightgrey", s=6, alpha=0.5, label="unassigned",
)
for i in range(len(models)):
    mask = assignment == i
    ax_ex.scatter(
        points_norm[mask, 0], points_norm[mask, 1], points_norm[mask, 2],
        c=[cmap(i % 10)], s=10, alpha=0.95, label=f"Primitive {i+1}",
    )
ax_ex.set_title(f"Extracted ({len(models)} primitives)")
ax_ex.legend(loc="upper right", fontsize=7, markerscale=2)
ax_ex.set_xlabel("x"); ax_ex.set_ylabel("y"); ax_ex.set_zlabel("z")

plt.tight_layout()
_save_stem = STL_FILE.stem
_out_dir = SRC_DIR / "experiments" / "figure_results" / "multimodel_results"
_out_dir.mkdir(exist_ok=True)
fig_cmp.savefig(_out_dir / f"{_save_stem}__comparison.png", dpi=120, bbox_inches="tight")
plt.show()

if not models:
    print("No primitives to plot.")
    sys.exit(0)

fig = plt.figure(figsize=(6 * len(models), 5))
for i, m in enumerate(models):
    ax = fig.add_subplot(1, len(models), i + 1, projection="3d")
    if (PRIMITIVE_TYPE == "sphere"):
        plot_sphere_fit(
            data=points_norm,
            params=m["params"],
            inliers=m["inlier_indices"],
            title=f"Primitive {i+1} ({m['n_inliers']} pts)",
            ax=ax,
            show=False,
        )
    else:
        plot_superquadric_fit(
            data=points_norm,
            params=m["params"],
            inliers=m["inlier_indices"],
            title=f"Primitive {i+1} ({m['n_inliers']} pts)",
            ax=ax,
            show=False,
        )

plt.tight_layout()
fig.savefig(_out_dir / f"{_save_stem}__per_primitive.png", dpi=120, bbox_inches="tight")
plt.show()


# -- SQ-surface overlay: cloud + fitted surfaces ---------------------------
# No ground truth available for arbitrary STLs, so this single-panel view
# just overlays the fitted SQ surface samples on the input cloud.

from sq_fitting.sampling import sample_superquadric_surface, sample_sphere_surface

fig_surf = plt.figure(figsize=(8, 7))
ax_fit = fig_surf.add_subplot(1, 1, 1, projection="3d")
ax_fit.scatter(points_norm[:, 0], points_norm[:, 1], points_norm[:, 2],
               c="lightgrey", s=4, alpha=0.4)
for i, m in enumerate(models):
    try:
        if (PRIMITIVE_TYPE == "sphere"):  
            surf = sample_sphere_surface(m["params"], n_points=600)
        else:
            surf = sample_superquadric_surface(m["params"], n_points=600)
    except Exception:
        continue
    color = cmap(i % 10)
    ax_fit.scatter(surf[:, 0], surf[:, 1], surf[:, 2], c=[color], s=3, alpha=0.6,
                   label=f"Primitive {i+1}")
ax_fit.set_title(f"Fitted SQ surfaces over input cloud ({len(models)} primitives)")
ax_fit.legend(loc="upper right", fontsize=7, markerscale=2)
ax_fit.set_xlabel("x"); ax_fit.set_ylabel("y"); ax_fit.set_zlabel("z")

plt.tight_layout()
fig_surf.savefig(_out_dir / f"{_save_stem}__surfaces.png", dpi=120, bbox_inches="tight")
print(f"\nSaved figures to: {_out_dir}/")
print(f"  {_save_stem}__comparison.png")
print(f"  {_save_stem}__per_primitive.png")
print(f"  {_save_stem}__surfaces.png")
plt.show()
accepted_params = [m["params"] for m in models]

# pretty version 
from sq_fitting.sampling import (
    sample_superquadric_surface,
    sample_sphere_surface
)

fig = plt.figure(figsize=(12, 9))
ax = fig.add_subplot(111, projection="3d")

# Original point cloud
ax.scatter(
    points_norm[:, 0],
    points_norm[:, 1],
    points_norm[:, 2],
    c="lightgrey",
    s=3,
    alpha=0.25,
    label="Original point cloud"
)

# Generate and plot each fitted primitive surface
for i, model in enumerate(models):

    params = model["params"]

    if PRIMITIVE_TYPE == "sphere":
        surface = sample_sphere_surface(
            params,
            n_points=2000
        )
    else:
        surface = sample_superquadric_surface(
            params,
            n_points=2000
        )

    color = cmap(i % 10)

    ax.scatter(
        surface[:, 0],
        surface[:, 1],
        surface[:, 2],
        c=[color],
        s=3,
        alpha=0.75,
        label=f"Primitive {i+1}"
    )

ax.set_title(
    f"Primitive Reconstruction - {len(models)} Fitted Primitives"
)

ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")

ax.legend(loc="upper right", fontsize=8)

# Equal axis scaling
all_points = np.vstack([
    points_norm,
    *[
        sample_sphere_surface(m["params"], n_points=2000)
        if PRIMITIVE_TYPE == "sphere"
        else sample_superquadric_surface(m["params"], n_points=2000)
        for m in models
    ]
]) if models else points_norm

center = (all_points.max(axis=0) + all_points.min(axis=0)) / 2
radius = (all_points.max(axis=0) - all_points.min(axis=0)).max() / 2

ax.set_xlim(center[0] - radius, center[0] + radius)
ax.set_ylim(center[1] - radius, center[1] + radius)
ax.set_zlim(center[2] - radius, center[2] + radius)

plt.tight_layout()

fig.savefig(
    _out_dir / f"{_save_stem}__reconstruction.png",
    dpi=180,
    bbox_inches="tight"
)

plt.show()

print(f"Saved reconstruction: {_save_stem}__reconstruction.png")



from sq_fitting.evaluate import evaluate_union
#for threshold in [0.01, 0.02, 0.04]:
evaluation = evaluate_union(
        PRIMITIVE_TYPE,
        original_points=points_norm,
        fitted_params=accepted_params,
        n_samples_per_primitive=2000,
        threshold=0.02,
)