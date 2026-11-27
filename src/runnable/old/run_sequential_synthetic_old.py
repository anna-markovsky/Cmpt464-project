import sys
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import re as _re

SRC_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC_DIR))

from sq_fitting.solvers import sequential_RANSAC, competitive_reassignment, primitive_fission
from sq_fitting.visualization import plot_superquadric_fit


# -- Configuration ------------------------------------------------------------
# Available datasets in src/data/superquadrics_multi/:
#   bird_clean.txt / bird_no_outliers.txt / bird_with_outliers.txt
#   cat_clean.txt / cat_no_outliers.txt / cat_with_outliers.txt
#   random_disjoint_clean.txt / random_disjoint_no_outliers.txt / random_disjoint_with_outliers.txt
#   random_joint_clean.txt / random_joint_no_outliers.txt / random_joint_with_outliers.txt
#   spheres_clean.txt / spheres_no_outliers.txt / spheres_with_outliers.txt
DATASET     = "bird_clean.txt"

_DATA_ROOT = SRC_DIR / "data" / "superquadrics_multi"
# Strip "_clean", "_no_outliers", "_with_outliers", or "_noise_X.XX" suffix
# to get the shared labels file stem.
_base = _re.sub(r"_(clean|no_outliers|with_outliers|noise_\d+\.\d+)\.txt$", "", DATASET)
_data_candidates = [
    _DATA_ROOT / DATASET,
    _DATA_ROOT / _base / DATASET,
]
DATA_FILE = next((candidate for candidate in _data_candidates if candidate.exists()), None)
if DATA_FILE is None:
    raise FileNotFoundError(
        f"Could not locate dataset '{DATASET}'. Checked: "
        + ", ".join(str(candidate) for candidate in _data_candidates)
    )
LABELS_FILE = _DATA_ROOT / _base / f"{_base}_labels.json"

N_POINTS    = 2000     # subsample target
MAX_MODELS  = 10
MIN_INLIERS = 20       # slightly lower than 25 — joint scenes have small primitives (Dice, smaller cushions) that get fragmented; 20 rescues legitimate small-primitive fits
RANSAC_M    = 200      # higher than original (80) — joint CCs containing multiple primitives need more trials to find an MSS that lands entirely on one primitive
PLOT_INTERMEDIATE = False   # show a 3D plot per primitive as it gets accepted (blocking — you have to close each window). Off speeds up debugging significantly; the final comparison + per-primitive grid still appears at the end either way.

# Single knob for clean vs noise tuning. Old `noise_X.XX` datasets are still
# accepted here, but this repo currently uses `clean`, `no_outliers`, and
# `with_outliers` filenames.
if DATASET.endswith("_clean.txt"):
    NOISE_LEVEL = 0.0
elif DATASET.endswith(("_no_outliers.txt", "_with_outliers.txt")):
    NOISE_LEVEL = 0.10
else:
    _noise_match = _re.search(r"_noise_(\d+\.\d+)\.txt$", DATASET)
    NOISE_LEVEL = float(_noise_match.group(1)) if _noise_match else 0.0
EPS         = max(0.05, NOISE_LEVEL + 0.02)

LAMBDA_WEIGHT       = 0.3
LOSS                = "soft_l1"
F_SCALE             = 0.5
PATIENCE            = 40
MAX_ASPECT_RATIO    = 12.0  # tolerates flat coins (~10:1, with margin to avoid floating-point boundary rejection) and bricks (~4:1); needle-fit risk is suppressed by radial residual + lambda_size + chamfer gate
NORMAL_ANGLE_THRESH = 60.0
CHAMFER_MAX         = 0.15  # filtered + jittered data still has chamfer floor close to clean since the filter ate outliers; clean default works.
RESIDUAL_TYPE       = "radial"   # "algebraic" (ε∈[0.3,1.3], smooth shapes only) or "radial" (ε∈[0.1,1.9], handles sharp cubes/bricks)
GRAPH_NORMAL_COHERENCY = 0.5     # |n_i·n_j| < this is a candidate edge to drop. 0.0 disables coherency entirely.
GRAPH_COHERENCY_CONSISTENCY = 0.85  # ADAPTIVE mode: a low-coherency edge is only cut when both endpoints sit in *smooth* regions (mean |dot| ≥ this). Sharp single-primitive corners survive (mixed normals lower local consistency); inter-primitive junctions are still cut. Set to None to revert to strict cutting.
MSS_SIZE              = 40       # total points per RANSAC minimal sample (~4× the 11 SQ params for a robust LSQ basin)
LOCAL_K_PATCHES       = 12       # MSS draws from this many nearest patches around a random seed. Graph-rooted consensus expansion grows the inlier set to the full primitive regardless of MSS span; K only needs to be large enough that the candidate fit lands in the right LSQ basin.
LAMBDA_SIZE           = 0.05     # Solina volume penalty. With outliers filtered out, slab/needle risk is back to clean baseline.
LAMBDA_SURFACE        = 0.0      # surface→data half of chamfer in the LSQ loss: 0 disables. Even small values (~0.5) over-smooth sharp ε shapes (cube→sphere). lambda_size + chamfer gate already prevent ballooning.
N_SURFACE_SAMPLES     = 200      # # of canonical-frame surface samples per Jacobian evaluation when lambda_surface > 0
MIN_CC_SIZE           = 20       # connectivity filter: keep ALL graph-CCs with ≥ this many inliers (not just the largest). Lets anisotropic primitives (brick, coin) survive when consensus splits them across components. Set high (e.g. 1e9) for legacy "largest CC only".
MIN_PATCH_SIZE        = 20       # patch granularity. Reverting to default 20 — graph-rooted consensus expansion is the principled fix for primitive coverage, not patch density.
CC_MERGE_DIST         = None     # auto = 1.5 × graph_radius. None works for both clean and filtered-noise data.

# Post-extraction refinement: competitive Chamfer-based reassignment.
# Each cloud point is reassigned to the primitive whose surface it's
# closest to (within ε), then each primitive is refit on its updated
# inlier set. Iterates until assignments stabilise. Project-rubric
# framing: Chamfer-based penalty against over-extended primitives.
COMPETITIVE_REASSIGN          = True    # set False to skip refinement (compare ablation)
COMPETITIVE_REASSIGN_ITERS    = 3       # max iterations; usually converges in 1-2
COMPETITIVE_SURFACE_SAMPLES   = 500     # per-primitive surface samples for KD-tree

# Primitive fission (rubric: geometric-consistency refinement against
# over-extension). Detects single-fit primitives whose inliers form
# two spatially-separated clusters (joint scenes' merged Spindle+Rugby_Oval
# style) and splits them into two separate fits.
PRIMITIVE_FISSION             = True
FISSION_BIMODALITY_FACTOR     = 2.5     # inter-centre / max intra-spread ratio threshold for "two clusters"
FISSION_GAP_FACTOR            = 3.0     # cross-cluster nearest-neighbour gap > FISSION_GAP_FACTOR × eps to trigger split

# Outlier pre-filter: drop points with fewer than DENSITY_MIN_NEIGHBORS neighbors
# within DENSITY_FILTER_RADIUS (in normalised coords). Strips the sparse
# inter-primitive "noise bridge" before the graph is built.
# Engages automatically when NOISE_LEVEL > 0; clean datasets skip it (no outliers).
DENSITY_FILTER_RADIUS = 0.2 if NOISE_LEVEL > 0 else 0.0 #Original 0.05
DENSITY_MIN_NEIGHBORS = 5 #Original 3


# -- Load dataset (x y z nx ny nz instance_id) -------------------------------

print(f"Loading {DATASET} ...")
with open(DATA_FILE, "r") as f:
    rows = [ln for ln in f if not ln.startswith("#") and not ln.startswith("x")]
data = np.loadtxt(rows)

points  = data[:, 0:3]
normals = data[:, 3:6]
labels  = data[:, 6].astype(int)

if len(points) > N_POINTS:
    rng = np.random.default_rng(0)
    sel = rng.choice(len(points), size=N_POINTS, replace=False)
    points, normals, labels = points[sel], normals[sel], labels[sel]

# Normalise bbox to [0,1] so EPS is meaningful regardless of dataset units
# `points_origin` and `scale` define the affine map (p_world - origin) / scale,
# which we'll re-apply to the ground-truth SQ params to draw them on the
# normalised cloud.
points_origin = points.min(axis=0)
bbox = points.max(axis=0) - points_origin
scale = float(np.max(bbox))
points_norm = (points - points_origin) / scale

print(f"  {len(points_norm)} points  |  "
      f"bbox after normalisation: {points_norm.max(axis=0) - points_norm.min(axis=0)}")

# Density-based outlier pre-filter: removes sparse "between-primitive"
# noise that would bridge otherwise-disconnected primitives via the graph.
if DENSITY_FILTER_RADIUS > 0:
    from scipy.spatial import cKDTree
    _tree = cKDTree(points_norm)
    _counts = _tree.query_ball_point(points_norm, DENSITY_FILTER_RADIUS, return_length=True)
    _keep = _counts >= DENSITY_MIN_NEIGHBORS
    n_drop = int((~_keep).sum())
    if n_drop > 0:
        print(f"  Density filter: dropped {n_drop} sparse outlier points "
              f"(< {DENSITY_MIN_NEIGHBORS} neighbours within r={DENSITY_FILTER_RADIUS})")
        points_norm = points_norm[_keep]
        normals    = normals[_keep]
        labels     = labels[_keep]

# Ground-truth instance count
gt_ids = np.unique(labels[labels >= 0])
print(f"  Ground-truth primitives: {len(gt_ids)} (instance ids: {gt_ids.tolist()})")
if LABELS_FILE.exists():
    with open(LABELS_FILE) as f:
        gt = json.load(f)
    for entry in gt:
        p = entry["parameters"]
        print(f"    [{entry['instance_id']}] {entry['shape_class']:>14s}  "
              f"a=({p['a1']:.3f},{p['a2']:.3f},{p['a3']:.3f})  "
              f"eps=({p['eps1']:.2f},{p['eps2']:.2f})")


# -- Run sequential GAIR-RANSAC ----------------------------------------------

models = sequential_RANSAC(
    points_norm,
    normals,
    eps=EPS,
    max_models=MAX_MODELS,
    min_inliers=MIN_INLIERS,
    m=RANSAC_M,
    seed=0,
    verbose=True,
    plot_intermediate=PLOT_INTERMEDIATE,
    improvement_plot=False,
    lambda_weight=LAMBDA_WEIGHT,
    loss=LOSS,
    f_scale=F_SCALE,
    no_improve_patience=PATIENCE,
    refinement_mode="e1_e2",
    max_aspect_ratio=MAX_ASPECT_RATIO,
    normal_angle_thresh=NORMAL_ANGLE_THRESH,
    chamfer_max=CHAMFER_MAX,
    residual_type=RESIDUAL_TYPE,
    graph_normal_coherency_thresh=GRAPH_NORMAL_COHERENCY,
    graph_coherency_consistency_thresh=GRAPH_COHERENCY_CONSISTENCY,
    mss_size=MSS_SIZE,
    local_k_patches=LOCAL_K_PATCHES,
    lambda_size=LAMBDA_SIZE,
    lambda_surface=LAMBDA_SURFACE,
    n_surface_samples=N_SURFACE_SAMPLES,
    min_cc_size=MIN_CC_SIZE,
    min_patch_size=MIN_PATCH_SIZE,
    cc_merge_dist=CC_MERGE_DIST,
)

print(f"\nExtracted {len(models)} primitives (pre-refinement).")
for i, m in enumerate(models):
    p = m["params"]
    print(f"  Primitive {i+1}: {m['n_inliers']} inliers | "
          f"scales=({p[0]:.3f},{p[1]:.3f},{p[2]:.3f}) | "
          f"shape=({p[3]:.2f},{p[4]:.2f})")

# ─── COMPETITIVE REASSIGNMENT REFINEMENT ──────────────────────────────────
# Post-extraction refinement using Chamfer-based competitive assignment.
# Each cloud point is reclaimed by the nearest primitive's surface;
# primitives that were over-extended in the sequential pass shed their
# stolen points and refit tighter; primitives that were under-claimed
# absorb the points reassigned to them.
if COMPETITIVE_REASSIGN and models:
    print("\n=== Competitive reassignment refinement ===")
    models = competitive_reassignment(
        models,
        points_norm,
        normals=normals,
        eps=EPS,
        n_iters=COMPETITIVE_REASSIGN_ITERS,
        n_surface_samples=COMPETITIVE_SURFACE_SAMPLES,
        min_inliers=MIN_INLIERS,
        lambda_weight=LAMBDA_WEIGHT,
        loss=LOSS,
        f_scale=F_SCALE,
        residual_type=RESIDUAL_TYPE,
        lambda_size=LAMBDA_SIZE,
        max_aspect_ratio=MAX_ASPECT_RATIO,
        verbose=True,
    )

    print(f"\nAfter competitive reassignment: {len(models)} primitives.")
    for i, m in enumerate(models):
        p = m["params"]
        print(f"  Primitive {i+1}: {m['n_inliers']} inliers | "
              f"scales=({p[0]:.3f},{p[1]:.3f},{p[2]:.3f}) | "
              f"shape=({p[3]:.2f},{p[4]:.2f})")

# ─── PRIMITIVE FISSION ────────────────────────────────────────────────────
# Detect mixture-fits: primitives whose inliers form two spatially-
# separated clusters (typical sequential-RANSAC failure on joint scenes
# where two touching ground-truth primitives get covered by one SQ).
# Split them into two separate fits when both halves validate.
if PRIMITIVE_FISSION and models:
    print("\n=== Primitive fission ===")
    models = primitive_fission(
        models,
        points_norm,
        normals=normals,
        eps=EPS,
        min_inliers=MIN_INLIERS,
        bimodality_factor=FISSION_BIMODALITY_FACTOR,
        gap_factor=FISSION_GAP_FACTOR,
        max_aspect_ratio=MAX_ASPECT_RATIO,
        lambda_weight=LAMBDA_WEIGHT,
        loss=LOSS,
        f_scale=F_SCALE,
        residual_type=RESIDUAL_TYPE,
        lambda_size=LAMBDA_SIZE,
        verbose=True,
    )

# ─── COMPETITIVE REASSIGNMENT (second pass) ───────────────────────────────
# After fission, run reassignment again so points near the boundary
# between the newly-split sub-primitives get correctly assigned.
if COMPETITIVE_REASSIGN and PRIMITIVE_FISSION and models:
    print("\n=== Competitive reassignment (post-fission cleanup) ===")
    models = competitive_reassignment(
        models, points_norm, normals=normals, eps=EPS,
        n_iters=COMPETITIVE_REASSIGN_ITERS,
        n_surface_samples=COMPETITIVE_SURFACE_SAMPLES,
        min_inliers=MIN_INLIERS,
        lambda_weight=LAMBDA_WEIGHT, loss=LOSS, f_scale=F_SCALE,
        residual_type=RESIDUAL_TYPE, lambda_size=LAMBDA_SIZE,
        max_aspect_ratio=MAX_ASPECT_RATIO, verbose=True,
    )

print(f"\nFinal: {len(models)} primitives (post-refinement).")
for i, m in enumerate(models):
    p = m["params"]
    print(f"  Primitive {i+1}: {m['n_inliers']} inliers | "
          f"scales=({p[0]:.3f},{p[1]:.3f},{p[2]:.3f}) | "
          f"shape=({p[3]:.2f},{p[4]:.2f})")


# -- Visualise ----------------------------------------------------------------

# Comparison plot: ground-truth labels vs. extracted-primitive assignment.
# Use the same colormap so visually corresponding clusters get similar hues.
fig_cmp = plt.figure(figsize=(14, 6))
cmap = plt.cm.tab10

ax_gt = fig_cmp.add_subplot(1, 2, 1, projection="3d")
gt_unique = np.unique(labels)
for lbl in gt_unique:
    mask = labels == lbl
    color = "lightgrey" if lbl == -1 else cmap(int(lbl) % 10)
    name = "outlier" if lbl == -1 else f"GT {int(lbl)}"
    ax_gt.scatter(
        points_norm[mask, 0], points_norm[mask, 1], points_norm[mask, 2],
        c=[color], s=6, alpha=0.85, label=name,
    )
ax_gt.set_title(f"Ground truth ({len(gt_unique[gt_unique >= 0])} primitives)")
ax_gt.legend(loc="upper right", fontsize=7, markerscale=2)
ax_gt.set_xlabel("x"); ax_gt.set_ylabel("y"); ax_gt.set_zlabel("z")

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
plt.show()

if not models:
    print("No primitives to plot.")
    sys.exit(0)

fig = plt.figure(figsize=(6 * len(models), 5))
for i, m in enumerate(models):
    ax = fig.add_subplot(1, len(models), i + 1, projection="3d")
    plot_superquadric_fit(
        data=points_norm,
        params=m["params"],
        inliers=m["inlier_indices"],
        title=f"Primitive {i+1} ({m['n_inliers']} pts)",
        ax=ax,
        show=False,
    )

plt.tight_layout()
# Save the per-primitive grid before the SQ-surface overlay figure
_save_stem = DATASET.replace(".txt", "")
_out_dir = SRC_DIR.parent / "figures"
_out_dir.mkdir(exist_ok=True)
fig.savefig(_out_dir / f"{_save_stem}__per_primitive.png", dpi=120, bbox_inches="tight")
fig_cmp.savefig(_out_dir / f"{_save_stem}__comparison.png", dpi=120, bbox_inches="tight")
plt.show()


# -- SQ-surface overlay: ground-truth surfaces vs fitted surfaces ----------

from sq_fitting.sampling import sample_superquadric_surface
from scipy.spatial.transform import Rotation as _Rot

def _gt_to_sq_params(entry, origin, scale):
    """Convert a labels.json entry to an 11-param SQ vector in the runner's
    normalized [0,1] frame. Translation/scales rescale by `scale`,
    Euler XYZ degrees -> axis-angle rotvec."""
    p = entry["parameters"]
    pose = entry["pose"]
    a = np.array([p["a1"], p["a2"], p["a3"]], dtype=float) / scale
    e1, e2 = float(p["eps1"]), float(p["eps2"])
    t_world = np.array(pose["translation_xyz"], dtype=float)
    t_norm = (t_world - origin) / scale
    rotvec = _Rot.from_euler("xyz", pose["rotation_euler_xyz"], degrees=True).as_rotvec()
    return np.array([
        a[0], a[1], a[2], e1, e2,
        rotvec[0], rotvec[1], rotvec[2],
        t_norm[0], t_norm[1], t_norm[2],
    ], dtype=float)

# Build GT params (if labels available)
gt_sq_params_list = []
if LABELS_FILE.exists():
    with open(LABELS_FILE) as f:
        gt_entries = json.load(f)
    for entry in gt_entries:
        try:
            gt_sq_params_list.append((entry["instance_id"], _gt_to_sq_params(entry, points_origin, scale)))
        except Exception:
            pass

fig_surf = plt.figure(figsize=(14, 6))

# Left panel: cloud + GT surfaces
ax_gt = fig_surf.add_subplot(1, 2, 1, projection="3d")
ax_gt.scatter(points_norm[:, 0], points_norm[:, 1], points_norm[:, 2],
              c="lightgrey", s=4, alpha=0.4)
for inst_id, gt_params in gt_sq_params_list:
    surf = sample_superquadric_surface(gt_params, n_points=600)
    color = cmap(int(inst_id) % 10)
    ax_gt.scatter(surf[:, 0], surf[:, 1], surf[:, 2], c=[color], s=3, alpha=0.6,
                  label=f"GT {inst_id}")
ax_gt.set_title(f"Ground-truth SQ surfaces ({len(gt_sq_params_list)} primitives)")
ax_gt.legend(loc="upper right", fontsize=7, markerscale=2)
ax_gt.set_xlabel("x"); ax_gt.set_ylabel("y"); ax_gt.set_zlabel("z")

# Right panel: cloud + fitted surfaces
ax_fit = fig_surf.add_subplot(1, 2, 2, projection="3d")
ax_fit.scatter(points_norm[:, 0], points_norm[:, 1], points_norm[:, 2],
               c="lightgrey", s=4, alpha=0.4)
for i, m in enumerate(models):
    try:
        surf = sample_superquadric_surface(m["params"], n_points=600)
    except Exception:
        continue
    color = cmap(i % 10)
    ax_fit.scatter(surf[:, 0], surf[:, 1], surf[:, 2], c=[color], s=3, alpha=0.6,
                   label=f"Primitive {i+1}")
ax_fit.set_title(f"Fitted SQ surfaces ({len(models)} primitives)")
ax_fit.legend(loc="upper right", fontsize=7, markerscale=2)
ax_fit.set_xlabel("x"); ax_fit.set_ylabel("y"); ax_fit.set_zlabel("z")

plt.tight_layout()
fig_surf.savefig(_out_dir / f"{_save_stem}__surfaces.png", dpi=120, bbox_inches="tight")
print(f"\nSaved figures to: {_out_dir}/")
print(f"  {_save_stem}__comparison.png")
print(f"  {_save_stem}__per_primitive.png")
print(f"  {_save_stem}__surfaces.png")
plt.show()
