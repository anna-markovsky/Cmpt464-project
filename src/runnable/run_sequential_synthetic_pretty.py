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


# Extract dataset name from arguments (e.g. --random_disjoint --clean, or --random_joint_clean)
dataset_filename = None
shape_arg = None
variant_arg = None

_KNOWN_VARIANTS = ["clean", "no_outliers", "with_outliers"]

for arg in sys.argv[1:]:
    if arg.startswith("--"):
        val = arg[2:]
        if val.endswith(".txt"):
            dataset_filename = val
            break
        elif val in _KNOWN_VARIANTS or val.startswith("noise_"):
            variant_arg = val
        else:
            # Handle single-argument combo without .txt (e.g. --bird_clean)
            is_full = False
            for v in _KNOWN_VARIANTS:
                if val.endswith("_" + v):
                    dataset_filename = val + ".txt"
                    is_full = True
                    break
            if not is_full:
                shape_arg = val

if not dataset_filename:
    if shape_arg and variant_arg:
        dataset_filename = f"{shape_arg}_{variant_arg}.txt"
    elif shape_arg:
        dataset_filename = f"{shape_arg}_clean.txt"
    elif variant_arg:
        dataset_filename = f"random_disjoint_{variant_arg}.txt"
    else:
        dataset_filename = "random_disjoint_clean.txt"

# -- Configuration ------------------------------------------------------------
# Available clean datasets in src/data/superquadrics_multi/:
#   basic_spheres_clean.txt   (6k pts, ~simple)
#   bird_clean.txt            (10k pts, 5 primitives — Rugby_Oval, Sphere, Double_Cone, 2 Cushions)
#   cat_clean.txt             (30k pts)
#   random_disjoint_clean.txt (8k pts)
#   random_joint_clean.txt    (14k pts)
DATASET     = dataset_filename
_base = _re.sub(r"_(clean|noise_\d+\.\d+|with_outliers|no_outliers)\.txt$", "", DATASET)

DATA_FILE   = SRC_DIR  / "data" / "superquadrics_multi" / _base / DATASET
LABELS_FILE = SRC_DIR / "data" / "superquadrics_multi" / _base / f"{_base}_labels.json"

N_POINTS    = 2000     # subsample target
MAX_MODELS  = 10
MIN_INLIERS = 20       # slightly lower than 25 — joint scenes have small primitives (Dice, smaller cushions) that get fragmented; 20 rescues legitimate small-primitive fits
RANSAC_M    = 200      # higher than original (80) — joint CCs containing multiple primitives need more trials to find an MSS that lands entirely on one primitive
PLOT_INTERMEDIATE = False   # show a 3D plot per primitive as it gets accepted (blocking — you have to close each window). Off speeds up debugging significantly; the final comparison + per-primitive grid still appears at the end either way.

CASE_NOISE = "0"  # "0" for clean, or "0.10" / "0.20" / "0.30" for noisy+outliers datasets
_NOISE_PRESETS = {
    "0": {
        "eps": 0.05,
        "chamfer_max": 0.15,
        "lambda_size": 0.05,
        "density_filter_radius": 0.0,
        "density_min_neighbors": 5,
        "density_filter_min_ratio": 0.0,
        "graph_coherency_consistency": 0.85,
        "local_k_patches": 12,
    },
    "0.10": {
        "eps": 0.10,
        "chamfer_max": 0.35,
        "lambda_size": 0.15,
        "density_filter_radius": 0.05,
        "density_min_neighbors": 3,
        "density_filter_min_ratio": 0.10,
        "graph_coherency_consistency": 0.70,
        "local_k_patches": 12,
    },
    "0.20": {
        "eps": 0.15,
        "chamfer_max": 0.35,
        "lambda_size": 0.18,
        "density_filter_radius": 0.1,
        "density_min_neighbors": 4,
        "density_filter_min_ratio": 0.10,
        "graph_coherency_consistency": 0.85,
        "local_k_patches": 12,
    },
    "0.30": {
        "eps": 0.18,
        "chamfer_max": 0.35,
        "lambda_size": 0.20,
        "density_filter_radius": 0.2,
        "density_min_neighbors": 5,
        "density_filter_min_ratio": 0.10,
        "graph_coherency_consistency": 0.85,
        "local_k_patches": 12,
    },
}
_dataset_noise = "0"
_noise_match = _re.search(r"_noise_(\d+\.\d+)\.txt$", DATASET)
if _noise_match:
    _dataset_noise = _noise_match.group(1)
elif DATASET.endswith("_clean.txt"):
    _dataset_noise = "0"
elif DATASET.endswith("_with_outliers.txt") or DATASET.endswith("_no_outliers.txt"):
    _dataset_noise = "0.10"
else:
    raise ValueError(f"Cannot infer noise preset from DATASET: {DATASET}")

if CASE_NOISE != _dataset_noise:
    print(
        f"[Config] CASE_NOISE={CASE_NOISE} does not match DATASET={DATASET}; "
        f"using dataset-derived noise preset {_dataset_noise}."
    )
    CASE_NOISE = _dataset_noise

if CASE_NOISE not in _NOISE_PRESETS:
    raise ValueError(f"Invalid CASE_NOISE: {CASE_NOISE}")
_noise_cfg = _NOISE_PRESETS[CASE_NOISE]

EPS = _noise_cfg["eps"]


LAMBDA_WEIGHT       = 0.3
LOSS                = "soft_l1"
F_SCALE             = 0.5
PATIENCE            = 40
MAX_ASPECT_RATIO    = 12.0  # tolerates flat coins (~10:1, with margin to avoid floating-point boundary rejection) and bricks (~4:1); needle-fit risk is suppressed by radial residual + lambda_size + chamfer gate
NORMAL_ANGLE_THRESH = 60.0
RESIDUAL_TYPE       = "radial"   # "algebraic" (ε∈[0.3,1.3], smooth shapes only) or "radial" (ε∈[0.1,1.9], handles sharp cubes/bricks)
GRAPH_NORMAL_COHERENCY = 0.5     # |n_i·n_j| < this is a candidate edge to drop. 0.0 disables coherency entirely.
GRAPH_COHERENCY_CONSISTENCY = _noise_cfg["graph_coherency_consistency"]  # ADAPTIVE mode: a low-coherency edge is only cut when both endpoints sit in *smooth* regions (mean |dot| >= this). Driven per-preset: clean uses 0.70 (more eager contact-face cuts → separates bird's cushion+Double_Cone), noisy presets keep the legacy 0.85.
MSS_SIZE              = 40       # total points per RANSAC minimal sample (~4× the 11 SQ params for a robust LSQ basin)
LOCAL_K_PATCHES       = _noise_cfg["local_k_patches"]  # MSS draws from this many nearest patches around a random seed. Clean preset uses 5 so MSS stays LOCAL on small multi-primitive CCs (bird's cushion+Double_Cone); noisy presets keep 12 (graph-rooted consensus expansion handles big primitives).
CHAMFER_MAX         = _noise_cfg["chamfer_max"]  # The chamfer floor rises with noise, so noisier presets need more headroom.
LAMBDA_SIZE         = _noise_cfg["lambda_size"]  # Higher on noisy data to discourage slab/needle fits from over-claiming points.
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
# Engages automatically for noisy presets; clean datasets skip it.
DENSITY_FILTER_RADIUS = _noise_cfg["density_filter_radius"]
DENSITY_MIN_NEIGHBORS = _noise_cfg["density_min_neighbors"]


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
    density_filter_min_ratio=_noise_cfg["density_filter_min_ratio"],# Maybe not neccesary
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

# ═════════════════════════════════════════════════════════════════════════════
# PRETTY 2-PANEL FIGURE (Ground truth | Extracted) with translucent SQ surfaces
# Everything above this line is IDENTICAL to run_sequential_synthetic.py
# (same pipeline, same params, same post-extraction chain).
# ═════════════════════════════════════════════════════════════════════════════
from sq_fitting.sampling import _superquadric_surface_xyz_vec  # noqa: E402
from scipy.spatial.transform import Rotation as _Rot  # noqa: E402


def _sq_mesh(params, n=42):
    """Build an SQ surface mesh in the runner's frame.

    `params[5:8]` is interpreted as an axis-angle ROTATION VECTOR — the same
    convention `sample_superquadric_surface` and the solver use throughout
    this codebase. Returns (Xs, Ys, Zs) suitable for `ax.plot_surface`.
    """
    a1, a2, a3, e1, e2, rx, ry, rz, tx, ty, tz = [float(x) for x in params[:11]]
    eta = np.linspace(-np.pi / 2 + 1e-4, np.pi / 2 - 1e-4, n)
    omega = np.linspace(-np.pi, np.pi, n)
    EE, OO = np.meshgrid(eta, omega, indexing="ij")
    P = _superquadric_surface_xyz_vec(EE, OO, a1, a2, a3, e1, e2)
    R = _Rot.from_rotvec(np.array([rx, ry, rz])).as_matrix()
    Pw = P @ R.T + np.array([tx, ty, tz])
    return Pw[..., 0], Pw[..., 1], Pw[..., 2]


def _gt_params_normalised(json_path, pmin, sc):
    """Read labels JSON, return (list of 11-vectors in unit-bbox frame,
    list of valid instance_ids). Euler XYZ degrees → axis-angle rotvec to
    match the runner's `_gt_to_sq_params` convention."""
    with open(json_path) as f:
        instances = json.load(f)
    out, ids = [], []
    for inst in instances:
        ids.append(int(inst["instance_id"]))
        p, po = inst["parameters"], inst["pose"]
        a = np.array([p["a1"], p["a2"], p["a3"]], dtype=float)
        e = np.array([p["eps1"], p["eps2"]], dtype=float)
        t = np.array(po["translation_xyz"], dtype=float)
        rotvec = _Rot.from_euler(
            "xyz", po["rotation_euler_xyz"], degrees=True,
        ).as_rotvec()
        out.append(np.concatenate([a / sc, e, rotvec, (t - pmin) / sc]))
    return out, ids


_PALETTE_PT = [
    "#1F4E79", "#0F766E", "#C0392B", "#7A4F01",
    "#4B0082", "#8E0152", "#1B5E20", "#0277BD",
]
_PALETTE_SURF = [
    "#82B6D9", "#7FC9C2", "#E58B7F", "#D8B47A",
    "#B388D8", "#D08FB8", "#6FAD78", "#80C1E5",
]


def _draw_panel(ax, pts, masks, params_list, title):
    """Inlier points (one colour per primitive) + translucent SQ surfaces."""
    if masks:
        assigned = np.any(np.stack(masks, axis=0), axis=0)
    else:
        assigned = np.zeros(len(pts), dtype=bool)
    if (~assigned).any():
        ax.scatter(pts[~assigned, 0], pts[~assigned, 1], pts[~assigned, 2],
                   c="#A5A5A5", s=7, alpha=0.45, edgecolors="none",
                   depthshade=False, zorder=2,
                   label=f"unassigned ({int((~assigned).sum())})")
    for i, p in enumerate(params_list):
        if p is None:
            continue
        try:
            Xs, Ys, Zs = _sq_mesh(p, n=40)
            col = _PALETTE_SURF[i % len(_PALETTE_SURF)]
            ax.plot_surface(Xs, Ys, Zs, color=col, alpha=0.45,
                            rstride=2, cstride=2, linewidth=0.1,
                            edgecolor=col, antialiased=True,
                            shade=True, zorder=1)
        except Exception as exc:
            print(f"  mesh render failed for primitive {i}: {exc}")
    for i, m in enumerate(masks):
        if m.any():
            ax.scatter(pts[m, 0], pts[m, 1], pts[m, 2],
                       c=_PALETTE_PT[i % len(_PALETTE_PT)],
                       s=9, alpha=0.55, edgecolors="none",
                       depthshade=False, zorder=3,
                       label=f"prim {i+1} ({int(m.sum())})")
    ax.set_title(title, fontsize=13, color="#1B2A4E", pad=10, weight="bold")
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    ax.legend(loc="upper left", fontsize=8, frameon=False, markerscale=1.2)


# Build GT primitive list + masks (only for instance_ids in the labels JSON)
if LABELS_FILE.exists():
    _gt_list, _gt_ids = _gt_params_normalised(LABELS_FILE, points_origin, scale)
else:
    print(f"  (no labels file at {LABELS_FILE}, GT panel will only show points)")
    _gt_list, _gt_ids = [], []
_gt_masks = [(labels == iid) for iid in _gt_ids]

# Extracted primitive masks (indices already refer to points_norm)
_fit_masks, _fit_params = [], []
for _m in models:
    _idx = np.asarray(_m["inlier_indices"], dtype=int)
    _mk = np.zeros(len(points_norm), dtype=bool)
    _mk[_idx] = True
    _fit_masks.append(_mk)
    _fit_params.append(_m["params"])

_fig_pretty = plt.figure(figsize=(14, 6.2))
_fig_pretty.patch.set_facecolor("white")
_axL = _fig_pretty.add_subplot(121, projection="3d")
_draw_panel(_axL, points_norm, _gt_masks, _gt_list,
            f"Ground truth ({len(_gt_list)} primitives)")
_axR = _fig_pretty.add_subplot(122, projection="3d")
_draw_panel(_axR, points_norm, _fit_masks, _fit_params,
            f"Extracted ({len(models)} primitives)")

# Equal aspect across both panels — keep spheres round
_lo = points_norm.min(axis=0)
_hi = points_norm.max(axis=0)
_centre = 0.5 * (_lo + _hi)
_half = 0.5 * (_hi - _lo).max() * 1.07
_lims = [(_centre[i] - _half, _centre[i] + _half) for i in range(3)]
for _ax in (_axL, _axR):
    _ax.set_box_aspect((1, 1, 1))
    try:
        _ax.view_init(elev=22, azim=40)
    except Exception:
        pass
    _ax.grid(False)
    _ax.set_xlim(_lims[0]); _ax.set_ylim(_lims[1]); _ax.set_zlim(_lims[2])
    for _axis in (_ax.xaxis, _ax.yaxis, _ax.zaxis):
        _axis.pane.set_facecolor((1, 1, 1, 0))
        _axis.pane.set_edgecolor((0.92, 0.92, 0.92, 0.6))
    _ax.tick_params(labelsize=8)

_variant_label = "no noise" if CASE_NOISE == "0" else f"noise {CASE_NOISE}"
_fig_pretty.suptitle(f"{_base}   $\\bullet$   {_variant_label}",
                     fontsize=16, color="#1B2A4E", weight="bold", y=1.00)
plt.tight_layout(pad=0.6, w_pad=1.0)

_out_dir = SRC_DIR / "experiments" / "figure_results" / "pretty"
_out_dir.mkdir(parents=True, exist_ok=True)
_stem = DATASET.replace(".txt", "")
_out_path = _out_dir / f"pretty_multi__{_stem}.png"
_fig_pretty.savefig(_out_path, dpi=160, bbox_inches="tight", facecolor="white")
print(f"\nSaved pretty plot -> {_out_path}")
plt.show()
