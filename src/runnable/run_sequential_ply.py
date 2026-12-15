import sys
import numpy as np

import open3d as o3d
import matplotlib.pyplot as plt
from pathlib import Path

# Allow running as `python src/runnable/run_sequential_ply.py`
SRC_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC_DIR))

from sq_fitting.io import load_stl_as_point_cloud
from sq_fitting.solvers import sequential_RANSAC
from sq_fitting.visualization import plot_superquadric_fit
from scipy.spatial import cKDTree


import matplotlib.pyplot as plt
from pathlib import Path
# Add functions to generate pretty graph 
def _sphere_mesh(params, n=40):
    cx, cy, cz, radius = np.asarray(params, dtype=float)

    u = np.linspace(0, 2 * np.pi, n)
    v = np.linspace(0, np.pi, n)

    U, V = np.meshgrid(u, v)

    X = cx + radius * np.cos(U) * np.sin(V)
    Y = cy + radius * np.sin(U) * np.sin(V)
    Z = cz + radius * np.cos(V)

    return X, Y, Z
def _sq_mesh(params, n=42):
    """SQ surface mesh in the runner's frame. params[5:8] is axis-angle rotvec."""
    a1, a2, a3, e1, e2, rx, ry, rz, tx, ty, tz = [float(x) for x in params[:11]]
    eta = np.linspace(-np.pi / 2 + 1e-4, np.pi / 2 - 1e-4, n)
    omega = np.linspace(-np.pi, np.pi, n)
    EE, OO = np.meshgrid(eta, omega, indexing="ij")
    P = _superquadric_surface_xyz_vec(EE, OO, a1, a2, a3, e1, e2)
    R = _Rot.from_rotvec(np.array([rx, ry, rz])).as_matrix()
    Pw = P @ R.T + np.array([tx, ty, tz])
    return Pw[..., 0], Pw[..., 1], Pw[..., 2]


_PALETTE_PT = [
    "#1F4E79", "#0F766E", "#C0392B", "#7A4F01",
    "#4B0082", "#8E0152", "#1B5E20", "#0277BD",
]
_PALETTE_SURF = [
    "#82B6D9", "#7FC9C2", "#E58B7F", "#D8B47A",
    "#B388D8", "#D08FB8", "#6FAD78", "#80C1E5",
]


def _draw_input(ax, pts, title):
    """Left panel: raw point cloud, no labels."""
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2],
               c="#3A4A66", s=7, alpha=0.55, edgecolors="none",
               depthshade=False, zorder=2)
    ax.set_title(title, fontsize=13, color="#1B2A4E", pad=10, weight="bold")
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")


def _draw_extracted(ax, pts, masks, params_list, title):
    """Right panel: inlier points (per primitive) + translucent SQ surfaces."""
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
            if PRIMITIVE_TYPE == "sphere":
                Xs, Ys, Zs = _sphere_mesh(p)
            else:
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
                       s=9, alpha=0.6, edgecolors="none",
                       depthshade=False, zorder=3,
                       label=f"prim {i+1} ({int(m.sum())})")
    ax.set_title(title, fontsize=13, color="#1B2A4E", pad=10, weight="bold")
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    ax.legend(loc="upper left", fontsize=8, frameon=False, markerscale=1.2)

# Allow running as `python src/runnable/run_sequential_ply.py`
SRC_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC_DIR))

from sq_fitting.io import load_stl_as_point_cloud
from sq_fitting.solvers import sequential_RANSAC
from sq_fitting.visualization import plot_superquadric_fit
from sq_fitting.process_ply import process_ply
from sq_fitting.sampling import _superquadric_surface_xyz_vec  # noqa: E402
from scipy.spatial.transform import Rotation as _Rot  # noqa: E402


STL_FILE    = SRC_DIR / "data" / "ply_files" / "surface_points.ply" #This is hardcoded to sofa TODO: make this robust and not hardcoded
PRIMITIVE_TYPE = "superquadric"
N_POINTS    = 2000     # points sampled from the STL surface
MAX_MODELS  = 15       # extra slots absorb chamfer/coverage skip retries
MIN_INLIERS = 15       # stop if best model has fewer inliers
RANSAC_M    = 200      # RANSAC iterations per primitive (run in parallel). Higher than synthetic default — STLs of curved open surfaces (e.g. heart lobes) often need more trials to find an MSS sample that yields a non-degenerate fit.
EPS         = 0.035     # inlier threshold in normalised [0,1] coords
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


# -- Load & sample point cloud from STL --------------------------------------
print(f"Loading {STL_FILE.name} ...")

pcd = o3d.io.read_point_cloud(STL_FILE)
points = np.asarray(pcd.points)
print("Number of points:", points.shape[0])
print("Point array shape:", points.shape)
pcd.estimate_normals(
    search_param=o3d.geometry.KDTreeSearchParamHybrid(
        radius=0.05,
        max_nn=30
    )
)
bbox = points.max(axis=0) - points.min(axis=0)
scale = float(np.max(bbox))
points_norm = (points - points.min(axis=0)) / scale

# measure spacing in normalised units
d, _ = cKDTree(points_norm).query(points_norm, k=2)
spacing = float(np.median(d[:, 1]))
print("median spacing:", spacing)

# normals computed in normalised coordinates
pcd_n = o3d.geometry.PointCloud()
pcd_n.points = o3d.utility.Vector3dVector(points_norm)
pcd_n.estimate_normals(
    search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=4 * spacing, max_nn=30)
)
normals = np.asarray(pcd_n.normals)

EPS = 2.5 * spacing

normals = np.asarray(pcd.normals)
#points, normals = load_stl_as_point_cloud(str(STL_FILE), n_points=N_POINTS, seed=0)

# Normalise to unit bounding-box so EPS is meaningful regardless of STL units
bbox = points.max(axis=0) - points.min(axis=0)
scale = float(np.max(bbox))
points_norm = (points - points.min(axis=0)) / scale
bbox_min = points.min(axis=0)
bbox_max = points.max(axis=0)
bbox_size = bbox_max - bbox_min

print("Bounding box min:", bbox_min)
print("Bounding box max:", bbox_max)
print("Bounding box size:", bbox_size)
print(f"  Sampled {len(points_norm)} points  |  "
      f"bbox after normalisation: {points_norm.max(axis=0) - points_norm.min(axis=0)}")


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
    plot_intermediate=True,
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
print(f"\nExtracted {len(models)} primitives.")
for i, m in enumerate(models):
    p = m["params"]
    print(f"  Primitive {i+1}: {m['n_inliers']} inliers | "
          f"scales=({p[0]:.3f},{p[1]:.3f},{p[2]:.3f}) | ")
        #  f"shape=({p[3]:.2f},{p[4]:.2f})")

_fit_masks = []
_fit_params = []

for model in models:

    idx = np.asarray(model["inlier_indices"], dtype=int)

    mask = np.zeros(len(points_norm), dtype=bool)
    mask[idx] = True

    _fit_masks.append(mask)
    _fit_params.append(model["params"])


# Create side-by-side visualization.
_fig_pretty = plt.figure(figsize=(14, 6.2))
_fig_pretty.patch.set_facecolor("white")

_axL = _fig_pretty.add_subplot(121, projection="3d")
_draw_input(
    _axL,
    points_norm,
    "Input cloud"
)

_axR = _fig_pretty.add_subplot(122, projection="3d")

_draw_extracted(
    _axR,
    points_norm,
    _fit_masks,
    _fit_params,
    f"Extracted ({len(models)} primitives)"
)


# Use the original point cloud to determine consistent axis limits.
_lo = points_norm.min(axis=0)
_hi = points_norm.max(axis=0)

_centre = 0.5 * (_lo + _hi)
_half = 0.5 * (_hi - _lo).max() * 1.07

_lims = [
    (_centre[i] - _half, _centre[i] + _half)
    for i in range(3)
]

for ax in (_axL, _axR):

    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=22, azim=40)
    ax.grid(False)

    ax.set_xlim(_lims[0])
    ax.set_ylim(_lims[1])
    ax.set_zlim(_lims[2])

    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((1, 1, 1, 0))
        axis.pane.set_edgecolor((0.92, 0.92, 0.92, 0.6))

    ax.tick_params(labelsize=8)


# Title
_fig_pretty.suptitle(
    "PLY Superquadric Reconstruction",
    fontsize=16,
    color="#1B2A4E",
    weight="bold",
    y=1.00
)

plt.tight_layout(pad=0.6, w_pad=1.0)
_out_dir = (SRC_DIR /"experiments" /"figure_results" /"pretty")
_out_dir.mkdir(parents=True, exist_ok=True)
_out_path = _out_dir / "pretty_ply_reconstruction.png"

_fig_pretty.savefig(
    _out_path,
    dpi=160,
    bbox_inches="tight",
    facecolor="white"
)

print(f"\nSaved pretty plot -> {_out_path}")

plt.show()
from sq_fitting.evaluate import evaluate_union
accepted_params = [m["params"] for m in models]

evaluation = evaluate_union(
        PRIMITIVE_TYPE,
        original_points=points_norm,
        fitted_params=accepted_params,
        n_samples_per_primitive=2000,
        threshold=0.02,
)