import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as _Rot

# ---------------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------------
SRC_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC_DIR))

from sq_fitting.solvers import sequential_RANSAC
from sq_fitting.sampling import _superquadric_surface_xyz_vec
from sq_fitting.evaluate import evaluate_union


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
STL_FILE = SRC_DIR / "data" / "ply_files" / "surface_points.ply"

# Must match the parameter representation returned by sequential_RANSAC:
# "sphere" -> [cx, cy, cz, radius]
# "superquadric" -> [a1, a2, a3, e1, e2, rx, ry, rz, tx, ty, tz]
PRIMITIVE_TYPE = "superquadric"

MAX_MODELS = 15
MIN_INLIERS = 15
RANSAC_M = 200
LAMBDA_WEIGHT = 0.3
LOSS = "soft_l1"
F_SCALE = 0.5
PATIENCE = 40
MAX_ASPECT_RATIO = 12.0
NORMAL_ANGLE_THRESH = 75.0
CHAMFER_MAX = 0.15
RESIDUAL_TYPE = "radial"
GRAPH_NORMAL_COHERENCY = 0.5
GRAPH_COHERENCY_CONSISTENCY = 0.1
MSS_SIZE = 40
LOCAL_K_PATCHES = 12
LAMBDA_SIZE = 0.05
LAMBDA_SURFACE = 0.0
N_SURFACE_SAMPLES = 200
MIN_CC_SIZE = 20
MIN_PATCH_SIZE = 20
CC_MERGE_DIST = None

_PALETTE_PT = [
    "#1F4E79", "#0F766E", "#C0392B", "#7A4F01",
    "#4B0082", "#8E0152", "#1B5E20", "#0277BD",
]
_PALETTE_SURF = [
    "#82B6D9", "#7FC9C2", "#E58B7F", "#D8B47A",
    "#B388D8", "#D08FB8", "#6FAD78", "#80C1E5",
]


# ---------------------------------------------------------------------------
# Primitive surface meshes
# ---------------------------------------------------------------------------
def _sphere_mesh(params, n=40):
    params = np.asarray(params, dtype=float).reshape(-1)
    if params.size != 4:
        raise ValueError(
            f"Sphere requires 4 parameters [cx, cy, cz, radius], got {params.size}"
        )

    cx, cy, cz, radius = params
    if not np.isfinite(params).all() or radius <= 0:
        raise ValueError("Sphere parameters must be finite and radius must be positive")

    u = np.linspace(0.0, 2.0 * np.pi, n)
    v = np.linspace(0.0, np.pi, n)
    U, V = np.meshgrid(u, v)

    X = cx + radius * np.cos(U) * np.sin(V)
    Y = cy + radius * np.sin(U) * np.sin(V)
    Z = cz + radius * np.cos(V)
    return X, Y, Z


def _sq_mesh(params, n=42):
    """Superquadric surface mesh in the runner's coordinate frame."""
    params = np.asarray(params, dtype=float).reshape(-1)
    if params.size != 11:
        raise ValueError(
            f"Superquadric requires 11 parameters, got {params.size}"
        )

    a1, a2, a3, e1, e2, rx, ry, rz, tx, ty, tz = params
    eta = np.linspace(-np.pi / 2 + 1e-4, np.pi / 2 - 1e-4, n)
    omega = np.linspace(-np.pi, np.pi, n)
    EE, OO = np.meshgrid(eta, omega, indexing="ij")

    P = _superquadric_surface_xyz_vec(EE, OO, a1, a2, a3, e1, e2)
    R = _Rot.from_rotvec(np.array([rx, ry, rz], dtype=float)).as_matrix()
    Pw = P @ R.T + np.array([tx, ty, tz])
    return Pw[..., 0], Pw[..., 1], Pw[..., 2]


def _draw_input(ax, pts, title):
    ax.scatter(
        pts[:, 0], pts[:, 1], pts[:, 2],
        c="#3A4A66", s=7, alpha=0.55, edgecolors="none",
        depthshade=False, zorder=2,
    )
    ax.set_title(title, fontsize=13, color="#1B2A4E", pad=10, weight="bold")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")


def _draw_extracted(ax, pts, masks, params_list, title):
    if masks:
        assigned = np.any(np.stack(masks, axis=0), axis=0)
    else:
        assigned = np.zeros(len(pts), dtype=bool)

    if (~assigned).any():
        ax.scatter(
            pts[~assigned, 0], pts[~assigned, 1], pts[~assigned, 2],
            c="#A5A5A5", s=7, alpha=0.45, edgecolors="none",
            depthshade=False, zorder=2,
            label=f"unassigned ({int((~assigned).sum())})",
        )

    for i, params in enumerate(params_list):
        if params is None:
            continue
        try:
            if PRIMITIVE_TYPE == "sphere":
                Xs, Ys, Zs = _sphere_mesh(params)
            elif PRIMITIVE_TYPE == "superquadric":
                Xs, Ys, Zs = _sq_mesh(params, n=40)
            else:
                raise ValueError(f"Unsupported PRIMITIVE_TYPE: {PRIMITIVE_TYPE}")

            col = _PALETTE_SURF[i % len(_PALETTE_SURF)]
            ax.plot_surface(
                Xs, Ys, Zs, color=col, alpha=0.45,
                rstride=2, cstride=2, linewidth=0.1,
                edgecolor=col, antialiased=True, shade=True, zorder=1,
            )
        except Exception as exc:
            print(f"  mesh render failed for primitive {i}: {exc}")

    for i, mask in enumerate(masks):
        if mask.any():
            ax.scatter(
                pts[mask, 0], pts[mask, 1], pts[mask, 2],
                c=_PALETTE_PT[i % len(_PALETTE_PT)],
                s=9, alpha=0.6, edgecolors="none",
                depthshade=False, zorder=3,
                label=f"prim {i + 1} ({int(mask.sum())})",
            )

    ax.set_title(title, fontsize=13, color="#1B2A4E", pad=10, weight="bold")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc="upper left", fontsize=8, frameon=False, markerscale=1.2)


# ---------------------------------------------------------------------------
# Load, normalize, and estimate normals
# ---------------------------------------------------------------------------
if not STL_FILE.exists():
    raise FileNotFoundError(f"Point-cloud file not found: {STL_FILE}")

print(f"Loading {STL_FILE.name} ...")
pcd = o3d.io.read_point_cloud(str(STL_FILE))
points = np.asarray(pcd.points, dtype=float)

if points.ndim != 2 or points.shape[0] < 4 or points.shape[1] != 3:
    raise ValueError(f"Expected a non-empty Nx3 point cloud, got {points.shape}")

print("Number of points:", points.shape[0])
print("Point array shape:", points.shape)

bbox_min = points.min(axis=0)
bbox_max = points.max(axis=0)
bbox_size = bbox_max - bbox_min
scale = float(np.max(bbox_size))
if not np.isfinite(scale) or scale <= 0:
    raise ValueError("Point cloud has a degenerate bounding box")

# Normalize points to a unit maximum bounding-box dimension.
points_norm = (points - bbox_min) / scale

# Estimate normals on the normalized cloud. Do not overwrite these with
# normals from the original, unnormalized point cloud.
pcd_norm = o3d.geometry.PointCloud()
pcd_norm.points = o3d.utility.Vector3dVector(points_norm)

distances, _ = cKDTree(points_norm).query(points_norm, k=2)
spacing = float(np.median(distances[:, 1]))
if not np.isfinite(spacing) or spacing <= 0:
    raise ValueError(f"Could not estimate a valid point spacing: {spacing}")

pcd_norm.estimate_normals(
    search_param=o3d.geometry.KDTreeSearchParamHybrid(
        radius=4.0 * spacing,
        max_nn=30,
    )
)
normals = np.asarray(pcd_norm.normals, dtype=float)

# Use the normals estimated directly on the normalized point cloud.
# (No additional orientation pass is applied, preserving the original workflow.)
EPS = 2.5 * spacing

print("Median normalized spacing:", spacing)
print("Using EPS:", EPS)
print("Bounding box min:", bbox_min)
print("Bounding box max:", bbox_max)
print("Bounding box size:", bbox_size)
print("Normalized bounding-box dimensions:", points_norm.max(axis=0) - points_norm.min(axis=0))


# ---------------------------------------------------------------------------
# Run sequential RANSAC
# ---------------------------------------------------------------------------
models = sequential_RANSAC(
    primitive_type=PRIMITIVE_TYPE,
    data=points_norm,
    normals=normals,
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
for i, model in enumerate(models):
    params = np.asarray(model["params"], dtype=float)
    if PRIMITIVE_TYPE == "sphere":
        if params.size != 4:
            raise ValueError(f"Sphere model {i} has {params.size} parameters, expected 4")
        print(
            f"  Primitive {i + 1}: {model['n_inliers']} inliers | "
            f"center=({params[0]:.3f}, {params[1]:.3f}, {params[2]:.3f}) | "
            f"radius={params[3]:.3f}"
        )
    else:
        if params.size != 11:
            raise ValueError(
                f"Superquadric model {i} has {params.size} parameters, expected 11"
            )
        print(
            f"  Primitive {i + 1}: {model['n_inliers']} inliers | "
            f"scales=({params[0]:.3f}, {params[1]:.3f}, {params[2]:.3f}) | "
            f"shape=({params[3]:.2f}, {params[4]:.2f})"
        )


# ---------------------------------------------------------------------------
# Build visualization masks
# ---------------------------------------------------------------------------
fit_masks = []
fit_params = []

for model in models:
    indices = np.asarray(model["inlier_indices"], dtype=int)
    if np.any(indices < 0) or np.any(indices >= len(points_norm)):
        raise IndexError("A model contains inlier indices outside the point cloud")

    mask = np.zeros(len(points_norm), dtype=bool)
    mask[indices] = True
    fit_masks.append(mask)
    fit_params.append(model["params"])


# ---------------------------------------------------------------------------
# Pretty reconstruction plot
# ---------------------------------------------------------------------------
fig = plt.figure(figsize=(14, 6.2))
fig.patch.set_facecolor("white")

ax_input = fig.add_subplot(121, projection="3d")
_draw_input(ax_input, points_norm, "Input cloud")

ax_fit = fig.add_subplot(122, projection="3d")
_draw_extracted(
    ax_fit,
    points_norm,
    fit_masks,
    fit_params,
    f"Extracted ({len(models)} primitives)",
)

lo = points_norm.min(axis=0)
hi = points_norm.max(axis=0)
centre = 0.5 * (lo + hi)
half = 0.5 * (hi - lo).max() * 1.07
lims = [(centre[i] - half, centre[i] + half) for i in range(3)]

for ax in (ax_input, ax_fit):
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=22, azim=40)
    ax.grid(False)
    ax.set_xlim(lims[0])
    ax.set_ylim(lims[1])
    ax.set_zlim(lims[2])

    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((1, 1, 1, 0))
        axis.pane.set_edgecolor((0.92, 0.92, 0.92, 0.6))
    ax.tick_params(labelsize=8)

title = (
    "PLY Sphere Reconstruction"
    if PRIMITIVE_TYPE == "sphere"
    else "PLY Superquadric Reconstruction"
)
fig.suptitle(title, fontsize=16, color="#1B2A4E", weight="bold", y=1.00)

plt.tight_layout(pad=0.6, w_pad=1.0)
out_dir = SRC_DIR / "experiments" / "figure_results" / "pretty"
out_dir.mkdir(parents=True, exist_ok=True)
out_path = out_dir / "pretty_ply_reconstruction.png"

fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
print(f"\nSaved pretty plot -> {out_path}")


# ---------------------------------------------------------------------------
# Evaluate the fitted primitive union
# ---------------------------------------------------------------------------
accepted_params = [model["params"] for model in models]
evaluation = evaluate_union(
    PRIMITIVE_TYPE,
    original_points=points_norm,
    fitted_params=accepted_params,
    n_samples_per_primitive=2000,
    threshold=0.02,
)
print("\nEvaluation:")
print(evaluation)

plt.show()
