
import sys
import json
import csv
import traceback
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.spatial.transform import Rotation as _Rot


# ============================================================
# PATHS AND IMPORTS
# ============================================================

SRC_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC_DIR))

from sq_fitting.solvers import global_multi_model_RANSAC
from sq_fitting.process_ply import process_ply
from sq_fitting.sampling import _superquadric_surface_xyz_vec
from sq_fitting.evaluate import evaluate_union


PLY_DIR = SRC_DIR / "data" / "ply_files"

OUTPUT_DIR = (
    SRC_DIR /
    "experiments" /
    "figure_results" /
    "all_ply_results"
)

FIGURE_DIR = OUTPUT_DIR / "figures"
METRICS_DIR = OUTPUT_DIR / "metrics"
PARAMS_DIR = OUTPUT_DIR / "parameters"

for directory in [FIGURE_DIR, METRICS_DIR, PARAMS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONFIGURATION
# ============================================================

PRIMITIVE_TYPE = "superquadric"

N_POINTS = 2000
MAX_MODELS = 15
MIN_INLIERS = 15

RANSAC_M = 1000

LAMBDA_WEIGHT = 0.3
LOSS = "soft_l1"
F_SCALE = 0.5
PATIENCE = 40

MAX_ASPECT_RATIO = 12.0
NORMAL_ANGLE_THRESH = 75.0
CHAMFER_MAX = 0.15

RESIDUAL_TYPE = "algebraic"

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

EVALUATION_SAMPLES = 2000
EVALUATION_THRESHOLD = 0.02


# ============================================================
# VISUALIZATION HELPERS
# ============================================================

def _sq_mesh(params, n=42):
    """Generate a superquadric surface mesh."""

    (
        a1, a2, a3,
        e1, e2,
        rx, ry, rz,
        tx, ty, tz
    ) = [float(x) for x in params[:11]]

    eta = np.linspace(
        -np.pi / 2 + 1e-4,
        np.pi / 2 - 1e-4,
        n
    )

    omega = np.linspace(-np.pi, np.pi, n)

    EE, OO = np.meshgrid(eta, omega, indexing="ij")

    P = _superquadric_surface_xyz_vec(
        EE, OO,
        a1, a2, a3,
        e1, e2
    )

    R = _Rot.from_rotvec(
        np.array([rx, ry, rz])
    ).as_matrix()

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
    """Draw the original point cloud."""

    ax.scatter(
        pts[:, 0],
        pts[:, 1],
        pts[:, 2],
        c="#3A4A66",
        s=7,
        alpha=0.55,
        edgecolors="none",
        depthshade=False
    )

    ax.set_title(
        title,
        fontsize=13,
        color="#1B2A4E",
        pad=10,
        weight="bold"
    )

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")


def _draw_extracted(ax, pts, masks, params_list, title):
    """Draw extracted inliers and fitted superquadric surfaces."""

    if masks:
        assigned = np.any(
            np.stack(masks, axis=0),
            axis=0
        )
    else:
        assigned = np.zeros(len(pts), dtype=bool)

    # Draw unassigned points.
    if (~assigned).any():
        ax.scatter(
            pts[~assigned, 0],
            pts[~assigned, 1],
            pts[~assigned, 2],
            c="#A5A5A5",
            s=7,
            alpha=0.45,
            edgecolors="none",
            depthshade=False,
            label=f"unassigned ({int((~assigned).sum())})"
        )

    # Draw fitted superquadric surfaces.
    for i, p in enumerate(params_list):

        if p is None:
            continue

        try:
            Xs, Ys, Zs = _sq_mesh(p, n=40)

            col = _PALETTE_SURF[
                i % len(_PALETTE_SURF)
            ]

            ax.plot_surface(
                Xs,
                Ys,
                Zs,
                color=col,
                alpha=0.45,
                rstride=2,
                cstride=2,
                linewidth=0.1,
                edgecolor=col,
                antialiased=True,
                shade=True
            )

        except Exception as exc:
            print(
                f"  Mesh rendering failed for primitive "
                f"{i + 1}: {exc}"
            )

    # Draw points belonging to each primitive.
    for i, mask in enumerate(masks):

        if mask.any():

            ax.scatter(
                pts[mask, 0],
                pts[mask, 1],
                pts[mask, 2],
                c=_PALETTE_PT[
                    i % len(_PALETTE_PT)
                ],
                s=9,
                alpha=0.6,
                edgecolors="none",
                depthshade=False,
                label=f"prim {i + 1} ({int(mask.sum())})"
            )

    ax.set_title(
        title,
        fontsize=13,
        color="#1B2A4E",
        pad=10,
        weight="bold"
    )

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")

    ax.legend(
        loc="upper left",
        fontsize=8,
        frameon=False,
        markerscale=1.2
    )


def save_reconstruction_plot(points, models, output_path, file_name):
    """Create and save the side-by-side reconstruction plot."""

    fit_masks = []
    fit_params = []

    for model in models:

        idx = np.asarray(
            model["inlier_indices"],
            dtype=int
        )

        mask = np.zeros(len(points), dtype=bool)
        mask[idx] = True

        fit_masks.append(mask)
        fit_params.append(model["params"])

    fig = plt.figure(figsize=(14, 6.2))
    fig.patch.set_facecolor("white")

    ax_left = fig.add_subplot(121, projection="3d")
    ax_right = fig.add_subplot(122, projection="3d")

    _draw_input(
        ax_left,
        points,
        "Input cloud"
    )

    _draw_extracted(
        ax_right,
        points,
        fit_masks,
        fit_params,
        f"Extracted ({len(models)} primitives)"
    )

    # Keep axis limits consistent between panels.
    lo = points.min(axis=0)
    hi = points.max(axis=0)

    centre = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo).max() * 1.07

    limits = [
        (centre[i] - half, centre[i] + half)
        for i in range(3)
    ]

    for ax in (ax_left, ax_right):

        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=22, azim=40)
        ax.grid(False)

        ax.set_xlim(limits[0])
        ax.set_ylim(limits[1])
        ax.set_zlim(limits[2])

        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.set_facecolor((1, 1, 1, 0))
            axis.pane.set_edgecolor(
                (0.92, 0.92, 0.92, 0.6)
            )

        ax.tick_params(labelsize=8)

    fig.suptitle(
        f"PLY Superquadric Reconstruction: {file_name}",
        fontsize=15,
        color="#1B2A4E",
        weight="bold",
        y=1.00
    )

    plt.tight_layout(pad=0.6, w_pad=1.0)

    fig.savefig(
        output_path,
        dpi=160,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)


# ============================================================
# JSON SERIALIZATION HELPER
# ============================================================

def json_default(obj):

    if isinstance(obj, np.ndarray):
        return obj.tolist()

    if isinstance(obj, (np.integer,)):
        return int(obj)

    if isinstance(obj, (np.floating,)):
        return float(obj)

    if isinstance(obj, (np.bool_,)):
        return bool(obj)

    return str(obj)


# ============================================================
# PROCESS ONE PLY FILE
# ============================================================

def process_one_ply(ply_file):

    file_name = ply_file.stem

    print("\n" + "=" * 65)
    print(f"Processing: {ply_file.name}")
    print("=" * 65)

    # --------------------------------------------------------
    # 1. Load and normalize point cloud
    # --------------------------------------------------------

    points_norm, normals, spacing = process_ply(ply_file)

    eps = 2.5 * spacing

    print(f"Points: {len(points_norm)}")
    print(f"Point spacing: {spacing:.6f}")
    print(f"EPS: {eps:.6f}")

    # --------------------------------------------------------
    # 2. Run global multi-model fitting
    # --------------------------------------------------------

    models = global_multi_model_RANSAC(
        primitive_type=PRIMITIVE_TYPE,
        data=points_norm,
        normals=normals,
        eps=eps,
        max_models=MAX_MODELS,
        m=RANSAC_M,
        seed=42,
        min_inliers=MIN_INLIERS,
        verbose=True,
        residual_type=RESIDUAL_TYPE,
    )

    print(f"\nExtracted {len(models)} primitives.")

    for i, model in enumerate(models):

        p = model["params"]

        print(
            f"  Primitive {i + 1}: "
            f"{model['n_inliers']} inliers | "
            f"scales=({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f})"
        )

    # --------------------------------------------------------
    # 3. Save visualization
    # --------------------------------------------------------

    figure_path = FIGURE_DIR / f"{file_name}_reconstruction.png"

    save_reconstruction_plot(
        points_norm,
        models,
        figure_path,
        file_name
    )

    print(f"\nSaved reconstruction -> {figure_path}")

    # --------------------------------------------------------
    # 4. Evaluate reconstruction
    # --------------------------------------------------------

    accepted_params = [
        model["params"]
        for model in models
    ]

    evaluation = evaluate_union(
        PRIMITIVE_TYPE,
        original_points=points_norm,
        fitted_params=accepted_params,
        n_samples_per_primitive=EVALUATION_SAMPLES,
        threshold=EVALUATION_THRESHOLD,
    )

    print("\nEvaluation results:")
    print(evaluation)

    # Save evaluation metrics.
    metrics_path = METRICS_DIR / f"{file_name}_metrics.json"

    with open(metrics_path, "w") as f:
        json.dump(
            evaluation,
            f,
            indent=4,
            default=json_default
        )

    print(f"Saved metrics -> {metrics_path}")

    # --------------------------------------------------------
    # 5. Save primitive parameters
    # --------------------------------------------------------

    primitive_data = []

    for i, model in enumerate(models):

        primitive_data.append({
            "primitive": i + 1,
            "n_inliers": model["n_inliers"],
            "params": np.asarray(
                model["params"]
            ).tolist()
        })

    params_path = PARAMS_DIR / f"{file_name}_parameters.json"

    with open(params_path, "w") as f:
        json.dump(
            primitive_data,
            f,
            indent=4
        )

    print(f"Saved parameters -> {params_path}")

    # --------------------------------------------------------
    # 6. Return summary information
    # --------------------------------------------------------

    summary = {
        "file": ply_file.name,
        "n_points": len(points_norm),
        "spacing": float(spacing),
        "eps": float(eps),
        "n_primitives": len(models),
    }

    if isinstance(evaluation, dict):
        summary.update(evaluation)

    return summary


# ============================================================
# PROCESS ALL PLY FILES
# ============================================================

def main():

    ply_files = sorted(
        PLY_DIR.glob("*.ply")
    )

    if not ply_files:
        print(f"No PLY files found in: {PLY_DIR}")
        return

    print("\nFound PLY files:")

    for ply_file in ply_files:
        print(f"  - {ply_file.name}")

    print(f"\nTotal files: {len(ply_files)}")

    all_results = []

    failed_files = []

    # --------------------------------------------------------
    # Run each PLY independently
    # --------------------------------------------------------

    for ply_file in ply_files:

        try:

            result = process_one_ply(ply_file)

            all_results.append(result)

        except Exception as exc:

            print("\n" + "!" * 65)
            print(f"FAILED: {ply_file.name}")
            print(f"Error: {exc}")
            print("!" * 65)

            traceback.print_exc()

            failed_files.append({
                "file": ply_file.name,
                "error": str(exc)
            })

    # --------------------------------------------------------
    # Save combined CSV summary
    # --------------------------------------------------------

    if all_results:

        csv_path = OUTPUT_DIR / "all_ply_summary.csv"

        # Collect all metric keys, since evaluation dictionaries
        # may contain different fields.
        fieldnames = []

        for result in all_results:
            for key in result:
                if key not in fieldnames:
                    fieldnames.append(key)

        with open(csv_path, "w", newline="") as f:

            writer = csv.DictWriter(
                f,
                fieldnames=fieldnames
            )

            writer.writeheader()
            writer.writerows(all_results)

        print(f"\nSaved combined summary -> {csv_path}")

    # --------------------------------------------------------
    # Save failed-file report
    # --------------------------------------------------------

    if failed_files:

        failed_path = OUTPUT_DIR / "failed_files.json"

        with open(failed_path, "w") as f:
            json.dump(
                failed_files,
                f,
                indent=4
            )

        print(f"\nSome files failed. See: {failed_path}")

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("ALL PLY PROCESSING COMPLETE")
    print("=" * 65)

    print(f"Successfully processed: {len(all_results)}")
    print(f"Failed: {len(failed_files)}")

    print(f"\nOutput directory:\n{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
