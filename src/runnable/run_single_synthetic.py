"""Fit a single superquadric to a synthetic single-shape point cloud.

Mirrors run_sequential_synthetic.py / run_sequential_stl.py but runs
``singlemodel_RANSAC`` on one shape file at a time. For every selected
``(shape, run, noise)`` triple it produces three figures in
``figures/``:

* ``<stem>__comparison.png``    --- ground-truth labels vs. inlier mask
* ``<stem>__surfaces.png``      --- ground-truth SQ vs. fitted SQ
* ``<stem>__per_primitive.png`` --- per-primitive isolation (one panel
                                    per fit; here always one panel)

CLI usage examples (from the project root, with the package installed
via ``pip install -e .``)::

    python -m runnable.run_single_synthetic                       # default Sphere clean
    python -m runnable.run_single_synthetic --shape Sharp_Cube
    python -m runnable.run_single_synthetic --shape Sphere --noise 0.10
    python -m runnable.run_single_synthetic --shape Sphere --noise-sweep
    python -m runnable.run_single_synthetic --all                 # every shape × every noise

The tunables at the top of the file follow the same conventions as the
sequential runners. They are deliberately exposed as module-level
constants so this script can be edited (rather than reading from CLI)
when it makes a difference.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# Make ``sq_fitting`` importable when running as ``python src/runnable/...``
SRC_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC_DIR))

from sq_fitting.io import load_points_and_normals
from sq_fitting.sampling import sample_superquadric_surface
from sq_fitting.solvers import singlemodel_RANSAC
from sq_fitting.visualization import plot_superquadric_fit


# -- Configuration -----------------------------------------------------------
# Mirrors run_sequential_*.py: same pipeline tuning applies.
N_POINTS              = 800        # sub-sample target (None to keep all)
RANSAC_M              = 80         # RANSAC iterations
PATIENCE              = 30         # early-stop after this many no-improvement iterations
LAMBDA_WEIGHT         = 0.3        # normal-consistency penalty in fitGeometricModel
LOSS                  = "soft_l1"
F_SCALE               = 0.5
F1_TAU                = 0.15       # raw |F-1| inlier gate (Improvement 4)
MAX_ASPECT_RATIO      = 12.0
NORMAL_ANGLE_THRESH   = 60.0
RESIDUAL_TYPE         = "radial"   # "algebraic" or "radial" (Improvement 1)
GRAPH_NORMAL_COHERENCY      = 0.5  # |n_i·n_j| < this is a candidate edge to drop
GRAPH_COHERENCY_CONSISTENCY = 0.85 # adaptive coherency cut threshold (Improvement 2)
MSS_SIZE              = 40         # local-K MSS sampling (Improvement 3)
LOCAL_K_PATCHES       = 10
LAMBDA_SIZE           = 0.05       # Solina volume penalty (Improvement 1)
LAMBDA_SURFACE        = 0.0        # surface→data half of Chamfer in LSQ
N_SURFACE_SAMPLES     = 200

DEFAULT_SHAPES = ["Sphere", "Sharp_Cube", "Octahedron",
                  "Smooth_Cushion", "Elongated_Cylinder"]
DEFAULT_NOISE_LEVELS = ["clean", "0.10", "0.20", "0.30", "0.40"]


# -- Helpers -----------------------------------------------------------------

def _load_synthetic_file(path: Path):
    """Read x/y/z(/nx/ny/nz) from a single-shape txt and return (pts, nrm).

    The synthetic loader handles the project's header lines (``# ...``
    metadata + the literal ``x y z nx ny nz`` column row).
    """
    if not path.exists():
        raise FileNotFoundError(path)
    points, normals = load_points_and_normals(str(path))
    return np.asarray(points, dtype=float), (
        np.asarray(normals, dtype=float) if normals is not None else None
    )


def _normalise_to_unit_bbox(points: np.ndarray):
    """Translate + scale so the cloud's bounding-box diagonal becomes 1.

    Identical to what the sequential runners do: keeps EPS meaningful
    independently of the absolute coordinate range.

    Returns ``(points_norm, pmin, scale)`` so callers can reuse the same
    affine on the ground-truth superquadric surface samples.
    """
    pmin = points.min(axis=0)
    scale = float((points.max(axis=0) - pmin).max())
    return (points - pmin) / scale, pmin, scale


def _subsample(points: np.ndarray, normals, n_target: int, seed: int = 0):
    if n_target is None or len(points) <= n_target:
        return points, normals
    sel = np.random.default_rng(seed).choice(len(points), n_target, replace=False)
    if normals is None:
        return points[sel], None
    return points[sel], normals[sel]


def _ground_truth_params_from_header(path: Path):
    """Pull (a1,a2,a3,e1,e2,t,euler) ground-truth params from the file
    header written by ``generate_single_model.py`` (best-effort).

    Returns ``None`` if the header is not present.
    """
    a = e = None
    t = euler = None
    for raw in path.open():
        if not raw.startswith("#"):
            break
        line = raw.lstrip("# ").strip()
        if line.startswith("a1 a2 a3"):
            _, _, vals = line.partition("=")
            a = np.array([float(v) for v in vals.split()])
        elif line.startswith("eps1 eps2"):
            _, _, vals = line.partition("=")
            e = np.array([float(v) for v in vals.split()])
        elif line.startswith("t_x t_y t_z"):
            _, _, vals = line.partition("=")
            t = np.array([float(v) for v in vals.split()])
        elif line.startswith("rot_euler"):
            _, _, vals = line.partition("=")
            euler = np.array([float(v) for v in vals.split()])
    if a is None or e is None or t is None or euler is None:
        return None
    from scipy.spatial.transform import Rotation
    rotvec = Rotation.from_euler("xyz", euler, degrees=True).as_rotvec()
    return np.array(
        [a[0], a[1], a[2], e[0], e[1],
         rotvec[0], rotvec[1], rotvec[2],
         t[0], t[1], t[2]],
        dtype=float,
    )


def _save_stem(shape: str, run: str, noise: str) -> str:
    return f"single_{shape}_{run}_{noise}"


# -- Single-case driver ------------------------------------------------------

def run_single_case(shape: str, run: str, noise: str, out_dir: Path,
                    show: bool = False):
    """Fit one superquadric to ``shape/run/noise`` and write 3 figures."""
    file_dir = SRC_DIR / "data" / "superquadrics" / shape / run
    if noise == "clean":
        path = file_dir / f"{shape}_clean.txt"
    else:
        path = file_dir / f"{shape}_withnoise_{noise}.txt"

    print(f"\n=== {shape} / {run} / {noise} ===")
    print(f"    {path}")

    points, normals = _load_synthetic_file(path)
    points, pmin_orig, scale_orig = _normalise_to_unit_bbox(points)
    points, normals = _subsample(points, normals, N_POINTS, seed=0)

    eps_val = 0.05 if noise == "clean" else max(0.05, float(noise) + 0.02)

    params, inliers = singlemodel_RANSAC(
        points, normals, eps=eps_val,
        m=RANSAC_M, seed=0,
        no_improve_patience=PATIENCE,
        improvement_plot=False,
        plot_graph=False,
        verbose=False,
        lambda_weight=LAMBDA_WEIGHT, loss=LOSS, f_scale=F_SCALE,
        f1_tau=F1_TAU,
        refinement_mode="e1_e2",
        residual_type=RESIDUAL_TYPE,
        max_aspect_ratio=MAX_ASPECT_RATIO,
        normal_angle_thresh=NORMAL_ANGLE_THRESH,
        graph_normal_coherency_thresh=GRAPH_NORMAL_COHERENCY,
        graph_coherency_consistency_thresh=GRAPH_COHERENCY_CONSISTENCY,
        mss_size=MSS_SIZE, local_k_patches=LOCAL_K_PATCHES,
        lambda_size=LAMBDA_SIZE,
        lambda_surface=LAMBDA_SURFACE,
        n_surface_samples=N_SURFACE_SAMPLES,
        n_jobs=1,
    )

    if params is None or inliers is None:
        print("    [fail] no valid candidate; skipping figures")
        return None

    n_in = int(np.size(inliers))
    print(f"    fit OK: {n_in}/{len(points)} inliers, "
          f"scales=({params[0]:.3f},{params[1]:.3f},{params[2]:.3f}), "
          f"e=({params[3]:.2f},{params[4]:.2f})")

    stem = _save_stem(shape, run, noise)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ----- Comparison: GT label (clean=all inlier; noisy: keeps clean
    # points as label 0, outliers as -1) vs. inlier mask. We render both
    # panels with the same camera so they are visually comparable.
    label_path = path.with_name(path.stem + "_labels.txt")
    if label_path.exists():
        gt_labels = np.loadtxt(label_path, dtype=int)
        # apply the same sub-sample pattern: load_points_and_normals
        # does not emit indices, so we re-subsample by the cached seed.
        if len(gt_labels) > N_POINTS:
            sel = np.random.default_rng(0).choice(len(gt_labels), N_POINTS, replace=False)
            gt_labels = gt_labels[sel]
    else:
        gt_labels = np.zeros(len(points), dtype=int)

    fig_cmp = plt.figure(figsize=(13, 5.2))
    cmap = plt.cm.tab10

    ax1 = fig_cmp.add_subplot(1, 2, 1, projection="3d")
    inlier_gt = gt_labels == 0
    ax1.scatter(points[inlier_gt, 0], points[inlier_gt, 1], points[inlier_gt, 2],
                c=[cmap(0)], s=6, alpha=0.85, label="GT inlier")
    if (~inlier_gt).any():
        ax1.scatter(points[~inlier_gt, 0], points[~inlier_gt, 1], points[~inlier_gt, 2],
                    c="lightgrey", s=4, alpha=0.55, label="outlier")
    ax1.set_title(f"Ground truth ({inlier_gt.sum()} inliers)")
    ax1.legend(loc="upper right", fontsize=8, markerscale=2)
    ax1.set_xlabel("x"); ax1.set_ylabel("y"); ax1.set_zlabel("z")

    ax2 = fig_cmp.add_subplot(1, 2, 2, projection="3d")
    is_in = np.zeros(len(points), dtype=bool)
    is_in[np.asarray(inliers, dtype=int)] = True
    ax2.scatter(points[is_in, 0], points[is_in, 1], points[is_in, 2],
                c=[cmap(1)], s=6, alpha=0.9, label="Predicted inlier")
    if (~is_in).any():
        ax2.scatter(points[~is_in, 0], points[~is_in, 1], points[~is_in, 2],
                    c="lightgrey", s=4, alpha=0.55, label="rejected")
    ax2.set_title(f"Extracted ({n_in} inliers)")
    ax2.legend(loc="upper right", fontsize=8, markerscale=2)
    ax2.set_xlabel("x"); ax2.set_ylabel("y"); ax2.set_zlabel("z")

    plt.tight_layout()
    fig_cmp.savefig(out_dir / f"{stem}__comparison.png",
                    dpi=120, bbox_inches="tight")
    if not show:
        plt.close(fig_cmp)

    # ----- Surfaces overlay: GT SQ vs. fitted SQ.
    gt_params = _ground_truth_params_from_header(path)
    fig_surf = plt.figure(figsize=(13, 5.2))

    ax3 = fig_surf.add_subplot(1, 2, 1, projection="3d")
    ax3.scatter(points[:, 0], points[:, 1], points[:, 2],
                c="lightgrey", s=4, alpha=0.4)
    if gt_params is not None:
        try:
            gt_surf = sample_superquadric_surface(gt_params, n_points=600)
            # The GT surface samples live in the *original* world frame
            # (the SQ params come straight from the file header).
            # Re-apply the same translation + scale we used on the points.
            gt_surf_norm = (gt_surf - pmin_orig) / scale_orig
            ax3.scatter(gt_surf_norm[:, 0], gt_surf_norm[:, 1], gt_surf_norm[:, 2],
                        c=[cmap(0)], s=3, alpha=0.55, label="GT SQ surface")
        except Exception as exc:
            print(f"    [warn] could not render GT SQ surface: {exc}")
    ax3.set_title("Ground-truth SQ surface")
    ax3.legend(loc="upper right", fontsize=8, markerscale=2)
    ax3.set_xlabel("x"); ax3.set_ylabel("y"); ax3.set_zlabel("z")

    ax4 = fig_surf.add_subplot(1, 2, 2, projection="3d")
    ax4.scatter(points[:, 0], points[:, 1], points[:, 2],
                c="lightgrey", s=4, alpha=0.4)
    try:
        fit_surf = sample_superquadric_surface(params, n_points=600)
        ax4.scatter(fit_surf[:, 0], fit_surf[:, 1], fit_surf[:, 2],
                    c=[cmap(1)], s=3, alpha=0.6, label="Fitted SQ surface")
    except Exception as exc:
        print(f"    [warn] could not render fitted SQ surface: {exc}")
    ax4.set_title(f"Fitted SQ surface (e=({params[3]:.2f},{params[4]:.2f}))")
    ax4.legend(loc="upper right", fontsize=8, markerscale=2)
    ax4.set_xlabel("x"); ax4.set_ylabel("y"); ax4.set_zlabel("z")

    plt.tight_layout()
    fig_surf.savefig(out_dir / f"{stem}__surfaces.png",
                     dpi=120, bbox_inches="tight")
    if not show:
        plt.close(fig_surf)

    # ----- Per-primitive view (single panel here). Same call as the
    # sequential runners use, kept for naming consistency with figures/.
    fig_pp = plt.figure(figsize=(7, 5.5))
    ax_pp = fig_pp.add_subplot(1, 1, 1, projection="3d")
    plot_superquadric_fit(
        data=points, params=params, inliers=inliers,
        title=f"{shape} / {noise} ({n_in} pts)",
        ax=ax_pp, show=False,
    )
    plt.tight_layout()
    fig_pp.savefig(out_dir / f"{stem}__per_primitive.png",
                   dpi=120, bbox_inches="tight")
    if not show:
        plt.close(fig_pp)
    if show:
        plt.show()

    print(f"    wrote: {stem}__{{comparison,surfaces,per_primitive}}.png")
    return {
        "shape": shape, "run": run, "noise": noise,
        "params": params.tolist(),
        "n_inliers": n_in, "n_points": int(len(points)),
    }


# -- CLI ---------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Single-superquadric fit on the synthetic dataset; "
                    "writes comparison/surfaces/per_primitive PNGs into figures/.")
    p.add_argument("--shape", default="Sphere", choices=DEFAULT_SHAPES,
                   help="Which shape to fit (default: Sphere).")
    p.add_argument("--run", default="run_00",
                   help="Which generator run directory (default: run_00).")
    p.add_argument("--noise", default="clean",
                   help='Noise level: "clean" or one of {0.00,0.10,0.20,0.30,0.40}.')
    p.add_argument("--noise-sweep", action="store_true",
                   help="Run all noise levels for the chosen shape (clean+0.10/0.20/0.30/0.40).")
    p.add_argument("--all", action="store_true",
                   help="Every shape × every noise level. Overrides --shape/--noise.")
    p.add_argument("--out", default=None,
                   help="Output directory (default: <project>/figures).")
    p.add_argument("--show", action="store_true",
                   help="Display windows interactively (default: write only).")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out) if args.out else (SRC_DIR.parent / "figures")
    print(f"[run_single_synthetic] writing into {out_dir}")

    if args.all:
        cases = [(s, args.run, n) for s in DEFAULT_SHAPES for n in DEFAULT_NOISE_LEVELS]
    elif args.noise_sweep:
        cases = [(args.shape, args.run, n) for n in DEFAULT_NOISE_LEVELS]
    else:
        cases = [(args.shape, args.run, args.noise)]

    summary = []
    for shape, run, noise in cases:
        try:
            info = run_single_case(shape, run, noise, out_dir, show=args.show)
            if info is not None:
                summary.append(info)
        except FileNotFoundError as exc:
            print(f"    [skip] missing file: {exc}")

    print(f"\nDone. {len(summary)}/{len(cases)} cases succeeded.")


if __name__ == "__main__":
    main()
