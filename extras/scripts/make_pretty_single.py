"""Pretty single-model fit (GT vs Extracted) with a SOLID 3D SQ surface."""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource

PROJECT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT / "src"
sys.path.insert(0, str(SRC_DIR))

from sq_fitting.io import load_points_and_normals
from sq_fitting.sampling import _superquadric_surface_xyz_vec
from sq_fitting.solvers import singlemodel_RANSAC


# Multi-model staged-search best (report Table 5).
CFG = dict(
    m=120, residual_type="radial",
    lambda_weight=0.30, loss="soft_l1", f_scale=0.50,
    max_aspect_ratio=12.0,
    normal_angle_thresh=75.0,    # nat
    f1_tau=0.40,                 # F1_Tau
    n_surface_samples=100, lambda_size=0.05,
    verbose=False, improvement_plot=False,
)


def _rotmat(rx, ry, rz):
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def sq_mesh(params, n=60):
    a1, a2, a3, e1, e2, rx, ry, rz, tx, ty, tz = [float(x) for x in params[:11]]
    eta = np.linspace(-np.pi / 2 + 1e-4, np.pi / 2 - 1e-4, n)
    omega = np.linspace(-np.pi, np.pi, n)
    EE, OO = np.meshgrid(eta, omega, indexing="ij")
    P = _superquadric_surface_xyz_vec(EE, OO, a1, a2, a3, e1, e2)
    R = _rotmat(rx, ry, rz)
    Pw = P @ R.T + np.array([tx, ty, tz])
    return Pw[..., 0], Pw[..., 1], Pw[..., 2]


def parse_gt_params(pts_path):
    """Parse a1,a2,a3,eps1,eps2,t_xyz,euler(deg) from the synthetic data file header."""
    a = e = t = euler = None
    with open(pts_path) as f:
        for line in f:
            if not line.startswith("#"):
                break
            if "a1 a2 a3" in line:
                a = [float(x) for x in line.split("=", 1)[1].split()]
            elif "eps1 eps2" in line:
                e = [float(x) for x in line.split("=", 1)[1].split()]
            elif "t_x t_y t_z" in line:
                t = [float(x) for x in line.split("=", 1)[1].split()]
            elif "rot_euler_xyz" in line:
                euler = [float(x) for x in line.split("=", 1)[1].split()]
    if a is None or e is None or t is None or euler is None:
        return None
    # convert deg -> rad and assemble 11-vector (a1,a2,a3,e1,e2,rx,ry,rz,tx,ty,tz)
    return np.array(a + e + [np.deg2rad(d) for d in euler] + t, dtype=float)


def _normalise(pts):
    pmin = pts.min(axis=0)
    scale = float((pts.max(axis=0) - pmin).max())
    return (pts - pmin) / scale


def draw_panel(ax, pts, mask_in, params, title, point_color, surf_color):
    ax.set_proj_type("ortho")
    try:
        ax.computed_zorder = False
    except Exception:
        pass

    # 1) surface FIRST so points overlay on top
    if params is not None:
        try:
            Xs, Ys, Zs = sq_mesh(params, n=60)
            ax.plot_surface(Xs, Ys, Zs,
                            color=surf_color, alpha=0.45,
                            rstride=2, cstride=2,
                            linewidth=0.10, edgecolor="#A8C8E0",
                            antialiased=True, shade=True, zorder=1)
            ax.plot([], [], [], color=surf_color, lw=10, alpha=0.9,
                    label="fitted SQ surface")
        except Exception as exc:
            print(f"  mesh render failed: {exc}")

    # 2) outliers (grey, faint)
    if (~mask_in).any():
        ax.scatter(pts[~mask_in, 0], pts[~mask_in, 1], pts[~mask_in, 2],
                   c="#A5A5A5", s=8, alpha=0.55, edgecolors="none",
                   depthshade=False, zorder=2,
                   label=f"outliers ({int((~mask_in).sum())})")

    # 3) inliers semi-transparent so the 3D surface is visible through them
    if mask_in.any():
        ax.scatter(pts[mask_in, 0], pts[mask_in, 1], pts[mask_in, 2],
                   c=point_color, s=9, alpha=0.55, edgecolors="none",
                   depthshade=False, zorder=3,
                   label=f"inliers ({int(mask_in.sum())})")

    ax.set_title(title, fontsize=13, color="#1B2A4E", pad=10, weight="bold")
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    ax.legend(loc="upper left", fontsize=9, frameon=False, markerscale=1.4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", required=True,
                    choices=["Sphere", "Sharp_Cube", "Octahedron",
                             "Smooth_Cushion", "Elongated_Cylinder"])
    ap.add_argument("--noise", default="clean")
    ap.add_argument("--run", default="run_00")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    base = SRC_DIR / "data" / "superquadrics" / args.shape / args.run
    stem = f"{args.shape}_clean" if args.noise == "clean" else \
           f"{args.shape}_withnoise_{args.noise}"
    pts_path = base / f"{stem}.txt"
    lbl_path = base / f"{stem}_labels.txt"

    pts_raw, nrm = load_points_and_normals(str(pts_path))
    pts = _normalise(np.asarray(pts_raw, dtype=float))

    gt_labels = (np.loadtxt(str(lbl_path), dtype=int)
                 if lbl_path.exists() else np.zeros(len(pts), dtype=int))
    gt_in = (gt_labels == 0)

    eps_val = 0.08 if args.noise == "clean" else max(0.08, float(args.noise) + 0.02)

    # Real GT parameters from the data file header, transformed into
    # the normalised unit-bbox frame used everywhere downstream.
    gt_raw = parse_gt_params(pts_path)
    if gt_raw is not None:
        a = gt_raw[0:3].copy()
        e = gt_raw[3:5].copy()
        rxyz = gt_raw[5:8].copy()
        t = gt_raw[8:11].copy()
        # cloud was normalised by pts_norm = (pts_raw - pmin)/scale, so
        # the primitive's centre and scales scale by the same factor.
        pmin = pts_raw.min(axis=0)
        scale = float((pts_raw.max(axis=0) - pmin).max())
        a_n = a / scale
        t_n = (t - pmin) / scale
        gt_params = np.concatenate([a_n, e, rxyz, t_n])
    else:
        gt_params = None

    print(f"Fitting full cloud with eps={eps_val:.3f}...")
    out = singlemodel_RANSAC(pts, nrm, eps=eps_val, **CFG)
    pred_mask = np.zeros(len(pts), dtype=bool)
    fit_params = None
    if out is not None and len(out) == 2:
        fit_params, inlier_idx = out
        pred_mask[np.asarray(inlier_idx, dtype=int)] = True
    print(f"  inliers: {int(pred_mask.sum())}/{len(pts)}   "
          f"GT inliers: {int(gt_in.sum())}")

    BLUE_DARK  = "#0D3D6B"
    BLUE_LIGHT = "#82B6D9"
    fig = plt.figure(figsize=(13, 5.6))
    fig.patch.set_facecolor("white")

    ax1 = fig.add_subplot(121, projection="3d")
    title_gt = "Ground truth"
    draw_panel(ax1, pts, gt_in, gt_params, title_gt, BLUE_DARK, BLUE_LIGHT)
    if gt_params is not None:
        a1, a2, a3, e1, e2 = gt_params[:5]
        ax1.text2D(0.5, -0.02,
                   f"scales=({a1:.2f},{a2:.2f},{a3:.2f})    $\\varepsilon$=({e1:.2f},{e2:.2f})",
                   transform=ax1.transAxes, ha="center", va="top",
                   fontsize=10, color="#1B2A4E")

    ax2 = fig.add_subplot(122, projection="3d")
    title_fit = "Extracted" if fit_params is not None else "Extracted (no valid fit)"
    draw_panel(ax2, pts, pred_mask, fit_params, title_fit, BLUE_DARK, BLUE_LIGHT)
    if fit_params is not None:
        a1, a2, a3, e1, e2 = fit_params[:5]
        ax2.text2D(0.5, -0.02,
                   f"scales=({a1:.2f},{a2:.2f},{a3:.2f})    $\\varepsilon$=({e1:.2f},{e2:.2f})",
                   transform=ax2.transAxes, ha="center", va="top",
                   fontsize=10, color="#1B2A4E")

    # Tight bounds derived from the cloud + a small margin.
    # Use the SAME span in x/y/z so the box aspect (1,1,1) reflects
    # true 3D geometry (spheres look round).
    p_lo = pts.min(axis=0); p_hi = pts.max(axis=0)
    centre = 0.5 * (p_lo + p_hi)
    half = 0.5 * (p_hi - p_lo).max() * 1.07
    lims = [(centre[i] - half, centre[i] + half) for i in range(3)]
    for ax in (ax1, ax2):
        ax.set_box_aspect((1, 1, 1))
        try: ax.view_init(elev=22, azim=40)
        except Exception: pass
        ax.grid(False)
        ax.set_xlim(lims[0]); ax.set_ylim(lims[1]); ax.set_zlim(lims[2])
        # subtle pane fill, no axis-line clutter
        for axis_obj in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis_obj.pane.set_facecolor((1, 1, 1, 0))
            axis_obj.pane.set_edgecolor((0.92, 0.92, 0.92, 0.6))
        ax.tick_params(labelsize=8)

        noise_label = "no noise" if args.noise == "clean" else f"$\\sigma={args.noise}$ noise"
    fig.suptitle(f"{args.shape.replace('_',' ')}   $\\bullet$   {noise_label}",
                 fontsize=16, color="#1B2A4E", weight="bold", y=1.00)
    plt.tight_layout(pad=0.6, w_pad=1.0)

    out_dir = Path(args.out) if args.out else (PROJECT / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"pretty_{args.shape}_{args.noise}.png"
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
