"""Pretty multi-model fit (GT vs Extracted) with 3D SQ surfaces.

For multi-primitive synthetic scenes:
  * Left  : ground truth (points coloured by instance_id, each primitive's
            GT SQ surface overlaid as a translucent mesh in matching colour).
  * Right : pipeline output (points coloured by extracted primitive, each
            fitted SQ surface overlaid as a translucent mesh in matching colour).
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT / "src"
sys.path.insert(0, str(SRC_DIR))

from sq_fitting.sampling import _superquadric_surface_xyz_vec
from sq_fitting.solvers import sequential_RANSAC, competitive_reassignment, primitive_fission


# ---- Multi-model sequential pipeline tuning (Table 5 best, scaled) ----
# Hand-tuned config (matches run_sequential_synthetic.py before the
# RANSAC_M / MIN_INLIERS bump that produced 5 primitives on
# random_joint clean).
CFG = dict(
    m=200, seed=0,
    residual_type="radial",
    lambda_weight=0.3, loss="soft_l1", f_scale=0.5,
    max_aspect_ratio=12.0,
    normal_angle_thresh=60.0,
    lambda_size=0.05,
    chamfer_max=0.15,
    graph_normal_coherency_thresh=0.5,
    graph_coherency_consistency_thresh=0.85,
    mss_size=40, local_k_patches=12,
    min_patch_size=20,
    min_cc_size=20,
    no_improve_patience=40,
    refinement_mode="e1_e2",
    n_surface_samples=200,
    lambda_surface=0.0,
    cc_merge_dist=None,
    verbose=False,
    plot_intermediate=False,
    improvement_plot=False,
)


def _rotmat(rx, ry, rz):
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def sq_mesh(params, n=42):
    a1, a2, a3, e1, e2, rx, ry, rz, tx, ty, tz = [float(x) for x in params[:11]]
    eta = np.linspace(-np.pi/2 + 1e-4, np.pi/2 - 1e-4, n)
    omega = np.linspace(-np.pi, np.pi, n)
    EE, OO = np.meshgrid(eta, omega, indexing="ij")
    P = _superquadric_surface_xyz_vec(EE, OO, a1, a2, a3, e1, e2)
    R = _rotmat(rx, ry, rz)
    Pw = P @ R.T + np.array([tx, ty, tz])
    return Pw[..., 0], Pw[..., 1], Pw[..., 2]


def gt_params_normalised(json_path, pmin, scale):
    """Return (list of 11-vectors, list of valid instance_ids) in the
    unit-bbox frame defined by (pmin, scale). Outlier points labelled
    with an instance_id NOT in this list are treated as outliers."""
    with open(json_path) as f:
        instances = json.load(f)
    out = []
    ids = []
    for inst in instances:
        ids.append(int(inst["instance_id"]))
        p = inst["parameters"]
        po = inst["pose"]
        a = np.array([p["a1"], p["a2"], p["a3"]], dtype=float)
        e = np.array([p["eps1"], p["eps2"]], dtype=float)
        t = np.array(po["translation_xyz"], dtype=float)
        rxyz = np.deg2rad(np.array(po["rotation_euler_xyz"], dtype=float))
        # Apply unit-bbox normalisation
        a_n = a / scale
        t_n = (t - pmin) / scale
        out.append(np.concatenate([a_n, e, rxyz, t_n]))
    return out, ids


def load_cloud(path):
    with open(path) as f:
        rows = [ln for ln in f if not ln.startswith("#") and not ln.startswith("x")]
    data = np.loadtxt(rows)
    pts = data[:, 0:3]
    nrm = data[:, 3:6]
    labels = data[:, 6].astype(int) if data.shape[1] >= 7 else np.zeros(len(pts), dtype=int)
    return pts, nrm, labels


def _normalise(pts):
    pmin = pts.min(axis=0)
    scale = float((pts.max(axis=0) - pmin).max())
    return (pts - pmin) / scale, pmin, scale


# Palette for primitives — colour-blind friendly, no garish colours.
PALETTE_PT = [
    "#1F4E79", "#0F766E", "#C0392B", "#7A4F01",
    "#4B0082", "#8E0152", "#1B5E20", "#0277BD",
]
PALETTE_SURF = [
    "#82B6D9", "#7FC9C2", "#E58B7F", "#D8B47A",
    "#B388D8", "#D08FB8", "#6FAD78", "#80C1E5",
]


def draw_panel(ax, pts, masks, params_list, title):
    """Each `masks[i]` is a boolean mask of points belonging to primitive i.
    `params_list[i]` is the SQ 11-vector for primitive i, or None to skip
    surface rendering."""
    # 0) unassigned (grey)
    if masks:
        assigned = np.any(np.stack(masks, axis=0), axis=0)
    else:
        assigned = np.zeros(len(pts), dtype=bool)
    if (~assigned).any():
        ax.scatter(pts[~assigned, 0], pts[~assigned, 1], pts[~assigned, 2],
                   c="#A5A5A5", s=7, alpha=0.45, edgecolors="none",
                   depthshade=False, zorder=2,
                   label=f"unassigned ({int((~assigned).sum())})")
    # 1) surfaces first
    for i, p in enumerate(params_list):
        if p is None:
            continue
        try:
            Xs, Ys, Zs = sq_mesh(p, n=40)
            ax.plot_surface(Xs, Ys, Zs,
                            color=PALETTE_SURF[i % len(PALETTE_SURF)],
                            alpha=0.45,
                            rstride=2, cstride=2,
                            linewidth=0.1,
                            edgecolor=PALETTE_SURF[i % len(PALETTE_SURF)],
                            antialiased=True, shade=True, zorder=1)
        except Exception as exc:
            print(f"  mesh render failed for primitive {i}: {exc}")
    # 2) inlier points on top
    for i, m in enumerate(masks):
        if m.any():
            ax.scatter(pts[m, 0], pts[m, 1], pts[m, 2],
                       c=PALETTE_PT[i % len(PALETTE_PT)],
                       s=9, alpha=0.55, edgecolors="none",
                       depthshade=False, zorder=3,
                       label=f"prim {i+1} ({int(m.sum())})")
    ax.set_title(title, fontsize=13, color="#1B2A4E", pad=10, weight="bold")
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    ax.legend(loc="upper left", fontsize=8, frameon=False, markerscale=1.2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True,
                    choices=["spheres", "random_disjoint", "random_joint",
                             "bird", "cat"])
    ap.add_argument("--variant", default="clean",
                    choices=["clean", "no_outliers", "with_outliers"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    base = SRC_DIR / "data" / "superquadrics_multi" / args.scene
    pts_path = base / f"{args.scene}_{args.variant}.txt"
    json_path = base / f"{args.scene}_labels.json"

    print(f"Loading {pts_path}")
    pts_raw, nrm, gt_labels = load_cloud(str(pts_path))
    pts_raw = np.asarray(pts_raw, dtype=float)
    # Subsample to ~2000 pts for tractable runtime (matches the report's
    # multi-model evaluation budget).
    N_TARGET = 2000
    if len(pts_raw) > N_TARGET:
        rng = np.random.default_rng(0)
        sel = rng.choice(len(pts_raw), N_TARGET, replace=False)
        pts_raw = pts_raw[sel]
        nrm = nrm[sel]
        gt_labels = gt_labels[sel]
    pts, pmin, scale = _normalise(pts_raw)

    # ---- Ground truth primitives (from JSON header) ----
    gt_list, gt_ids = gt_params_normalised(json_path, pmin, scale)
    print(f"  GT primitives: {len(gt_list)} (valid ids: {gt_ids})")

    # ---- Ground truth masks: ONLY the labelled-primitive ids. Anything
    # else (e.g. -1 = outlier) is rendered as grey unassigned. ----
    gt_masks = [(gt_labels == iid) for iid in gt_ids]

    # ---- Pipeline: density pre-filter when noisy, then sequential extraction ----
    # Match the pasted config: density filter only fires when real
    # outliers are present (i.e. the "with_outliers" variant). The
    # "no_outliers" variant has surface noise but no random outliers,
    # so filtering would just trim legitimate boundary points.
    eps_val = 0.05 if args.variant in ("clean", "no_outliers") else 0.12
    pts_fit, nrm_fit, keep_mask = pts, nrm, np.ones(len(pts), dtype=bool)
    if args.variant == "with_outliers":
        # Density filter (cf. I-6): drop points with too few neighbours.
        from scipy.spatial import cKDTree
        r_rho, k_min = 0.2, 5
        tree = cKDTree(pts)
        neigh = tree.query_ball_point(pts, r=r_rho)
        keep_mask = np.array([len(n) >= k_min for n in neigh], dtype=bool)
        pts_fit = pts[keep_mask]
        nrm_fit = nrm[keep_mask] if nrm is not None else None
        print(f"  density filter kept {keep_mask.sum()}/{len(pts)} points")
    print(f"Running sequential extraction (eps={eps_val})...")
    extracted = sequential_RANSAC(
        pts_fit, nrm_fit, eps=eps_val, max_models=10, min_inliers=20, **CFG,
    ) or []
    print(f"  raw extracted: {len(extracted)}")

    # --- Post-extraction refinement (matches run_sequential_synthetic.py) ---
    if extracted:
        common = dict(
            eps=eps_val,
            min_inliers=20,
            lambda_weight=0.3, loss="soft_l1", f_scale=0.5,
            residual_type="radial",
            lambda_size=0.05,
            max_aspect_ratio=12.0,
            verbose=False,
        )
        # I-5: competitive Chamfer reassignment (3 iters)
        extracted = competitive_reassignment(
            extracted, pts_fit, normals=nrm_fit,
            n_iters=3, n_surface_samples=500, **common,
        )
        print(f"  after competitive reassignment: {len(extracted)}")
        # I-5: primitive fission (split mixture-fits)
        extracted = primitive_fission(
            extracted, pts_fit, normals=nrm_fit,
            bimodality_factor=2.5, gap_factor=3.0, **common,
        )
        print(f"  after primitive fission: {len(extracted)}")
        # Second competitive pass after fission
        extracted = competitive_reassignment(
            extracted, pts_fit, normals=nrm_fit,
            n_iters=3, n_surface_samples=500, **common,
        )
        print(f"  final primitives: {len(extracted)}")

    fit_params_list = []
    fit_masks = []
    fit_idx_map = np.where(keep_mask)[0]
    for m in extracted:
        params = m["params"] if "params" in m else m[0]
        idx = m["inlier_indices"] if "inlier_indices" in m else m[1]
        idx = np.asarray(idx, dtype=int)
        # Map indices from the filtered cloud back to the full cloud.
        full_idx = fit_idx_map[idx] if keep_mask is not None else idx
        mask = np.zeros(len(pts), dtype=bool)
        mask[full_idx] = True
        fit_params_list.append(params)
        fit_masks.append(mask)

    # ---- Plot ---------------------------------------------------------
    fig = plt.figure(figsize=(14, 6.2))
    fig.patch.set_facecolor("white")

    ax1 = fig.add_subplot(121, projection="3d")
    draw_panel(ax1, pts, gt_masks, gt_list,
               f"Ground truth ({len(gt_list)} primitives)")

    ax2 = fig.add_subplot(122, projection="3d")
    draw_panel(ax2, pts, fit_masks, fit_params_list,
               f"Extracted ({len(extracted)} primitives)")

    # Tight identical bounds across both panels — use the SAME span in
    # x/y/z so the box aspect (1,1,1) reflects true 3D geometry and
    # spheres look round.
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
        for axis_obj in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis_obj.pane.set_facecolor((1, 1, 1, 0))
            axis_obj.pane.set_edgecolor((0.92, 0.92, 0.92, 0.6))
        ax.tick_params(labelsize=8)

    variant_label = {"clean": "no noise",
                     "no_outliers": "noisy, no outliers",
                     "with_outliers": "noisy + 10% outliers"}[args.variant]
    fig.suptitle(f"{args.scene}   $\\bullet$   {variant_label}",
                 fontsize=16, color="#1B2A4E", weight="bold", y=1.00)
    plt.tight_layout(pad=0.6, w_pad=1.0)

    out_dir = Path(args.out) if args.out else (PROJECT / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"pretty_multi_{args.scene}_{args.variant}.png"
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
