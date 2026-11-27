import numpy as np
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sq_fitting.visualization import plot_superquadric_fit

from sq_fitting.io import load_points_and_normals

from sq_fitting.optimization import (
    E1_total,
    initial_labeling_from_consensus,
    normalized_residual_err,
    unary_costs_E1,
)
from sq_fitting.solvers import (
    geometric_residuals,
    implicit_f_minus_one,
    singlemodel_RANSAC,
)

# ----- Configuration: change the path to try other point clouds -----
# CHOOSE SUPERQUADRIC TO BE FITTED
path = PROJECT_ROOT / "data/superquadrics/Elongated_Cylinder/run_01/Elongated_Cylinder_withnoise_0.30.txt"
# path = PROJECT_ROOT / "data/superquadrics/Sharp_Cube/run_00/Sharp_Cube_withnoise_0.30.txt"
# path = PROJECT_ROOT / "data/superquadrics/Octahedron/run_00/Octahedron_withnoise_0.30.txt"



LOAD_NORMALS = True          # If True, load normals from file; if False, estimate from graph
USE_WEIGHTED_NORMALS = False # If estimating: True = weighted PCA, False = standard PCA
ORIENT_NORMALS = True     # If True, orient normals consistently by propagation along the graph

# RANSAC PARAMETERS
RUN_FIT = True            # If True, run superquadric RANSAC fit (scipy least_squares)
PLOT_FIT = True           # If True, plot data + fitted model (requires RUN_FIT)
DEMO_E1 = False           # If True, print GAIR unary term E1 (Eq. 5) after a fit (needs RUN_FIT)
EPS_RANSAC = 0.15         # RANSAC / consensus threshold on |d_geo| ≈ |F-1|/||∇F||
                          #(see singlemodel_GAIN_RANSAC.computeConsensus)
SIGMA_NOISE = 0.2         # Typical noise std in synthetic datasets (for reference only; not used for EPS_RANSAC)
RANSAC_ITERS = 200        # Outer-loop RANSAC iterations (paper uses 500 / 5000)
PATIENCE = 60             # Loop breaks after a number of non-improving 
MSS_PATCHES = 20          # choose how many patches MSS should sample from (still 2 points from each patch)
# RANSAC Plots
PLOT_GRAPH = True    # Set True to show 3D plot of point cloud + graph edges
PLOT_NORMALS = True  # Set True to show 3D plot of point cloud + normal vectors
PLOT_PATCHES = False  # Set True to show 3D plot of patches on point cloud
IMPROVEMENT_PLOT = True   # If you want to see plot improvements each 20 RANSAC iterations and MSS plots

# Algorithm 1 inner loop without E2: after each new-best hypothesis, GAIR (E1-only = consensus)
# + least-squares refit on inliers (see refine_gair_e1_inner_loop in singlemodel_GAIN_RANSAC).
USE_E1_REFINEMENT = True
REFINEMENT_MAX_ITERS = 15


def main():
    # -------------------------------------------------------------------------
    # STEP 1: Load point cloud
    # -------------------------------------------------------------------------
    print("=" * 60)
    print("STEP 1: Load point cloud")
    print("=" * 60)

    if LOAD_NORMALS:
        points, normals = load_points_and_normals(path)
    else:
        # Load xyz robustly (files may contain multi-line headers).
        points, _maybe_normals = load_points_and_normals(path)
        normals = None

    data = points

    N = data.shape[0]
    print(f"  File: {path}")
    print(f"  Shape: {data.shape} (N={N} points, 3 coordinates)")
    print(f"  X range: [{data[:, 0].min():.3f}, {data[:, 0].max():.3f}]")
    print(f"  Y range: [{data[:, 1].min():.3f}, {data[:, 1].max():.3f}]")
    print(f"  Z range: [{data[:, 2].min():.3f}, {data[:, 2].max():.3f}]")
    print(f"  Normals loaded: {'yes' if normals is not None else 'no'}")
    print()


    if RUN_FIT:
        eps = EPS_RANSAC
        params, inliers = singlemodel_RANSAC(
            data,
            normals,
            eps=eps,
            m=RANSAC_ITERS,
            seed=0,
            use_e1_refinement=USE_E1_REFINEMENT,
            refinement_max_iters=REFINEMENT_MAX_ITERS,
            no_improve_patience = PATIENCE,
            improvement_plot= IMPROVEMENT_PLOT,
            plot_graph = PLOT_GRAPH,
            plot_patches = PLOT_PATCHES
        )
        print(
            f"  inner refinement (Alg.1 w/o E2): "
            f"{'ON' if USE_E1_REFINEMENT else 'OFF'}  "
            f"(max_iters={REFINEMENT_MAX_ITERS})"
        )
        print(f"  eps = {eps:.4f}  (consensus: |d_geo| = |(F-1)/||∇F||| < eps)")
        print(f"  best params (11,) [a1..eps2, rx..rz, tx..tz] = {params}")
        print(f"  #inliers = {len(inliers)} / {data.shape[0]}")
        if params is not None:
            d_geo = geometric_residuals(params, data)
            f1 = implicit_f_minus_one(params, data)
            ad = np.abs(d_geo)
            af = np.abs(f1)
            n_match = int(np.sum(ad < eps))
            print("  --- consensus diagnostics (best model on full cloud) ---")
            print(f"  |d_geo|  min={ad.min():.6f}  max={ad.max():.6f}  mean={ad.mean():.6f}  median={np.median(ad):.6f}")
            print(f"  |F-1|    min={af.min():.6e}  max={af.max():.6e}  mean={af.mean():.6e}")
            print(f"  count |d_geo|<eps: {n_match}  (should match #inliers above)")
            if n_match != len(inliers):
                print("  WARNING: inlier count mismatch — check computeConsensus vs diagnostics.")
        print()

        # ---------------------------------------------------------------------
        # STEP 6 (optional): Unary energy E1 — Eq. (5), data fidelity for graph cut
        # ---------------------------------------------------------------------
        if DEMO_E1 and params is not None:
            print("=" * 60)
            print("STEP 6: GAIR unary term E1 (Eq. 5)")
            print("=" * 60)
            f_consensus = initial_labeling_from_consensus(params, data, eps)
            err = normalized_residual_err(params, data, eps)
            d0, d1 = unary_costs_E1(params, data, eps)
            e1_consensus = E1_total(f_consensus, params, data, eps)
            # All-outliers labeling: every E1 is 1 → sum = N
            e1_all_out = float(data.shape[0])
            # All-inliers: sum of err(p)
            e1_all_in = float(err.sum())
            print("  err(p) = min(|d(p)|/eps, 1) with d = geometric residual (same as RANSAC).")
            print("  Unary graph-cut costs: D(0)=1 (outlier), D(1)=err(p) (inlier).")
            print(f"  E1(f_consensus) = {e1_consensus:.4f}  (threshold labeling, Eq. 2)")
            print(f"  E1(all zeros)   = {e1_all_out:.4f}  (= N if every point labeled outlier)")
            print(f"  E1(all ones)    = {e1_all_in:.4f}  (every point pays err(p))")
            print(f"  err stats: min={err.min():.4f}, max={err.max():.4f}, mean={err.mean():.4f}")
            print(f"  sanity: np.allclose(d0, 1) = {np.allclose(d0, 1.0)}")
            print(f"  sanity: np.allclose(d1, err) = {np.allclose(d1, err)}")
            print()

        if PLOT_FIT and params is not None:
            plot_superquadric_fit(
                data,
                params,
                inliers=inliers,
                title="Data (gray/red) + fitted superquadric (blue)",
                show=True,
            )


if __name__ == "__main__":
    main()
