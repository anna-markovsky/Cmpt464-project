import numpy as np
from pathlib import Path

from sq_fitting.solvers import singlemodel_RANSAC
# from sq_fitting.graph import initializeGraph
# from sq_fitting.graph import estimateMSS, define_patches, initializeGraph
from sq_fitting.visualization import plot_superquadric_fit
from sq_fitting.io import load_points_and_normals

# Load file:
# - comments='#' ignores all lines starting with #
# - skiprows=1 skips the "x y z" header

def main():
    # import superquadric
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    SHAPE = "Elongated_Cylinder"
    NOISE = "0.20"
    RUN   = "run_00"
    path = PROJECT_ROOT / "data" / "superquadrics" / SHAPE / RUN / f"{SHAPE}_withnoise_{NOISE}.txt"
    path = str(path)

    # RANSAC configuration (tuned for PR #31 pipeline)
    RANSAC_M = 100
    PATIENCE = 40

    LAMBDA_WEIGHT = 0.2
    LOSS = "soft_l1"
    F_SCALE = 1.0
    EPS = 0.3               # inlier threshold (paper: eps = 3*sigma)

    # Load points (and optionally normals) from file
    points, normals = load_points_and_normals(path)
    print(f"Loaded {points.shape[0]} points from {SHAPE} ({NOISE} noise, {RUN})")

    # Fit model with RANSAC
    # NOTE: residual_type="radial" is required for shapes with eps < 0.3
    # (e.g. Elongated_Cylinder has eps1=0.1, Sharp_Cube has eps1=eps2=0.1)
    params, inliers = singlemodel_RANSAC(
        points,
        normals,
        eps=EPS,
        m=RANSAC_M,
        seed=0,
        no_improve_patience=PATIENCE,
        improvement_plot=False,
        lambda_weight=LAMBDA_WEIGHT,
        loss=LOSS,
        f_scale=F_SCALE,
        residual_type="radial",
    )

    if params is None:
        print("RANSAC failed to find a valid model.")
        return

    print("best params:", params)
    print(f"inliers: {len(inliers)} / {len(points)}")
    plot_superquadric_fit(
        data=points,
        params=params,
        inliers=inliers,
        title="Data (gray/red) + fitted superquadric (blue)"
    )

if __name__ == "__main__":
    main()
