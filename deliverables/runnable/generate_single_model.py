import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Make the sq_fitting package importable when running this script directly
# (e.g. `python generate_single_model.py` from the runnable/ folder).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sq_fitting.factories import SuperquadricFactory
from sq_fitting.sampling import apply_random_pose, add_noise_and_outliers
from sq_fitting.io import save_points, save_labels
from sq_fitting.visualization import plot_point_cloud


def main():
    debug = False
    base_seed = 42
    n_runs_per_primitive = 10
    n_points = 500

    # Keep current outlier schedule as-is, but also generate the 0% outlier case.
    outliers_perc = [0.1, 0.2, 0.3, 0.4]
    outliers_perc_with_zero = [0.0] + outliers_perc
    sigma_position = 0.10
    sigma_normal = 0.05

    SRC_DIR = Path(__file__).resolve().parent.parent
    output_dir = SRC_DIR / "data" / "superquadrics"
    output_dir = str(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    # We just ask the factory what shapes it knows about!
    shapes_to_generate = ["Sphere", "Sharp_Cube", "Elongated_Cylinder", "Octahedron", "Smooth_Cushion"]

    # Iterate over each shape
    for shape_idx, shape_name in enumerate(shapes_to_generate):
        print(f"\n--- Generating model: {shape_name} ---")

        for run_idx in range(n_runs_per_primitive):
            # Important: SuperquadricFactory.create_point_cloud() internally uses NumPy's
            # global RNG (np.random.*). We seed it here to make the entire pipeline
            # reproducible, including the surface sampling step.
            seed = int(base_seed + shape_idx * 1000 + run_idx)
            np.random.seed(seed)
            rng = np.random.default_rng(seed)

            run_dir = os.path.join(output_dir, shape_name, f"run_{run_idx:02d}")
            os.makedirs(run_dir, exist_ok=True)

            # Ask the factory for the point cloud
            clean_points, clean_normals, params = SuperquadricFactory.create_point_cloud(
                shape_name, n_points=n_points
            )

            # Apply random pose (deterministic for this run)
            world_clean_points, R, t, euler = apply_random_pose(clean_points, rng=rng)
            world_clean_normals = clean_normals @ R.T

            if debug:
                plot_point_cloud(world_clean_points, title=f"{shape_name} run {run_idx:02d} (Clean)")

            # Save the clean (no noise, no outliers) file + labels
            clean_filename = os.path.join(run_dir, f"{shape_name}_clean.txt")
            save_points(
                clean_filename,
                world_clean_points,
                params["a1"], params["a2"], params["a3"], params["eps1"], params["eps2"],
                t, euler,
                outlier_perc=0.0,
                normals=world_clean_normals,
            )
            save_labels(
                os.path.join(run_dir, f"{shape_name}_clean_labels.txt"),
                np.zeros((world_clean_points.shape[0],), dtype=int),
            )

            # Generate noisy versions (including 0% outliers = noise-only)
            noisy_versions = add_noise_and_outliers(
                world_clean_points,
                world_clean_normals,
                sigma=sigma_position,
                sigma_normal=sigma_normal,
                outliers_perc=outliers_perc_with_zero,
                rng=rng,
                return_labels=True,
            )

            # Save noisy files + labels
            for p in outliers_perc_with_zero:
                corrupted_points, corrupted_normals, labels = noisy_versions[p]
                noisy_filename = os.path.join(run_dir, f"{shape_name}_withnoise_{p:.2f}.txt")
                save_points(
                    noisy_filename,
                    corrupted_points,
                    params["a1"], params["a2"], params["a3"], params["eps1"], params["eps2"],
                    t, euler,
                    outlier_perc=p,
                    normals=corrupted_normals,
                )
                save_labels(
                    os.path.join(run_dir, f"{shape_name}_withnoise_{p:.2f}_labels.txt"),
                    labels,
                )

    if debug:
        plt.show()

if __name__ == "__main__":
    main()
