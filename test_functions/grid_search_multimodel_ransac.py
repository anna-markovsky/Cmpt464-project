import os
import csv
import itertools
import sys
import multiprocessing
import warnings
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

# --- Cleaner Path Configuration ---
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")

from sq_fitting.solvers import sequential_RANSAC, competitive_reassignment, primitive_fission
from sq_fitting.optimization import geometric_residuals
from sq_fitting.math import evaluate_fit_chamfer
from scipy.spatial.transform import Rotation
from evaluate_fitting import signed_power

# -- GAIR-RANSAC Configuration --
MAX_MODELS = 10
MIN_INLIERS = 20
MAX_ASPECT_RATIO = 12.0
NORMAL_ANGLE_THRESH = 60.0
CHAMFER_MAX = 0.15
GRAPH_NORMAL_COHERENCY_THRESH = 0.5
GRAPH_COHERENCY_CONSISTENCY_THRESH = 0.85
MSS_SIZE = 40
LOCAL_K_PATCHES = 12
LAMBDA_SIZE = 0.05
LAMBDA_SURFACE = 0.0
N_SURFACE_SAMPLES = 200
MIN_CC_SIZE = 20
NO_IMPROVE_PATIENCE = 40
COMPETITIVE_REASSIGN_ITERS = 3
COMPETITIVE_SURFACE_SAMPLES = 500
FISSION_BIMODALITY_FACTOR = 2.5
FISSION_GAP_FACTOR = 3.0

def process_combination(args):
    # Set matplotlib backend to non-interactive to avoid GUI issues in subprocesses
    matplotlib.use('Agg')

    idx, total_runs, eps, lw, loss, fs, f1_tau, mps, datasets, output_dir, RANSAC_M = args
    config_name = f"eps{eps}_lw{lw}_{loss}_scale{fs}_tau{f1_tau}_mps{mps}"

    log_output = f"\n{'='*70}\n [{idx+1}/{total_runs}] >>>> FINISHED MULTI-RANSAC: {config_name} <<<<\n{'='*70}\n"

    fig = plt.figure(figsize=(18, 10))
    fig.suptitle(f"MULTI-RANSAC | Eps={eps} | Lambda={lw} | Loss={loss} | f_scale={fs} | f1_tau={f1_tau} | mps={mps}", fontsize=16, fontweight='bold')

    total_alg_error = 0.0
    total_inlier_ratio = 0.0
    total_primitives = 0
    shape_alg_errors = []
    shape_inlier_ratios = []
    shape_primitive_counts = []
    shape_chamfer_distances = []

    # Build Text Table
    table_text = f"MULTI-RANSAC Breakdown\n"
    table_text += (f"{'Dataset':<22} | {'Extr':<5} | {'Inl%':<6} | {'AlgErr':<8} | {'Chamfer':<10}\n")
    table_text += "-" * 62 + "\n"

    # We will use this locally to avoid plotting the cloud N times on the same ax
    # as plot_superquadric_on_ax does.
    def plot_multimodel_ax(ax, points, models, title):
        ax.scatter(points[:, 0], points[:, 1], points[:, 2], s=1, c='gray', alpha=0.3, label='Data')
        
        colors = plt.cm.get_cmap('hsv', len(models) + 1)
        for i, model in enumerate(models):
            inls = model["inlier_indices"]
            ax.scatter(points[inls, 0], points[inls, 1], points[inls, 2], s=5, color=colors(i), alpha=0.8)
            
            # Plot canonical surface bounds very thinly to show the shape
            params = model["params"]
            a1, a2, a3, e1, e2, rx, ry, rz, px, py, pz = params
            eta, omega = np.mgrid[-np.pi/2:np.pi/2:30j, -np.pi:np.pi:30j]
            xc = a1 * signed_power(np.cos(eta), e1) * signed_power(np.cos(omega), e2)
            yc = a2 * signed_power(np.cos(eta), e1) * signed_power(np.sin(omega), e2)
            zc = a3 * signed_power(np.sin(eta), e1)
            pts = np.vstack((xc.flatten(), yc.flatten(), zc.flatten()))
            R = Rotation.from_rotvec([rx, ry, rz]).as_matrix()
            w_pts = R @ pts + np.array([[px], [py], [pz]])
            ax.plot_wireframe(w_pts[0].reshape(30,30), w_pts[1].reshape(30,30), w_pts[2].reshape(30,30), 
                              color=colors(i), alpha=0.15)
        
        ax.set_title(title)
        try:
            ax.set_box_aspect((1, 1, 1))
        except AttributeError:
            pass

    for shape_idx, data in enumerate(datasets):
        try:
            models = sequential_RANSAC(
                data["points"],
                data["normals"],
                eps=eps,
                max_models=MAX_MODELS,
                min_inliers=MIN_INLIERS,
                m=RANSAC_M,
                seed=42, # fixed seed for consistency
                verbose=False,
                plot_intermediate=False,
                lambda_weight=lw,
                loss=loss,
                f_scale=fs,
                f1_tau=f1_tau,
                min_patch_size=mps,
                refinement_max_iters=5,
                inner_ransac_iters=5,
                refinement_mode="e1_e2",
                residual_type="radial",
                n_jobs=-1,  # Enables internal RANSAC parallelization!
                # Aligning with run_sequential_synthetic parameters
                max_aspect_ratio=MAX_ASPECT_RATIO,
                normal_angle_thresh=NORMAL_ANGLE_THRESH,
                chamfer_max=CHAMFER_MAX,
                graph_normal_coherency_thresh=GRAPH_NORMAL_COHERENCY_THRESH,
                graph_coherency_consistency_thresh=GRAPH_COHERENCY_CONSISTENCY_THRESH,
                mss_size=MSS_SIZE,
                local_k_patches=LOCAL_K_PATCHES,
                lambda_size=LAMBDA_SIZE,
                lambda_surface=LAMBDA_SURFACE,
                n_surface_samples=N_SURFACE_SAMPLES,
                min_cc_size=MIN_CC_SIZE,
                no_improve_patience=NO_IMPROVE_PATIENCE
            )

            # 1. Competitive Reassignment
            if models:
                models = competitive_reassignment(
                    models, data["points"], normals=data["normals"],
                    n_iters=COMPETITIVE_REASSIGN_ITERS, eps=eps, n_surface_samples=COMPETITIVE_SURFACE_SAMPLES
                )
            
            # 2. Primitive Fission
            if models:
                models = primitive_fission(
                    models, data["points"], normals=data["normals"],
                    eps=eps, bimodality_factor=FISSION_BIMODALITY_FACTOR, gap_factor=FISSION_GAP_FACTOR
                )
                
            # 3. Competitive Reassignment (second pass after fission)
            if models:
                models = competitive_reassignment(
                    models, data["points"], normals=data["normals"],
                    n_iters=COMPETITIVE_REASSIGN_ITERS, eps=eps, n_surface_samples=COMPETITIVE_SURFACE_SAMPLES
                )

        except Exception as e:
            log_output += f"  -> {data['name']} CRASHED with exception: {e}\n"
            models = []

        # Fallback if RANSAC fails completely
        if not models:
            log_output += f"  -> {data['name']} FAILED to find any models.\n"
            shape_alg_errors.append(np.nan)
            shape_primitive_counts.append(0)
            shape_inlier_ratios.append(0.0)
            shape_chamfer_distances.append(np.nan)
            continue

        n_points = len(data["points"])
        all_inliers = set()
        avg_alg = 0.0
        avg_chamfer = 0.0
        
        for model in models:
            inliers = model["inlier_indices"]
            params = model["params"]
            all_inliers.update(inliers.tolist())
            
            # Mean absolute geometric distance on inliers for this primitive
            alg_e = float(np.mean(np.abs(geometric_residuals(params, data["points"][inliers]))))
            avg_alg += alg_e
            
            # Chamfer distance between inliers and fitted surface
            try:
                ch = evaluate_fit_chamfer(params, data["points"][inliers])
                avg_chamfer += ch
            except Exception:
                pass

        n_models = len(models)
        avg_alg /= n_models
        if avg_chamfer > 0:
            avg_chamfer /= n_models
        else:
            avg_chamfer = np.nan
            
        inlier_ratio = len(all_inliers) / n_points

        # Accumulate Metrics
        total_alg_error += avg_alg
        total_inlier_ratio += inlier_ratio
        total_primitives += n_models

        shape_alg_errors.append(avg_alg)
        shape_inlier_ratios.append(inlier_ratio)
        shape_primitive_counts.append(n_models)
        shape_chamfer_distances.append(avg_chamfer)

        chamfer_str = f"{avg_chamfer:.6f}" if not np.isnan(avg_chamfer) else "N/A"
        table_text += (f"{data['name'][:21]:<22} | {n_models:<5} | {inlier_ratio:<6.2f} | {avg_alg:<8.3f} | {chamfer_str:<10}\n")
        
        # Plot
        # Grid layout assumption: max 6 shapes, 2 cols, 3 rows, or whatever fits
        ax_3d = fig.add_subplot(2, 3, shape_idx + 1, projection="3d")
        plot_title = f"{data['name']}\nPrims: {n_models} | InlRat: {inlier_ratio:.2f}"
        plot_multimodel_ax(ax_3d, data["points"], models, plot_title)

    # --- Finalize Metrics and Table ---
    num_shapes = len(datasets)
    avg_alg_all = total_alg_error / num_shapes
    avg_inl_all = total_inlier_ratio / num_shapes
    avg_prim_all = total_primitives / num_shapes
    avg_chamfer_all = np.nanmean(shape_chamfer_distances)

    table_text += "-" * 62 + "\n"
    avg_chamfer_str = f"{avg_chamfer_all:.6f}" if not np.isnan(avg_chamfer_all) else "N/A"
    table_text += (f"{'AVERAGE':<22} | {avg_prim_all:<5.1f} | {avg_inl_all:<6.2f} | {avg_alg_all:<8.3f} | {avg_chamfer_str:<10}\n")

    ax_text = fig.add_subplot(2, 3, 6)
    ax_text.axis('off')
    ax_text.text(0.05, 0.8, table_text, fontfamily='monospace', fontsize=11, 
                 verticalalignment='top', horizontalalignment='left',
                 transform=ax_text.transAxes)

    # Log to CSV
    row_data = [eps, lw, loss, fs, f1_tau, mps, 
                f"{avg_alg_all:.6f}", f"{avg_inl_all:.3f}", f"{avg_prim_all:.1f}", 
                f"{avg_chamfer_all:.6f}" if not np.isnan(avg_chamfer_all) else "FAILED"]
    
    for alg_e, inl_r, n_p, cham in zip(shape_alg_errors, shape_inlier_ratios, shape_primitive_counts, shape_chamfer_distances):
        row_data.extend([
            f"{alg_e:.6f}" if not np.isnan(alg_e) else "N/A", 
            f"{inl_r:.3f}", 
            str(n_p), 
            f"{cham:.6f}" if not np.isnan(cham) else "N/A"
        ])

    save_path = Path(output_dir) / f"{config_name}.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

    return idx, row_data, log_output + table_text, avg_chamfer_all, (eps, lw, loss, fs, f1_tau, mps)

def main():
    # --- 1. Grid Search Configuration ---
    eps_values = [0.05]  # EPS for "no_outliers" is 0.05 in run_sequential_synthetic
    lambda_weights = [0.3]
    losses = ["soft_l1"]
    f_scales = [0.5]
    f1_tau_values = [0.3]
    min_patch_sizes = [20]
    
    RANSAC_M = 200 # Number of iterations per primitive model extraction (aligned with run_sequential)
    OUTLIERS = ["no_outliers"]

    shape_names = [
        "spheres",
        "random_disjoint",
        "random_joint",
        "bird",
        "cat"
    ]

    for OUTLIER in OUTLIERS:
        print(f"\n{'#'*70}")
        print(f"# NOISE LEVEL: {OUTLIER}")
        print(f"{'#'*70}\n")

        output_dir = PROJECT_ROOT / "experiments" / "chamfer_multi" / f"grid_search_multimodel_{OUTLIER}"
        output_dir.mkdir(parents=True, exist_ok=True)

        shape_files = [
            f"data/superquadrics_multi/{name}/{name}_{OUTLIER}.txt"
            for name in shape_names
        ]

        print("Pre-loading noisy multi-model datasets...")
        
        datasets = []
        for rel_path in shape_files:
            full_path = SRC_DIR / rel_path
            shape_name = Path(rel_path).stem
            
            try:
                with open(full_path, "r") as f:
                    rows = [ln for ln in f if not ln.startswith("#") and not ln.startswith("x")]
                data = np.loadtxt(rows)
                if len(data) == 0: 
                    print(f"Warning: Could not load {full_path}. Skipping.")
                    continue
            except Exception as e:
                print(f"Error loading {full_path}: {e}")
                continue

            points  = data[:, 0:3]
            normals = data[:, 3:6]

            # Downsample to 2000 points max, exactly like run_sequential_synthetic!
            N_POINTS = 2000
            if len(points) > N_POINTS:
                rng = np.random.default_rng(0)
                sel = rng.choice(len(points), size=N_POINTS, replace=False)
                points = points[sel]
                normals = normals[sel]

            # Normalized coordinate bounds (same as run_sequential_synthetic.py)
            points_origin = points.min(axis=0)
            bbox = points.max(axis=0) - points_origin
            scale = float(np.max(bbox))
            points_norm = (points - points_origin) / scale

            # Density-based outlier pre-filter (matches run_sequential_synthetic.py)
            DENSITY_FILTER_RADIUS = 0.2 if OUTLIER == "with_outliers" else 0.0
            DENSITY_MIN_NEIGHBORS = 5

            if DENSITY_FILTER_RADIUS > 0:
                from scipy.spatial import cKDTree
                _tree = cKDTree(points_norm)
                _counts = _tree.query_ball_point(points_norm, DENSITY_FILTER_RADIUS, return_length=True)
                _keep = _counts >= DENSITY_MIN_NEIGHBORS
                points_norm = points_norm[_keep]
                normals = normals[_keep]
                print(f"  --> Filtered {(~_keep).sum()} sparse outliers out of {len(_keep)} points.")

            print(f"  --> Processing {shape_name} ({len(points_norm)} pts)...")
            datasets.append({
                "name": shape_name,
                "points": points_norm,
                "normals": normals,
            })
            
        if not datasets:
            print(f"Error: No datasets loaded for noise={OUTLIER}. Skipping.")
            continue

        combinations = list(itertools.product(eps_values, lambda_weights, losses, f_scales, f1_tau_values, min_patch_sizes))
        total_runs = len(combinations)
        
        print(f"Starting Multi-Model RANSAC grid search: {total_runs} configurations to test.\n")

        # --- 2. CSV Setup ---
        csv_file_path = output_dir / "multimodel_grid_metrics.csv"
        file_exists = csv_file_path.exists()
        
        with open(csv_file_path, mode='a', newline='') as csv_file:
            csv_writer = csv.writer(csv_file)
            
            if not file_exists:
                header = ["Eps", "Lambda_Weight", "Loss", "F_Scale", "F1_Tau", "Min_Patch_Size",
                          "Avg_Alg_Error", "Avg_Inlier_Rat", "Avg_Primitives", "Avg_Chamfer"]
                for data in datasets:
                    header.extend([
                        f"AlgErr_{data['name']}", 
                        f"InlRat_{data['name']}", 
                        f"NumPrim_{data['name']}", 
                        f"Chamf_{data['name']}"
                    ])
                csv_writer.writerow(header)

            # --- 3. Parallel Execution Loop ---
            tasks = []
            for idx, (eps, lw, loss, fs, f1_tau, mps) in enumerate(combinations):
                tasks.append((idx, total_runs, eps, lw, loss, fs, f1_tau, mps, datasets, str(output_dir), RANSAC_M))

            max_workers = min(multiprocessing.cpu_count(), len(combinations), 8)
            print(f"Starting parallel execution with {max_workers} processes...\n")
            
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                future_to_idx = {}
                for task in tasks:
                    idx, total_runs, eps, lw, loss, fs, f1_tau, mps, datasets, output_dir, RANSAC_M = task
                    config_name = f"eps{eps}_lw{lw}_{loss}_scale{fs}_tau{f1_tau}_mps{mps}"
                    print(f"[Main] SUBMITTING [{idx+1}/{total_runs}]: {config_name}")
                    future = executor.submit(process_combination, task)
                    future_to_idx[future] = task[0]

                best_chamfer = np.inf
                best_config = None

                for future in as_completed(future_to_idx):
                    idx = future_to_idx[future]
                    try:
                        res_idx, row_data, log_output, avg_chamfer, config = future.result()
                        print(log_output)
                        with open("multimodel_grid_search_log.txt", "a") as f:
                            f.write(log_output + "\n")
                            
                        csv_writer.writerow(row_data)
                        csv_file.flush()

                        if not np.isnan(avg_chamfer) and avg_chamfer < best_chamfer:
                            best_chamfer = avg_chamfer
                            best_config = config
                    except Exception as exc:
                        print(f"Configuration {idx+1} generated an exception: {exc}")

        if best_config is not None:
            eps_b, lw_b, loss_b, fs_b, tau_b, mps_b = best_config
            print(f"\n{'='*70}")
            print(f"BEST CONFIG for noise={OUTLIER} (lowest Avg Chamfer = {best_chamfer:.6f})")
            print(f"  Eps={eps_b}  Lambda={lw_b}  Loss={loss_b}  F_Scale={fs_b}  F1_Tau={tau_b}  Min_Patch_Size={mps_b}")
            print(f"{'='*70}\n")

        print(f"\nNoise level {OUTLIER} complete! Saved to: {output_dir}")

    print(f"\nAll MULTI-RANSAC grid searches complete!")

if __name__ == "__main__":
    main()
