import os
import csv
import itertools
import sys
from typing import Optional
import warnings
import multiprocessing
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

from sq_fitting.solvers import singlemodel_RANSAC
from sq_fitting.io import load_labels
from evaluate_fitting import parse_superquadric_file, plot_superquadric_on_ax


def compute_inlier_metrics(estimated_inliers: np.ndarray,
                           gt_labels: np.ndarray,
                           n_points: int) -> dict:
    """
    Compare RANSAC-estimated inlier indices against ground-truth labels.

    Args:
        estimated_inliers: Array of indices that RANSAC classified as inliers.
        gt_labels: Per-point array where 0 = inlier, 1 = outlier.
        n_points: Total number of points in the cloud.

    Returns:
        Dict with precision, recall, f1, iou (all in [0, 1]).
    """
    est_set = set(estimated_inliers.tolist())
    gt_set = set(np.where(gt_labels == 0)[0].tolist())  # 0 = inlier

    tp = len(est_set & gt_set)
    fp = len(est_set - gt_set)
    fn = len(gt_set - est_set)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)
    iou       = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    misclassification_error = (fp + fn) / n_points

    return {"mis_error": misclassification_error, "precision": precision, "recall": recall, "f1": f1, "iou": iou}

def process_combination(args):
    # Set matplotlib backend to non-interactive to avoid GUI issues in subprocesses
    matplotlib.use('Agg')

    idx, total_runs, eps, lw, loss, fs, f1_tau, mps, datasets, output_dir, RANSAC_M, PATIENCE = args
    config_name = f"eps{eps}_lw{lw}_{loss}_scale{fs}_tau{f1_tau}_mps{mps}"

    log_output = f"\n{'='*70}\n [{idx+1}/{total_runs}] >>>> FINISHED RANSAC: {config_name} <<<<\n{'='*70}\n"

    fig = plt.figure(figsize=(18, 10))
    fig.suptitle(f"RANSAC | Eps={eps} | Lambda={lw} | Loss={loss} | f_scale={fs} | f1_tau={f1_tau} | mps={mps}", fontsize=16, fontweight='bold')

    total_alg_error = 0.0
    total_l1_error = 0.0
    total_inliers = 0
    shape_params_row = []
    shape_alg_errors = []
    shape_chamfer_distances = []
    shape_detection_metrics = []  # per-shape dicts with precision/recall/f1/iou

    table_text = f"RANSAC Performance Breakdown\n"
    table_text += (f"{'Shape':<18} | {'Inl':<5} | {'AlgErr':<7} | {'L1':<7} "
                   f"| {'Prec':<5} | {'Rec':<5} | {'F1':<5} | {'IoU':<5} | {'Chamfer':<10}\n")
    table_text += "-" * 91 + "\n"

    for shape_idx, data in enumerate(datasets):
        # ----------------------------------------------------
        # RUN THE FULL RANSAC PIPELINE
        # ----------------------------------------------------
        try:
            estimated_params, inliers = singlemodel_RANSAC(
                data["points"],
                data["normals"],
                eps=eps,
                m=RANSAC_M,
                seed=0,
                no_improve_patience=PATIENCE,
                improvement_plot=False,
                lambda_weight=lw,
                loss=loss,
                f_scale=fs,
                f1_tau=f1_tau,
                min_patch_size=mps,
                refinement_max_iters=5,
                inner_ransac_iters=5,
                verbose=False,
                precomputed_graph=data.get("graph"),
                precomputed_patches=data.get("patches", {}).get(mps),
                precomputed_edges=data.get("edges"),
                residual_type="radial",
                n_jobs=1
            )
        except Exception as e:
            log_output += f"  -> {data['name']} CRASHED with exception: {e}\n"
            estimated_params = None
            inliers = []

        # Fallback if RANSAC completely fails to find a model
        if estimated_params is None:
            log_output += f"  -> {data['name']} FAILED to find a model.\n"
            shape_alg_errors.append(np.nan)
            shape_chamfer_distances.append(np.nan)
            shape_params_row.extend(["FAILED"] * 11)
            shape_detection_metrics.append({"precision": np.nan, "recall": np.nan,
                                            "f1": np.nan, "iou": np.nan})
            continue

        # Mean absolute geometric distance on inliers only (no normal term, no outliers)
        from sq_fitting.optimization import geometric_residuals
        alg_error = float(np.mean(np.abs(geometric_residuals(estimated_params, data["points"][inliers]))))
        
        param_l1_error = np.nan
        if data["gt_params"] is not None:
            param_l1_error = np.sum(np.abs(estimated_params - data["gt_params"]))

        # Inlier detection quality (if ground-truth labels are available)
        det_metrics = {"precision": np.nan, "recall": np.nan,
                       "f1": np.nan, "iou": np.nan}
        if data["gt_labels"] is not None:
            det_metrics = compute_inlier_metrics(
                inliers, data["gt_labels"], len(data["points"]))
        shape_detection_metrics.append(det_metrics)

        # Chamfer distance between inliers and fitted surface
        from sq_fitting.math import evaluate_fit_chamfer
        if len(inliers) > 0:
            try:
                chamfer = evaluate_fit_chamfer(estimated_params, data["points"][inliers])
            except Exception:
                chamfer = np.nan
        else:
            chamfer = np.nan
        shape_chamfer_distances.append(chamfer)

        # Accumulate Metrics
        total_alg_error += alg_error
        total_inliers += len(inliers)
        if not np.isnan(param_l1_error):
            total_l1_error += param_l1_error

        shape_alg_errors.append(alg_error)
        # Store the 11 estimated parameters for the CSV
        shape_params_row.extend([f"{p:.4f}" for p in estimated_params])

        # Build Text Table
        chamfer_str = f"{chamfer:.6f}" if not np.isnan(chamfer) else "N/A"
        table_text += (f"{data['name'][:17]:<18} | {len(inliers):<5} | {alg_error:<7.3f} | {param_l1_error:<7.3f} "
                       f"| {det_metrics['precision']:<5.3f} | {det_metrics['recall']:<5.3f} "
                       f"| {det_metrics['f1']:<5.3f} | {det_metrics['iou']:<5.3f} | {chamfer_str:<10}\n")

        # Plot
        ax_3d = fig.add_subplot(2, 3, shape_idx + 1, projection="3d")
        plot_superquadric_on_ax(
            ax_3d, data["points"], estimated_params, 
            title=f"{data['name']}\nInliers: {len(inliers)} | Err: {alg_error:.4f}",
            inliers=inliers
        )

    # --- 5. Finalize Metrics and Table ---
    num_shapes = len(datasets)
    avg_alg_error = total_alg_error / num_shapes
    avg_l1_error = total_l1_error / num_shapes
    avg_inliers = total_inliers / num_shapes

    # Average detection metrics (ignoring NaNs from failed shapes)
    avg_prec    = np.nanmean([m["precision"] for m in shape_detection_metrics])
    avg_rec     = np.nanmean([m["recall"]    for m in shape_detection_metrics])
    avg_f1      = np.nanmean([m["f1"]        for m in shape_detection_metrics])
    avg_iou     = np.nanmean([m["iou"]       for m in shape_detection_metrics])
    avg_chamfer = np.nanmean(shape_chamfer_distances)

    table_text += "-" * 91 + "\n"
    avg_chamfer_str = f"{avg_chamfer:.6f}" if not np.isnan(avg_chamfer) else "N/A"
    table_text += (f"{'AVERAGE':<18} | {avg_inliers:<5.0f} | {avg_alg_error:<7.3f} | {avg_l1_error:<7.3f} "
                   f"| {avg_prec:<5.3f} | {avg_rec:<5.3f} | {avg_f1:<5.3f} | {avg_iou:<5.3f} | {avg_chamfer_str:<10}\n")

    ax_text = fig.add_subplot(2, 3, 6)
    ax_text.axis('off')
    ax_text.text(0.05, 0.8, table_text, fontfamily='monospace', fontsize=11, 
                 verticalalignment='top', horizontalalignment='left',
                 transform=ax_text.transAxes)

    # --- 6. Log to CSV and Save Image ---
    row_data = [eps, lw, loss, fs, f1_tau, mps, f"{avg_alg_error:.6f}", f"{avg_l1_error:.6f}", f"{avg_inliers:.1f}",
                f"{avg_prec:.4f}", f"{avg_rec:.4f}", f"{avg_f1:.4f}", f"{avg_iou:.4f}",
                f"{avg_chamfer:.6f}" if not np.isnan(avg_chamfer) else "FAILED"]
    row_data.extend([f"{err:.6f}" if not np.isnan(err) else "FAILED" for err in shape_alg_errors])
    row_data.extend([f"{cd:.6f}" if not np.isnan(cd) else "FAILED" for cd in shape_chamfer_distances])
    # Per-shape detection metrics
    for m in shape_detection_metrics:
        row_data.extend([f"{m['precision']:.4f}", f"{m['recall']:.4f}",
                         f"{m['f1']:.4f}", f"{m['iou']:.4f}"])
    row_data.extend(shape_params_row)  # Add all 55 parameters to the CSV row

    save_path = Path(output_dir) / f"{config_name}.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

    return idx, row_data, log_output, avg_chamfer, (eps, lw, loss, fs, f1_tau, mps)

def main():
    # --- 1. Grid Search Configuration ---
    eps_values = [0.1, 0.2, 0.3, 0.4]
    lambda_weights = [0.2]
    losses = ["soft_l1"]
    f_scales = [0.5, 1.0]
    f1_tau_values = [0.2, 0.3, 0.4]
    min_patch_sizes = [10, 20, 30]
    
    # Lower RANSAC iterations for grid search speed (increase for final paper runs)
    RANSAC_M = 150
    PATIENCE = 60
    
    NOISE_LEVELS = ["0.30"]
    RUN = "run_00"

    # We MUST use noisy files to test RANSAC's outlier rejection
    shape_names = [
        # "Sphere",
        # "Smooth_Cushion",
        "Sharp_Cube",
        "Octahedron",
        "Elongated_Cylinder"
    ]

    from sq_fitting.graph import initializeGraph, define_patches
    from sq_fitting.solvers import _unique_graph_edges

    for NOISE_LEVEL in NOISE_LEVELS:
        print(f"\n{'#'*70}")
        print(f"# NOISE LEVEL: {NOISE_LEVEL}")
        print(f"{'#'*70}\n")

        output_dir = PROJECT_ROOT / "experiments" / "chamfer" / f"grid_search_ransac_{NOISE_LEVEL}_{RUN}"
        output_dir.mkdir(parents=True, exist_ok=True)

        shape_files = [
            f"data/superquadrics/{name}/{RUN}/{name}_withnoise_{NOISE_LEVEL}.txt"
            for name in shape_names
        ]

        print("Pre-loading noisy datasets and precomputing graphs/patches...")
        
        datasets = []
        for rel_path in shape_files:
            full_path = SRC_DIR / rel_path
            shape_name = Path(rel_path).stem  # e.g. "Sharp_Cube_withnoise_0.10"
            
            points, normals, gt_params = parse_superquadric_file(full_path)
            if len(points) == 0:
                print(f"Warning: Could not load {full_path}. Skipping.")
                continue

            # Load ground-truth inlier/outlier labels if available
            label_path = full_path.parent / (full_path.stem + "_labels.txt")
            gt_labels: Optional[np.ndarray] = None
            if label_path.exists():
                gt_labels = load_labels(label_path)
                print(f"  --> Processing {shape_name} ({len(points)} pts, "
                      f"{int((gt_labels == 0).sum())} true inliers)...")
            else:
                print(f"  --> Processing {shape_name} ({len(points)} pts, no labels)...")

            # Precompute graph and patches once per shape
            G, _ = initializeGraph(points, m=30, r_factor=0.05)
            
            # Precompute patches for each min_patch_size value
            patches_by_mps = {}
            for mps in min_patch_sizes:
                p, _ = define_patches(G, points, min_patch_size=mps, seed=42, show_plot=False)
                patches_by_mps[mps] = p
                print(f"      mps={mps}: {len(p)} patches")
            
            edges = _unique_graph_edges(G) if normals is not None else None
                
            datasets.append({
                "name": shape_name,
                "points": points,
                "normals": normals,
                "gt_params": gt_params,
                "gt_labels": gt_labels,
                "graph": G,
                "patches": patches_by_mps,
                "edges": edges
            })
            
        if not datasets:
            print(f"Error: No datasets loaded for noise={NOISE_LEVEL}. Skipping.")
            continue

        combinations = list(itertools.product(eps_values, lambda_weights, losses, f_scales, f1_tau_values, min_patch_sizes))
        total_runs = len(combinations)
        
        print(f"Starting RANSAC grid search: {total_runs} configurations to test.")
        print(f"Warning: At {total_runs * len(datasets)} total RANSAC executions (m={RANSAC_M}), this will take time.\n")

        # --- 2. CSV Setup ---
        csv_file_path = output_dir / "ransac_grid_metrics.csv"
        
        # Check if file exists to decide whether to write the header
        file_exists = csv_file_path.exists()
        
        with open(csv_file_path, mode='a', newline='') as csv_file:
            csv_writer = csv.writer(csv_file)
            
            if not file_exists:
                # Build dynamic header
                # Metrics description:
                # Avg_Alg_Error: Average algebraic error (mean absolute residual) across all shapes
                # Avg_Param_L1_Error: Average L1 distance between estimated and ground-truth shape parameters (biased by rotation invarance, but still informative of overall parameter accuracy)
                # Avg_Inliers: Average number of points classified as inliers by RANSAC
                # Avg_Precision: Average precision in inlier detection (correctly detected inliers / all detected inliers)
                # Avg_Recall: Average recall in inlier detection (correctly detected inliers / all true inliers)
                # Avg_F1: Average F1 score (harmonic mean of precision and recall) for inlier detection
                # Avg_IoU: Average Intersection over Union for inliers (true positives / (true positives + false positives + false negatives))
                header = ["Eps", "Lambda_Weight", "Loss", "F_Scale", "F1_Tau", "Min_Patch_Size",
                          "Avg_Alg_Error", "Avg_Param_L1_Error", "Avg_Inliers",
                          "Avg_Precision", "Avg_Recall", "Avg_F1", "Avg_IoU", "Avg_Chamfer"]

                # Error columns for each shape
                for data in datasets:
                    header.append(f"Alg_Err_{data['name']}")

                # Chamfer columns for each shape
                for data in datasets:
                    header.append(f"Chamfer_{data['name']}")

                # Per-shape detection metric columns
                for data in datasets:
                    for metric in ["Precision", "Recall", "F1", "IoU"]:
                        header.append(f"{metric}_{data['name']}")
                    
                # Parameter columns for each shape (11 params * N shapes)
                param_labels = ["a1", "a2", "a3", "e1", "e2", "rx", "ry", "rz", "px", "py", "pz"]
                for data in datasets:
                    for p_lbl in param_labels:
                        header.append(f"{data['name']}_{p_lbl}")

                csv_writer.writerow(header)

            # --- 3. Parallel Execution Loop ---
            tasks = []
            for idx, (eps, lw, loss, fs, f1_tau, mps) in enumerate(combinations):
                tasks.append((idx, total_runs, eps, lw, loss, fs, f1_tau, mps, datasets, str(output_dir), RANSAC_M, PATIENCE))

            # Run configurations in parallel using ProcessPoolExecutor
            max_workers = min(multiprocessing.cpu_count(), len(combinations), 8)
            print(f"Starting parallel execution with {max_workers} processes...\n")
            
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                future_to_idx = {}
                for task in tasks:
                    idx, total_runs, eps, lw, loss, fs, f1_tau, mps, datasets, output_dir, RANSAC_M, PATIENCE = task
                    config_name = f"eps{eps}_lw{lw}_{loss}_scale{fs}_tau{f1_tau}_mps{mps}"
                    print(f"[Main] SUBMITTING [{idx+1}/{total_runs}]: {config_name}")
                    future = executor.submit(process_combination, task)
                    future_to_idx[future] = task[0]
                    
                print("\n... Waiting for the first processes to finish ...\n")

                best_chamfer = np.inf
                best_config = None

                for future in as_completed(future_to_idx):
                    idx = future_to_idx[future]
                    try:
                        res_idx, row_data, log_output, avg_chamfer, config = future.result()
                        print(log_output)
                        with open("grid_search_log.txt", "a") as f:
                            f.write(log_output)
                            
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
            print(f"BEST CONFIG for noise={NOISE_LEVEL} (lowest Avg Chamfer = {best_chamfer:.6f})")
            print(f"  Eps={eps_b}  Lambda={lw_b}  Loss={loss_b}  F_Scale={fs_b}  F1_Tau={tau_b}  Min_Patch_Size={mps_b}")
            print(f"{'='*70}\n")

        print(f"\nNoise level {NOISE_LEVEL} complete! Saved to: {output_dir}")

    print(f"\nAll RANSAC grid searches complete!")

if __name__ == "__main__":
    main()