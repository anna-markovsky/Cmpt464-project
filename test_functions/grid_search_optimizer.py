import os
import csv
import itertools
import sys
import warnings
import multiprocessing
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

# current directory (.../src/runnable)
SCRIPT_DIR = Path(__file__).resolve().parent
# project root (.../IACV_GEO...)
PROJECT_ROOT = SCRIPT_DIR.parent
# src directory (.../src)
SRC_DIR = PROJECT_ROOT / "src"

# Inject paths to allow absolute imports
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")

from sq_fitting.optimization import fitGeometricModel, superquadric_residual
from evaluate_fitting import parse_superquadric_file, plot_superquadric_on_ax

# --- Constants ---
NOISE_LEVEL = "0.00"
NUM_RUNS = 10  # run_00 through run_09
SHAPE_NAMES = [
    "Sphere",
    "Smooth_Cushion",
    "Sharp_Cube",
    "Octahedron",
    "Elongated_Cylinder"
]


def process_combination(args):
    """Worker function for a single (lambda, loss, f_scale) configuration.
    
    Runs the optimizer on ALL shapes × ALL runs, averages results across runs,
    and returns per-shape averaged metrics + overall averages.
    """
    # Set matplotlib backend to non-interactive to avoid GUI issues in subprocesses
    matplotlib.use('Agg')

    idx, total_runs, lw, loss, fs, all_run_datasets, output_dir = args
    config_name = f"lw{lw}_loss-{loss}_scale{fs}"

    log_output = (f"\n{'='*70}\n"
                  f" [{idx+1}/{total_runs}] >>>> FINISHED Optimizer: {config_name} <<<<\n"
                  f"{'='*70}\n")

    # ---- Accumulate metrics over all runs for each shape ----
    # Keyed by shape name to guarantee correct averaging even if a run is missing a shape
    shape_run_alg_errors = {name: [] for name in SHAPE_NAMES}
    shape_run_l1_errors = {name: [] for name in SHAPE_NAMES}
    # Track the best run per shape (lowest algebraic error) for plotting
    shape_best_params = {}
    shape_best_points = {}
    shape_best_alg_error = {name: float('inf') for name in SHAPE_NAMES}

    for run_idx, run_data in enumerate(all_run_datasets):
        # run_data is a dict: {shape_name: {points, normals, gt_params}}
        for name in SHAPE_NAMES:
            if name not in run_data:
                continue
            data = run_data[name]

            # Run optimizer
            estimated_params = fitGeometricModel(
                data["points"], data["normals"],
                lambda_weight=lw, loss=loss, f_scale=fs
            )

            # Calculate Algebraic Error (pure geometric, lambda=0 for fair comparison)
            residuals = superquadric_residual(
                estimated_params, data["points"], data["normals"], lambda_weight=0
            )
            alg_error = np.mean(np.abs(residuals))

            # Calculate Parameter L1 Error
            param_l1_error = np.nan
            if data["gt_params"] is not None:
                param_l1_error = np.sum(np.abs(estimated_params - data["gt_params"]))

            shape_run_alg_errors[name].append(alg_error)
            shape_run_l1_errors[name].append(param_l1_error)

            # Keep the best run (lowest alg error) for plotting
            if alg_error < shape_best_alg_error[name]:
                shape_best_alg_error[name] = alg_error
                shape_best_params[name] = estimated_params
                shape_best_points[name] = data["points"]

    # ---- Compute per-shape averages across runs ----
    shape_avg_alg = []
    shape_avg_l1 = []
    for name in SHAPE_NAMES:
        shape_avg_alg.append(np.mean(shape_run_alg_errors[name]) if shape_run_alg_errors[name] else np.nan)
        shape_avg_l1.append(np.nanmean(shape_run_l1_errors[name]) if shape_run_l1_errors[name] else np.nan)

    # ---- Build the visualization figure (using run_00 fits) ----
    fig = plt.figure(figsize=(18, 10))
    fig.suptitle(
        f"Configuration: Lambda={lw} | Loss={loss} | f_scale={fs}\n"
        f"(Averaged over {NUM_RUNS} runs, plot shows best run)",
        fontsize=16, fontweight='bold'
    )

    table_text = f"Optimizer Performance (avg over {NUM_RUNS} runs)\n"
    table_text += f"{'Shape':<20} | {'Avg AlgErr':<10} | {'Avg L1 Err':<14}\n"
    table_text += "-" * 52 + "\n"

    for shape_idx, name in enumerate(SHAPE_NAMES):
        avg_ae = shape_avg_alg[shape_idx]
        avg_l1 = shape_avg_l1[shape_idx]

        table_text += f"{name:<20} | {avg_ae:<10.4f} | {avg_l1:<14.4f}\n"

        # Plot 3D shape in the corresponding subplot (indices 1 to 5)
        if name in shape_best_params:
            ax_3d = fig.add_subplot(2, 3, shape_idx + 1, projection="3d")
            plot_superquadric_on_ax(
                ax_3d, shape_best_points[name], shape_best_params[name],
                title=f"{name}\nAvg Alg Err: {avg_ae:.4f}"
            )

    # ---- Global averages ----
    global_avg_alg = np.mean(shape_avg_alg)
    global_avg_l1 = np.nanmean(shape_avg_l1)

    table_text += "-" * 52 + "\n"
    table_text += f"{'GLOBAL AVERAGE':<20} | {global_avg_alg:<10.4f} | {global_avg_l1:<14.4f}\n"

    # Add the text table to the 6th subplot
    ax_text = fig.add_subplot(2, 3, 6)
    ax_text.axis('off')
    ax_text.text(0.1, 0.8, table_text, fontfamily='monospace', fontsize=12,
                 verticalalignment='top', horizontalalignment='left',
                 transform=ax_text.transAxes)

    # ---- Build CSV row ----
    row_data = [lw, loss, fs, f"{global_avg_alg:.6f}", f"{global_avg_l1:.6f}"]
    row_data.extend([f"{err:.6f}" for err in shape_avg_alg])

    log_output += (f"  Avg Alg Error: {global_avg_alg:.6f}  |  "
                   f"Avg L1 Error: {global_avg_l1:.6f}\n")

    # Save figure inside the worker (matplotlib figures can't cross process boundaries)
    save_path = output_dir / f"{config_name}.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

    return idx, row_data, log_output


def main():
    # --- 1. Grid Search Configuration ---
    lambda_weights = [0.0, 0.1, 0.2, 0.3, 0.4]
    losses = ["linear", "soft_l1", "huber"]
    f_scales = [0.3, 0.5, 1.0, 2.0]

    output_dir = PROJECT_ROOT / "experiments" / "new" / f"grid_search_optimizer_withnoise_{NOISE_LEVEL}"
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Pre-load ALL runs × ALL shapes ---
    print(f"Pre-loading datasets for {NUM_RUNS} runs × {len(SHAPE_NAMES)} shapes "
          f"(noise level {NOISE_LEVEL})...")

    # all_run_datasets[run_idx] = dict {shape_name: {points, normals, gt_params}}
    all_run_datasets = []
    for run_idx in range(NUM_RUNS):
        run_tag = f"run_{run_idx:02d}"
        run_data = {}  # keyed by shape name for safe cross-run averaging
        for name in SHAPE_NAMES:
            rel_path = f"superquadrics/{name}/{run_tag}/{name}_withnoise_{NOISE_LEVEL}.txt"
            full_path = SRC_DIR / "data" / rel_path
            
            points, normals, gt_params = parse_superquadric_file(full_path)
            if len(points) == 0:
                print(f"  Warning: Could not load {full_path}. Skipping.")
                continue

            run_data[name] = {
                "points": points,
                "normals": normals,
                "gt_params": gt_params
            }

        if run_idx == 0:
            print(f"  Loaded {run_tag}: {len(run_data)} shapes "
                  f"({', '.join(run_data.keys())})")
        else:
            print(f"  Loaded {run_tag}: {len(run_data)} shapes")

        all_run_datasets.append(run_data)

    if not all_run_datasets or not all_run_datasets[0]:
        print("Error: No datasets loaded. Aborting.")
        return

    combinations = list(itertools.product(lambda_weights, losses, f_scales))
    total_runs = len(combinations)

    print(f"\nStarting multi-shape grid search: {total_runs} configurations to test.")
    print(f"Each configuration runs on {NUM_RUNS} runs × {len(SHAPE_NAMES)} shapes "
          f"= {NUM_RUNS * len(SHAPE_NAMES)} fits per config.\n")

    # --- 2. CSV Setup ---
    csv_file_path = output_dir / "grid_search_metrics.csv"

    with open(csv_file_path, mode='w', newline='') as csv_file:
        csv_writer = csv.writer(csv_file)

        # Dynamic header based on loaded shapes
        header = ["Lambda_Weight", "Loss", "F_Scale", "Avg_Alg_Error", "Avg_Param_L1_Error"]
        for name in SHAPE_NAMES:
            header.append(f"Avg_Alg_Err_{name}")
        csv_writer.writerow(header)

        # --- 3. Parallel Execution ---
        tasks = []
        for idx, (lw, loss, fs) in enumerate(combinations):
            tasks.append((idx, total_runs, lw, loss, fs, all_run_datasets, output_dir))

        max_workers = min(multiprocessing.cpu_count(), len(combinations), 8)
        print(f"Starting parallel execution with {max_workers} processes...\n")

        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            future_to_idx = {}
            for task in tasks:
                config_name = f"lw{task[2]}_loss-{task[3]}_scale{task[4]}"
                print(f"[Main] SUBMITTING [{task[0]+1}/{total_runs}]: {config_name}")
                future = executor.submit(process_combination, task)
                future_to_idx[future] = task[0]

            print("\n... Waiting for the first processes to finish ...\n")

            for future in as_completed(future_to_idx):
                try:
                    res_idx, row_data, log_output = future.result()
                    print(log_output)

                    # Write to CSV as processes finish
                    csv_writer.writerow(row_data)
                    csv_file.flush()

                except Exception as exc:
                    idx = future_to_idx[future]
                    print(f"Configuration {idx+1} generated an exception: {exc}")

    print(f"\nGrid search complete! Saved {total_runs} multi-shape images to: {output_dir}")
    print(f"Aggregated metrics saved to CSV: {csv_file_path}")


if __name__ == "__main__":
    main()