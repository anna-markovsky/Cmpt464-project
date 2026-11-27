"""
Staged grid search for sequential RANSAC.

Executes 7 parameter stages sequentially. Each stage searches a focused
parameter subset and carries the best-found values forward as the baseline
for the next stage, so later stages always build on the best earlier choices.

Stage 1 : eps + f1_tau                              (joint consensus gates)
Stage 2 : residual_type                             (radial vs algebraic)
Stage 3 : min_inliers + m                           (stopping / exploration)
Stage 4 : lambda_weight + f_scale                   (refinement quality)
Stage 5 : chamfer_max                               (final acceptance gate)
Stage 6 : graph_normal_coherency_thresh +           (graph topology)
           graph_coherency_consistency_thresh
Stage 7 : normal_angle_thresh + min_patch_size +    (misc fine-tuning)
           no_improve_patience

Dataset source is controlled by DATASET_MODE (top of file):
  "synthetic" — 5 multi-model .txt files from src/data/superquadrics_multi/
  "stl"       — all .stl files from src/data/stl_files/

Results for each stage go to:
  experiments/staged_grid_search_<mode>/<stage_name>/<stage_name>_metrics.csv

The overall best configuration is saved to:
  experiments/staged_grid_search_<mode>/best_config.json
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import csv
import itertools
import json
import multiprocessing
import sys
import warnings
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
SRC_DIR      = PROJECT_ROOT

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")

from sq_fitting.solvers import sequential_RANSAC, competitive_reassignment, primitive_fission
from sq_fitting.optimization import geometric_residuals
from sq_fitting.math import evaluate_fit_chamfer
from sq_fitting.io import load_stl_as_point_cloud

# ---------------------------------------------------------------------------
# Dataset source — flip this to switch between the two loaders:
#   "synthetic"  →  src/data/superquadrics_multi/  (5 labelled .txt clouds)
#   "stl"        →  src/data/stl_files/             (all .stl meshes found)
# ---------------------------------------------------------------------------
DATASET_MODE = "stl"

# ---------------------------------------------------------------------------
# Constants that are never searched
# ---------------------------------------------------------------------------
FIXED = {
    "max_models":           10,
    "max_aspect_ratio":     12.0,
    "lambda_size":          0.05,
    "lambda_surface":       0.0,
    "n_surface_samples":    200,
    "min_cc_size":          20,
    "loss":                 "soft_l1",
    "mss_size":             40,
    "local_k_patches":      12,
    "seed":                 42,
    "refinement_mode":      "e1_e2",
    "refinement_max_iters": 5,
    "inner_ransac_iters":   15,
}

COMPETITIVE_REASSIGN_ITERS   = 3
COMPETITIVE_SURFACE_SAMPLES  = 500
FISSION_BIMODALITY_FACTOR    = 2.5
FISSION_GAP_FACTOR           = 3.0

# ---------------------------------------------------------------------------
# Stage definitions
# ---------------------------------------------------------------------------
STAGES = [
    ("stage1_eps_tau", {
        "eps":    [0.05, 0.08, 0.10, 0.15, 0.20],
        "f1_tau": [0.20, 0.30, 0.40, 0.50],
    }),
    ("stage2_residual_type", {
        "residual_type": ["radial", "algebraic"],
    }),
    ("stage3_inliers_m", {
        "min_inliers": [15, 20, 25, 30],
        "m":           [100, 150, 200, 300],
    }),
    ("stage4_lambda_fscale", {
        "lambda_weight": [0.10, 0.20, 0.30, 0.50],
        "f_scale":       [0.30, 0.50, 0.70, 1.00],
    }),
    ("stage5_chamfer_max", {
        "chamfer_max": [0.10, 0.12, 0.15, 0.20, 0.25],
    }),
    ("stage6_graph", {
        "graph_normal_coherency_thresh":      [0.30, 0.50, 0.70, 0.85],
        "graph_coherency_consistency_thresh": [0.70, 0.85, 0.95, None],
    }),
    ("stage7_misc", {
        "normal_angle_thresh": [45.0, 60.0, 75.0],
        "min_patch_size":      [10, 20, 30],
        "no_improve_patience": [30, 40, 60],
    }),
    ("stage8_surface", {
        "lambda_surface": [0.0, 0.01, 0.05, 0.1],
        "n_surface_samples": [100, 200],
    }),
    ("stage9_joint_eps_lambda", {
        "eps": [0.03, 0.05, 0.08, 0.10],
        "lambda_weight": [0.2, 0.3, 0.4, 0.5],
    }),
]

# Starting baseline (used as-is for stage 1; updated after each stage)
DEFAULT_BASELINE = {
    "eps":                                0.05,
    "f1_tau":                             0.30,
    "residual_type":                      "radial",
    "min_inliers":                        20,
    "m":                                  200,
    "lambda_weight":                      0.30,
    "f_scale":                            0.50,
    "chamfer_max":                        0.15,
    "graph_normal_coherency_thresh":      0.50,
    "graph_coherency_consistency_thresh": 0.85,
    "normal_angle_thresh":                60.0,
    "min_patch_size":                     20,
    "no_improve_patience":                40,
    "lambda_surface":                     0.0,
    "n_surface_samples":                  200,
}

# Short aliases for config name strings
_KEY_ABBREV = {
    "eps":                                "eps",
    "f1_tau":                             "tau",
    "residual_type":                      "res",
    "min_inliers":                        "minI",
    "m":                                  "m",
    "lambda_weight":                      "lw",
    "f_scale":                            "fs",
    "chamfer_max":                        "chmax",
    "graph_normal_coherency_thresh":      "gnct",
    "graph_coherency_consistency_thresh": "gcct",
    "normal_angle_thresh":                "nat",
    "min_patch_size":                     "mps",
    "no_improve_patience":                "pat",
    "lambda_surface":                     "lsurf",
    "n_surface_samples":                  "nss",
}


def _config_name(varied_keys, config):
    parts = [f"{_KEY_ABBREV.get(k, k)}{config[k]}" for k in varied_keys]
    return "_".join(parts)


# ---------------------------------------------------------------------------
# Worker function (must be module-level for multiprocessing on Windows)
# ---------------------------------------------------------------------------
def _run_single_config(args):
    import os
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    matplotlib.use("Agg")
    config, datasets, stage_name, idx, total, varied_keys = args

    cfg_name  = _config_name(varied_keys, config)
    all_p     = {**FIXED, **config}
    eps       = all_p["eps"]

    shape_alg_errors       = []
    shape_inlier_ratios    = []
    shape_primitive_counts = []
    shape_chamfer_dists    = []

    for data in datasets:
        try:
            models = sequential_RANSAC(
                data["points"],
                data["normals"],
                eps=eps,
                max_models=all_p["max_models"],
                min_inliers=all_p["min_inliers"],
                m=all_p["m"],
                seed=all_p["seed"],
                verbose=False,
                plot_intermediate=False,
                lambda_weight=all_p["lambda_weight"],
                loss=all_p["loss"],
                f_scale=all_p["f_scale"],
                f1_tau=all_p["f1_tau"],
                min_patch_size=all_p["min_patch_size"],
                refinement_max_iters=all_p["refinement_max_iters"],
                inner_ransac_iters=all_p["inner_ransac_iters"],
                refinement_mode=all_p["refinement_mode"],
                residual_type=all_p["residual_type"],
                n_jobs=1,  # outer ProcessPoolExecutor already saturates CPUs
                max_aspect_ratio=all_p["max_aspect_ratio"],
                normal_angle_thresh=all_p["normal_angle_thresh"],
                chamfer_max=all_p["chamfer_max"],
                graph_normal_coherency_thresh=all_p["graph_normal_coherency_thresh"],
                graph_coherency_consistency_thresh=all_p["graph_coherency_consistency_thresh"],
                mss_size=all_p["mss_size"],
                local_k_patches=all_p["local_k_patches"],
                lambda_size=all_p["lambda_size"],
                lambda_surface=all_p["lambda_surface"],
                n_surface_samples=all_p["n_surface_samples"],
                min_cc_size=all_p["min_cc_size"],
                no_improve_patience=all_p["no_improve_patience"],
            )

            if models:
                models = competitive_reassignment(
                    models, data["points"], normals=data["normals"],
                    n_iters=COMPETITIVE_REASSIGN_ITERS, eps=eps,
                    n_surface_samples=COMPETITIVE_SURFACE_SAMPLES,
                    verbose=False,
                )
            if models:
                models = primitive_fission(
                    models, data["points"], normals=data["normals"],
                    eps=eps,
                    bimodality_factor=FISSION_BIMODALITY_FACTOR,
                    gap_factor=FISSION_GAP_FACTOR,
                    verbose=False,
                )
            if models:
                models = competitive_reassignment(
                    models, data["points"], normals=data["normals"],
                    n_iters=COMPETITIVE_REASSIGN_ITERS, eps=eps,
                    n_surface_samples=COMPETITIVE_SURFACE_SAMPLES,
                    verbose=False,
                )
        except Exception as exc:
            print(f"  [{cfg_name}] {data['name']} CRASHED: {exc}")
            models = []

        if not models:
            shape_alg_errors.append(np.nan)
            shape_inlier_ratios.append(np.nan)
            shape_primitive_counts.append(0)
            shape_chamfer_dists.append(np.nan)
            continue

        n_pts         = len(data["points"])
        all_inliers   = set()
        sum_alg       = 0.0
        chamfer_vals  = []

        for model in models:
            inls   = model["inlier_indices"]
            params = model["params"]
            all_inliers.update(inls.tolist())
            sum_alg += float(np.mean(np.abs(geometric_residuals(params, data["points"][inls]))))
            try:
                chamfer_vals.append(evaluate_fit_chamfer(params, data["points"][inls]))
            except Exception:
                pass

        n_m         = len(models)
        avg_alg     = sum_alg / n_m
        avg_chamfer = float(np.mean(chamfer_vals)) if chamfer_vals else np.nan
        inlier_ratio = len(all_inliers) / n_pts

        shape_alg_errors.append(avg_alg)
        shape_inlier_ratios.append(inlier_ratio)
        shape_primitive_counts.append(n_m)
        shape_chamfer_dists.append(avg_chamfer)

    avg_chamfer_all = float(np.nanmean(shape_chamfer_dists))   if shape_chamfer_dists   else np.nan
    avg_alg_all     = float(np.nanmean(shape_alg_errors))      if shape_alg_errors      else np.nan
    avg_inl_all     = float(np.nanmean(shape_inlier_ratios))   if shape_inlier_ratios   else np.nan
    avg_prim_all    = float(np.nanmean(shape_primitive_counts)) if shape_primitive_counts else 0.0

    log = (
        f"[{idx+1}/{total}] {stage_name} | {cfg_name} | "
        f"Chamfer={avg_chamfer_all:.5f}  InlRat={avg_inl_all:.3f}  "
        f"AlgErr={avg_alg_all:.4f}  Prims={avg_prim_all:.1f}"
    )

    def _fmt(v, fmt=".6f"):
        return format(v, fmt) if (v is not None and not np.isnan(v)) else "FAILED"

    row = [cfg_name]
    for k in varied_keys:
        row.append(str(config[k]))
    row += [_fmt(avg_alg_all), f"{avg_inl_all:.4f}", f"{avg_prim_all:.2f}", _fmt(avg_chamfer_all)]
    for alg, inl, np_, ch in zip(
        shape_alg_errors, shape_inlier_ratios, shape_primitive_counts, shape_chamfer_dists
    ):
        row += [_fmt(alg) if not np.isnan(alg) else "N/A",
                f"{inl:.4f}", str(np_),
                _fmt(ch)    if not np.isnan(ch)  else "N/A"]

    return cfg_name, row, log, avg_chamfer_all, config


# ---------------------------------------------------------------------------
# Stage runner
# ---------------------------------------------------------------------------
def run_stage(stage_name, param_grid, baseline, datasets, output_dir, log_path):
    stage_dir = output_dir / stage_name
    stage_dir.mkdir(parents=True, exist_ok=True)

    varied_keys = sorted(param_grid.keys())
    combos      = list(itertools.product(*[param_grid[k] for k in varied_keys]))
    total       = len(combos)

    header_line = (
        f"\n{'='*70}\n"
        f"  {stage_name}  ({total} combinations)\n"
        f"  Searching : {', '.join(varied_keys)}\n"
        f"  Baseline  : { {k: baseline[k] for k in varied_keys} }\n"
        f"{'='*70}"
    )
    print(header_line)
    with open(log_path, "a") as lf:
        lf.write(header_line + "\n")

    csv_path = stage_dir / f"{stage_name}_metrics.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        header = (["Config"] + varied_keys +
                  ["Avg_AlgErr", "Avg_InlRat", "Avg_Prims", "Avg_Chamfer"])
        for d in datasets:
            header += [f"AlgErr_{d['name']}", f"InlRat_{d['name']}",
                       f"NumPrim_{d['name']}", f"Chamf_{d['name']}"]
        writer.writerow(header)

    tasks = []
    for idx, values in enumerate(combos):
        cfg = dict(baseline)
        for k, v in zip(varied_keys, values):
            cfg[k] = v
        tasks.append((cfg, datasets, stage_name, idx, total, varied_keys))

    # Sort slowest-first so large jobs start immediately, reducing tail idle time
    tasks.sort(key=lambda t: (-t[0].get("m", 0), -t[0].get("min_inliers", 0)))

    best_chamfer = np.inf
    best_config  = dict(baseline)
    max_workers  = min(multiprocessing.cpu_count(), total)

    print(f"  Launching {max_workers} parallel workers (of {multiprocessing.cpu_count()} CPUs)...\n")

    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(_run_single_config, t): i for i, t in enumerate(tasks)}
            for future in as_completed(futures):
                try:
                    cfg_name, row, log, avg_chamfer, cfg = future.result()
                    print(log)
                    with open(log_path, "a") as lf:
                        lf.write(log + "\n")
                    writer.writerow(row)
                    f.flush()
                    if not np.isnan(avg_chamfer) and avg_chamfer < best_chamfer:
                        best_chamfer = avg_chamfer
                        best_config  = dict(cfg)
                except Exception as exc:
                    msg = f"  [ERROR] A worker crashed: {exc}"
                    print(msg)
                    with open(log_path, "a") as lf:
                        lf.write(msg + "\n")

    result_line = (
        f"\n  >>> Best for {stage_name}: chamfer={best_chamfer:.6f}\n" +
        "\n".join(f"    {k} = {best_config[k]}" for k in varied_keys)
    )
    print(result_line)
    with open(log_path, "a") as lf:
        lf.write(result_line + "\n")

    return best_config, best_chamfer


# ---------------------------------------------------------------------------
# Dataset loaders
# ---------------------------------------------------------------------------
def load_synthetic_datasets(outlier_variant="no_outliers"):
    base_dir = SRC_DIR / "data" / "superquadrics_multi"
    
    # Recursively scan for all .txt files that match the outlier_variant pattern
    txt_files = sorted(base_dir.rglob(f"*_{outlier_variant}.txt"))
    
    if not txt_files:
        print(f"  No {outlier_variant} .txt files found in {base_dir}")
        return []

    datasets = []

    for path in txt_files:
        # Extract the base shape name by removing the variant suffix from the file name
        name = path.stem.replace(f"_{outlier_variant}", "")
        
        try:
            with open(path) as f:
                rows = [ln for ln in f
                        if not ln.startswith("#") and not ln.startswith("x")]
            data = np.loadtxt(rows)
            if len(data) == 0:
                print(f"  Warning: empty file {path}, skipping.")
                continue
        except Exception as e:
            print(f"  Could not load {path}: {e}")
            continue

        points  = data[:, 0:3]
        normals = data[:, 3:6]

        if len(points) > 2000:
            rng     = np.random.default_rng(0)
            sel     = rng.choice(len(points), 2000, replace=False)
            points  = points[sel]
            normals = normals[sel]

        origin      = points.min(axis=0)
        scale       = float(np.max(points.max(axis=0) - origin))
        points_norm = (points - origin) / scale

        if outlier_variant == "with_outliers":
            from scipy.spatial import cKDTree
            tree   = cKDTree(points_norm)
            counts = tree.query_ball_point(points_norm, 0.2, return_length=True)
            keep   = counts >= 5
            points_norm = points_norm[keep]
            normals     = normals[keep]
            print(f"  {name}: density filter removed {(~keep).sum()} pts")

        datasets.append({
            "name":    f"{name}_{outlier_variant}",
            "points":  points_norm,
            "normals": normals,
        })
        print(f"  Loaded {name}_{outlier_variant}: {len(points_norm)} pts")

    return datasets


def load_stl_datasets():
    """Load every .stl file found in src/data/stl_files/ as a point cloud."""
    stl_dir  = SRC_DIR / "data" / "stl_files"
    stl_files = sorted(stl_dir.glob("*.stl"))
    if not stl_files:
        print(f"  No .stl files found in {stl_dir}")
        return []

    datasets = []
    for stl_path in stl_files:
        try:
            points, normals = load_stl_as_point_cloud(str(stl_path), n_points=2000, seed=0)
        except Exception as e:
            print(f"  Could not load {stl_path.name}: {e}")
            continue

        origin      = points.min(axis=0)
        scale       = float(np.max(points.max(axis=0) - origin))
        points_norm = (points - origin) / scale

        datasets.append({
            "name":    stl_path.stem,
            "points":  points_norm,
            "normals": normals,
        })
        print(f"  Loaded {stl_path.name}: {len(points_norm)} pts")

    return datasets


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    mode       = DATASET_MODE.lower()
    output_dir = PROJECT_ROOT / "experiments" / f"staged_grid_search_{mode}"
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path   = output_dir / f"staged_grid_search_{mode}_log.txt"

    # Clear old log
    log_path.write_text(f"Staged RANSAC Grid Search Log  [mode={mode}]\n" + "="*70 + "\n")

    if mode == "stl":
        print("Loading STL datasets...")
        datasets = load_stl_datasets()
    else:
        print("Loading synthetic datasets (no_outliers)...")
        datasets = load_synthetic_datasets("no_outliers")

    if not datasets:
        print("No datasets loaded. Exiting.")
        return
    print(f"  {len(datasets)} datasets ready.\n")

    baseline      = dict(DEFAULT_BASELINE)
    stage_summary = []

    for stage_name, param_grid in STAGES:
        best_config, best_chamfer = run_stage(
            stage_name, param_grid, baseline, datasets, output_dir, log_path
        )
        # Update only the searched parameters in the baseline
        for k in param_grid:
            baseline[k] = best_config[k]
        stage_summary.append({
            "stage":   stage_name,
            "chamfer": best_chamfer,
            "params":  {k: best_config[k] for k in sorted(param_grid)},
        })

    # ── Final summary ─────────────────────────────────────────────────────
    summary_lines = [
        "",
        "#" * 70,
        "STAGED GRID SEARCH COMPLETE",
        "#" * 70,
    ]
    for s in stage_summary:
        summary_lines.append(f"\n  {s['stage']}  (best avg chamfer = {s['chamfer']:.6f})")
        for k, v in s["params"].items():
            summary_lines.append(f"    {k} = {v}")

    summary_lines += [
        "",
        "=" * 70,
        "FINAL ACCUMULATED BEST CONFIG:",
    ]
    for k, v in sorted(baseline.items()):
        summary_lines.append(f"  {k:<45} = {v}")

    summary_text = "\n".join(summary_lines)
    print(summary_text)
    with open(log_path, "a") as lf:
        lf.write(summary_text + "\n")

    # Save best config as JSON for easy re-use
    best_config_path = output_dir / "best_config.json"
    payload = {
        "final_baseline": baseline,
        "fixed_constants": FIXED,
        "stage_summary":  stage_summary,
    }
    def _json_safe(v):
        if isinstance(v, float) and (np.isnan(v) or np.isinf(v)):
            return None
        return str(v) if not isinstance(v, (int, float, str, bool, type(None), list, dict)) else v

    with open(best_config_path, "w") as f:
        json.dump(payload, f, indent=2, default=_json_safe)
    print(f"\nSaved final config to: {best_config_path}")
    print(f"Full log saved to:     {log_path}")


if __name__ == "__main__":
    main()
