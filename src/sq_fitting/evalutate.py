
import numpy as np
from scipy.spatial import cKDTree

from .sampling import sample_superquadric_surface

def evaluate_union(
    original_points,
    fitted_params,
    n_samples_per_primitive=2000,
    threshold=0.02,
):
    """
    Evaluate the union of fitted superquadrics against the original
    point cloud.

    original_points:
        Original point cloud, shape (N, 3).

    fitted_params:
        List of parameter sets for accepted superquadrics.

    threshold:
        Distance threshold for precision/recall/F-score.
        Must use the same coordinate units as original_points.
    """

    original_points = np.asarray(original_points)

    # Sample the surface of every accepted primitive.
    model_points = []

    for params in fitted_params:
        surface_points = sample_superquadric_surface(
            params,
            n_points=n_samples_per_primitive,
        )

        model_points.append(surface_points)

    if len(model_points) == 0:
        print("No fitted primitives to evaluate.")
        return None

    model_points = np.vstack(model_points)

    # Nearest-neighbour distances in both directions.
    original_tree = cKDTree(original_points)
    model_tree = cKDTree(model_points)

    # Original cloud -> fitted model
    d_original_to_model, _ = model_tree.query(
        original_points,
        k=1,
    )

    # Fitted model -> original cloud
    d_model_to_original, _ = original_tree.query(
        model_points,
        k=1,
    )

    # Symmetric Chamfer distance (L1 version)
    chamfer_l1 = (
        np.mean(d_original_to_model)
        + np.mean(d_model_to_original)
    )

    # Symmetric Chamfer distance (squared L2 version)
    chamfer_l2 = (
        np.mean(d_original_to_model ** 2)
        + np.mean(d_model_to_original ** 2)
    )

    # Completeness: fraction of original points explained by model
    recall = np.mean(
        d_original_to_model < threshold
    )

    # Precision: fraction of model points near original cloud
    precision = np.mean(
        d_model_to_original < threshold
    )

    if precision + recall > 0:
        f_score = (
            2 * precision * recall
            / (precision + recall)
        )
    else:
        f_score = 0.0

    # Robust maximum-distance statistic
    p95_original_to_model = np.percentile(
        d_original_to_model,
        95,
    )

    p95_model_to_original = np.percentile(
        d_model_to_original,
        95,
    )

    print("\n========== GLOBAL EVALUATION ==========")
    print(f"Original points: {len(original_points)}")
    print(f"Model surface points: {len(model_points)}")
    print(f"Fitted primitives: {len(fitted_params)}")
    print(f"Chamfer L1: {chamfer_l1:.6f}")
    print(f"Chamfer L2: {chamfer_l2:.6f}")
    print(f"Completeness / Recall: {recall:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"F-score: {f_score:.4f}")
    print(
        "95th percentile original->model: "
        f"{p95_original_to_model:.6f}"
    )
    print(
        "95th percentile model->original: "
        f"{p95_model_to_original:.6f}"
    )
    print("=====================================\n")

    return {
        "chamfer_l1": chamfer_l1,
        "chamfer_l2": chamfer_l2,
        "recall": recall,
        "precision": precision,
        "f_score": f_score,
        "p95_original_to_model": p95_original_to_model,
        "p95_model_to_original": p95_model_to_original,
    }
