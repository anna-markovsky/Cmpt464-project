import numpy as np
from scipy.spatial import cKDTree

from .sampling import sample_superquadric_surface, sample_sphere_surface

def evaluate_union(
    primitive_type,
    original_points,
    fitted_params,
    n_samples_per_primitive=2000,
    threshold=0.02,
):
    # Convert original points to array.
    original_points = np.asarray(original_points)

    # Sample the surface of every accepted primitive.
    model_points = []

    for params in fitted_params:
        if (primitive_type == "sphere"): 
            surface_points = sample_sphere_surface(
                params,
                n_points=n_samples_per_primitive,
            )  
        else:         
            surface_points = sample_superquadric_surface(
                params,
                n_points=n_samples_per_primitive,
            )

        model_points.append(surface_points)

    if len(model_points) == 0:
        print("No fitted primitives to evaluate.")
        return None

    model_points = np.vstack(model_points)
    original_tree = cKDTree(original_points)
    model_tree = cKDTree(model_points)

    original_to_model_dist, _ = model_tree.query(original_points, k=1)  # S1 -> S2
    model_to_original_dist, _ = original_tree.query(model_points, k=1)  # S2 -> S1
    # Symmetric Chamfer distance (L1)
    chamfer_l1 = (
        np.mean(original_to_model_dist)
        + np.mean(model_to_original_dist)
    )
    # Symmetric Chamfer distance (L2)
    chamfer_l2 = (
        np.mean(original_to_model_dist ** 2)
        + np.mean(model_to_original_dist ** 2)
    )
    # Hausdorff Distance
    hausdorff = max(np.max(model_to_original_dist), np.max(original_to_model_dist))

    # Surface Precision aka Inlier Ratio
    surface_precision = np.mean(model_to_original_dist < threshold)
    # Surface Recall aka Point Coverage
    surface_recall = np.mean(original_to_model_dist <= threshold)

    # F1-Score 
    if surface_precision + surface_recall > 0:
        f_score = (2 * surface_precision * surface_recall/ (surface_precision + surface_recall))
    else:
        f_score = 0.0

    print("Evalutation Metrics: ")    
    print(f"Chamfer L1: {chamfer_l1:.6f}")
    print(f"Chamfer L2: {chamfer_l2:.6f}")
    print(f"Hausdorff: {hausdorff:.6f}")
    print(f"Precision: {surface_precision:.6f}")
    print(f"Recall: {surface_recall:.6f}")
    print(f"F-score: {f_score:.6f}")