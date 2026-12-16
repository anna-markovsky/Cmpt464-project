import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
import math
from .math import superquadric_gradient, F


def _surface_to_data_residual(params, data_tree, n_surface, lambda_surface):
    """Sample n_surface points on the SQ surface (world frame) and compute
    each sample's distance to the nearest inlier. This is the surface→data
    half of chamfer distance, used in-loss to discourage SQ surfaces from
    drifting into empty space far from the data envelope.

    Returns ``(n_surface,)`` weighted residuals or empty array if disabled.
    """
    if data_tree is None or n_surface <= 0 or lambda_surface <= 0.0:
        return np.zeros(0, dtype=float)
    from .sampling import sample_superquadric_surface
    try:
        pts = sample_superquadric_surface(params, n_points=int(n_surface))
    except Exception:
        return np.zeros(0, dtype=float)
    d, _ = data_tree.query(pts, k=1)
    d = np.nan_to_num(d.astype(float, copy=False), nan=1e3, posinf=1e3)
    return np.sqrt(lambda_surface) * d


#--------------------------------------------------------------------------
def eps_bounds_for_residual(residual_type: str):
    """Admissible ε range for a given residual formulation.

    The algebraic residual `(F-1)/||∇F||` blows up in double precision below
    ε ≈ 0.3 (the `2/ε` exponent in F dominates), so it is restricted to
    smooth/bulged shapes. Solina's radial distance multiplies F by an outer
    `ε₁/2` exponent that cancels the inner blow-up, so sharp shapes (cubes,
    bricks, coins) can be fit reliably.
    """
    if residual_type == "radial":
        # Upper bound 2.0 enables octahedron / bipyramid fits (ε=2 has cusps,
        # but radial F^(ε/2) − 1 stays bounded — no division by ||∇F||).
        return 0.1, 2.0
    return 0.3, 1.3

def sphere_residual(params, points):
    """
    Computes the residuals for a sphere model.

    Parameters:
    - params: array of 4 parameters [cx, cy, cz, r]
        - cx, cy, cz: sphere center
        - r: radius
    - points: (N, 3) array of 3D points

    Returns:
    - residuals: (N,) array of differences from the canonical surface F(x, y, z) = 1
    """
    center = params[:3]
    radius = params[3]

    # (N, 3): Broadcast center array across each 3D point
    translated_points = points - center
    # (N,): Caluculate norm for each point
    distances = np.linalg.norm(translated_points, axis=1)

    # Radial residual: distance should equal radius
    # TODO: Check that normalization/scaling isn't needed
    residuals = distances - radius
    return residuals

def superquadric_residual(params, points, normals=None, lambda_weight=0.2, lambda_eps=0.0,
                          residual_type: str = "algebraic", lambda_size: float = 0.0,
                          data_tree=None, n_surface_samples: int = 0,
                          lambda_surface: float = 0.0):
    """
    Computes the algebraic residuals for a superquadric model.
    
    Parameters:
    - params: array of 11 parameters [a1, a2, a3, e1, e2, rx, ry, rz, px, py, pz]
      - a1, a2, a3: size parameters
      - e1, e2: shape parameters
      - px, py, pz: translation vector
      - rx, ry, rz: rotation vector (axis-angle representation)
      - (Project Note: Why is this not in order of params? The last two are swapped)
    - points: (N, 3) array of 3D points
    - normals: (N, 3) array of true surface normals (optional)
    - lambda_weight: Weight for the normal consistency penalty

    Returns:
    - residuals: (N,) array of differences from the canonical surface F(x, y, z) = 1
    """    
        
    a1, a2, a3, e1, e2, rx, ry, rz, px, py, pz = params
    
    # 1. Translation: center the points relative to the superquadric position
    t = np.array([px, py, pz])
    translated_points = points - t
    
    # 2. Rotation using Scipy's Rotation Vector
    # R represents the rotation from Canonical to World coordinates
    R = Rotation.from_rotvec([rx, ry, rz]).as_matrix()
    
    # Map points into canonical coordinate frame
    # (For row vectors in numpy: p_world^T = p_canon^T * R^T --> p_canon^T = p_world^T * R)
    canonical_points = translated_points @ R
    
    xc = canonical_points[:, 0]
    yc = canonical_points[:, 1]
    zc = canonical_points[:, 2]
    
    # 3. Canonical superquadric equation (F)
    term1 = (np.abs(xc) / a1) ** (2 / e2)
    term2 = (np.abs(yc) / a2) ** (2 / e2)
    term3 = (np.abs(zc) / a3) ** (2 / e1)
    F_val = (term1 + term2) ** (e2 / e1) + term3
    
    # 4. Compute Analytical Gradients (Canonical frame)
    # Using your existing gradient function
    dFx, dFy, dFz = superquadric_gradient(xc, yc, zc, a1, a2, a3, e1, e2)
    canonical_gradients = np.column_stack((dFx, dFy, dFz))
    
    # Gradient magnitude (same in canonical and world frame due to rotation isometry)
    grad_norm = np.maximum(np.linalg.norm(canonical_gradients, axis=1), 1e-8)
    
    if residual_type == "radial":
        # Solina-Bajcsy radial distance: scale_factor * (F^(ε₁/2) − 1).
        # The outer ε₁/2 exponent cancels the inner 2/ε blow-up, so this
        # residual is bounded and well-conditioned for the entire ε range
        # (0.1 .. 1.9), enabling sharp-shape fits (ε ≪ 0.3) that the
        # algebraic distance cannot do reliably.
        scale_factor = (a1 * a2 * a3) ** (1.0 / 3.0)
        F_safe = np.maximum(F_val, 1e-12)
        dist_residual = scale_factor * (F_safe ** (e1 / 2.0) - 1.0)
    else:
        # Approximate Geometric Distance (Taubin):
        # Divides the algebraic error by the gradient magnitude
        dist_residual = (F_val - 1.0) / grad_norm
    
    # Normal Consistency Term
    if normals is not None and lambda_weight > 0:
        world_predicted_normals = canonical_gradients @ R.T
        world_predicted_normals = world_predicted_normals / (grad_norm[:, np.newaxis] + 1e-12)
        
        dot_products = np.sum(world_predicted_normals * normals, axis=1)
        # Let's assure that the dot_product is in the valid range [-1, 1]
        dot_products = np.clip(dot_products, -1.0, 1.0)
        
        normal_residual = lambda_weight * (1.0 - np.abs(dot_products))
        
        # Mask out edge/corner points where ||grad F|| is too small,
        # because the predicted normal direction is unreliable there.
        # We use median-based thresholding to adapt to each shape automatically.
        grad_norm_raw = np.linalg.norm(canonical_gradients, axis=1)
        grad_median = np.median(grad_norm_raw)
        edge_mask = grad_norm_raw < (0.1 * grad_median)
        normal_residual[edge_mask] = 0.0
        
        # Concatenate as independent residual entries: [dist(N), normal(N)] -> (2N,)
        # This gives the optimizer independent Jacobians for both terms,
        # and avoids the positive-bias problem of adding a non-negative penalty
        # to signed distance residuals.
        dist_safe = np.nan_to_num(dist_residual, nan=1e6, posinf=1e6, neginf=-1e6)
        normal_safe = np.nan_to_num(normal_residual, nan=0.0, posinf=1.0, neginf=0.0)
        parts = [dist_safe, normal_safe]
        if lambda_eps > 0:
            parts.append(np.sqrt(lambda_eps) * np.array([e1 - 1.0, e2 - 1.0]))
        if residual_type == "radial" and lambda_size > 0:
            # Solina volume penalty: prevents the radial residual from
            # ballooning the SQ around its inliers. Squared into the LSQ loss
            # this contributes λ_size · (a₁·a₂·a₃)^(2/3) — a soft "smallest
            # SQ that covers the data" preference.
            scale_factor = max((a1 * a2 * a3) ** (1.0 / 3.0), 1e-9)
            parts.append(np.array([np.sqrt(lambda_size) * scale_factor]))
        surf_res = _surface_to_data_residual(params, data_tree, n_surface_samples, lambda_surface)
        if surf_res.size > 0:
            parts.append(surf_res)
        return np.concatenate(parts)

    else:
        dist_safe = np.nan_to_num(dist_residual, nan=1e6, posinf=1e6, neginf=-1e6)
        parts = [dist_safe]
        if lambda_eps > 0:
            parts.append(np.sqrt(lambda_eps) * np.array([e1 - 1.0, e2 - 1.0]))
        if residual_type == "radial" and lambda_size > 0:
            scale_factor = max((a1 * a2 * a3) ** (1.0 / 3.0), 1e-9)
            parts.append(np.array([np.sqrt(lambda_size) * scale_factor]))
        surf_res = _surface_to_data_residual(params, data_tree, n_surface_samples, lambda_surface)
        if surf_res.size > 0:
            parts.append(surf_res)
        if len(parts) == 1:
            return dist_safe
        return np.concatenate(parts)


#--------------------------------------------------------------------------
def _build_guess_from_R(points, R_init):
    """Build an 11-parameter initial guess given a rotation matrix R_init."""
    P = np.asarray(points, dtype=float)
    centroid = np.mean(P, axis=0)
    canonical_points = (P - centroid) @ R_init
    bbox_canon = np.max(canonical_points, axis=0) - np.min(canonical_points, axis=0)
    scales = 0.5 * bbox_canon + 1e-3
    rotvec = Rotation.from_matrix(R_init).as_rotvec()
    return np.array(
        [scales[0], scales[1], scales[2], 1.0, 1.0,
         rotvec[0], rotvec[1], rotvec[2],
         centroid[0], centroid[1], centroid[2]],
        dtype=float,
    )

def _pca_initial_guess_sphere(points):
    """
    Pose-aware initial guess from PCA on the input points.

    The optimization uses ``p_canon = (p_world - t) @ R``. PCA eigenvectors
    give world directions of the principal axes, so they can directly define
    the initial ``R`` used to map the sample into a canonical frame.
    """
    P = np.asarray(points, dtype=float)
    #sum_P = sum(P)
    centroid = np.mean(P, axis=0)

    # Compute covariance matrix
    N = P.shape[0]
    centered = P - centroid
    Sigma = (centered.T @ centered) / N
    lambda1, lambda2, lambda3 = np.linalg.eigvalsh(Sigma)
    r =  np.sqrt((lambda1 + lambda2 + lambda3))

    return np.array([
        centroid[0],
        centroid[1],
        centroid[2],
        r
    ])
#--------------------------------------------------------------------------
def _pca_initial_guess(points):
    """
    Pose-aware initial guess from PCA on the input points.

    The optimization uses ``p_canon = (p_world - t) @ R``. PCA eigenvectors
    give world directions of the principal axes, so they can directly define
    the initial ``R`` used to map the sample into a canonical frame.
    """
    P = np.asarray(points, dtype=float)
    centroid = np.mean(P, axis=0)
    centered = P - centroid

    if P.shape[0] < 3:
        bbox = np.max(P, axis=0) - np.min(P, axis=0)
        scales = 0.5 * bbox + 1e-3
        return np.array(
            [
                scales[0], scales[1], scales[2],
                1.0, 1.0,
                0.0, 0.0, 0.0,
                centroid[0], centroid[1], centroid[2],
            ],
            dtype=float,
        )

    cov = np.cov(centered, rowvar=False)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    R_init = np.asarray(evecs[:, order], dtype=float)

    if np.linalg.det(R_init) < 0:
        R_init[:, -1] *= -1.0

    return _build_guess_from_R(P, R_init)


#--------------------------------------------------------------------------

def fitGeometricModel(
    primitive_type,
    points,
    normals=None,
    initial_guess=None,
    lambda_weight=0.2,
    loss="soft_l1",
    f_scale=0.01,
    xtol=1e-8,
    ftol=1e-8,
    *,
    residual_type="algebraic",
    lambda_size=0.0,
    lambda_surface=0.0,
    n_surface_samples=0,
    surface_data_cloud=None,
):
    points = np.asarray(points, dtype=float)

    # Bounding box information used by both primitive types
    mins = np.min(points, axis=0)
    maxs = np.max(points, axis=0)
    bbox = maxs - mins

    bbox_max = max(np.max(bbox), 1e-3)

    # Generate an initial guess if one was not supplied
    if initial_guess is None:
        if primitive_type == "sphere":
            initial_guess = _pca_initial_guess_sphere(points)
        else:
            initial_guess = _pca_initial_guess(points)

    initial_guess = np.asarray(initial_guess, dtype=float)

    # ==================================================
    # SPHERE FITTING
    # ==================================================
    if primitive_type == "sphere":

        # Sphere parameters: [cx, cy, cz, r]
        if initial_guess.shape != (4,):
            raise ValueError(
                f"Expected 4 sphere parameters, got {initial_guess.shape}"
            )

        lower_bounds = np.array([
            -np.inf, -np.inf, -np.inf, 1e-6
        ])

        upper_bounds = np.array([
            np.inf, np.inf, np.inf, 2.0 * bbox_max
        ])

        initial_guess = np.clip(
            initial_guess,
            lower_bounds,
            upper_bounds
        )

        try:
            result = least_squares(
                sphere_residual,
                initial_guess,
                args=([points]),
                bounds=(lower_bounds, upper_bounds),
                method="trf",
                loss=loss,
                f_scale=f_scale,
                xtol=xtol,
                ftol=ftol
            )

            return result.x

        except Exception as e:
            print(f"Sphere fitting failed: {e}")
            return initial_guess

    # ==================================================
    # SUPERQUADRIC FITTING 
    # ==================================================

    scale_lb = max(0.05 * bbox_max, 1e-3)
    scale_ub = max(2.0 * bbox_max, scale_lb + 1e-3)

    eps_lb, eps_ub = eps_bounds_for_residual(residual_type)

    lower_bounds = np.array([
        scale_lb, scale_lb, scale_lb,
        eps_lb, eps_lb,
        -2*np.pi, -2*np.pi, -2*np.pi,
        -np.inf, -np.inf, -np.inf
    ], dtype=float)

    upper_bounds = np.array([
        scale_ub, scale_ub, scale_ub,
        eps_ub, eps_ub,
        2*np.pi, 2*np.pi, 2*np.pi,
        np.inf, np.inf, np.inf
    ], dtype=float)

    if initial_guess.shape != (11,):
        raise ValueError(
            f"Expected 11 superquadric parameters, got {initial_guess.shape}"
        )

    initial_guess = np.clip(
        initial_guess,
        lower_bounds,
        upper_bounds
    )

    if lambda_surface > 0.0 and n_surface_samples > 0:
        ref_cloud = (
            points if surface_data_cloud is None
            else np.asarray(surface_data_cloud, dtype=float)
        )
        data_tree = cKDTree(ref_cloud)
    else:
        data_tree = None

    try:
        result = least_squares(
            superquadric_residual,
            initial_guess,
            args=(
                points,
                normals,
                lambda_weight,
                0.02,
                residual_type,
                lambda_size
            ),
            kwargs=dict(
                data_tree=data_tree,
                n_surface_samples=int(n_surface_samples),
                lambda_surface=float(lambda_surface),
            ),
            bounds=(lower_bounds, upper_bounds),
            method="trf",
            loss=loss,
            f_scale=f_scale,
            xtol=xtol,
            ftol=ftol
        )

        return result.x

    except Exception as e:
        print(f"Superquadric fitting failed: {e}")
        return initial_guess


#--------------------------------------------------------------------------
def predict_surface_normals(params: np.ndarray, points: np.ndarray) -> np.ndarray:
    """
    Predicted outward unit normals of the superquadric at the given world points.

    The superquadric normal direction equals the gradient ∇F (in world frame).
    Used for normal-consistency checks in consensus and diagnostics.

    Returns
    -------
    normals : (N, 3) unit-length world-frame normal vectors.
    """
    a1, a2, a3, e1, e2, rx, ry, rz, px, py, pz = params
    R = Rotation.from_rotvec([rx, ry, rz]).as_matrix()
    t = np.array([px, py, pz], dtype=float)
    P = np.asarray(points, dtype=float)
    P_canon = (P - t) @ R
    xc, yc, zc = P_canon[:, 0], P_canon[:, 1], P_canon[:, 2]
    dFx, dFy, dFz = superquadric_gradient(xc, yc, zc, a1, a2, a3, e1, e2)
    grad_canon = np.column_stack((dFx, dFy, dFz))
    grad_world = grad_canon @ R.T
    norms = np.linalg.norm(grad_world, axis=1, keepdims=True)
    return grad_world / np.maximum(norms, 1e-12)


#--------------------------------------------------------------------------------------------------
def geometric_residuals(params, points):
    """
    Signed approximate geometric distance per point: (F-1) / ||∇F||
    (same as least-squares residuals / consensus test).
    """
    return superquadric_residual(params, np.asarray(points, dtype=float))


#--------------------------------------------------------------------------------------------------
def implicit_f_minus_one(primitive_type, params, points):
    """
    Implicit function value F(x,y,z)-1 in the model's canonical frame
    (no gradient normalization). Useful to spot degenerate fits where
    |d_geo| is small but |F-1| is large.
    """

    P = np.asarray(points, dtype=float)
    params = np.asarray(params, dtype=float)
    if primitive_type == "sphere":
        if params.shape != (4,):
            raise ValueError(
                f"Expected 4 sphere parameters, got {params.shape}"
            )

        center = params[:3]
        radius = params[3]

        if radius <= 0:
            raise ValueError("Sphere radius must be positive")

        distances_squared = np.sum(
            (P - center) ** 2,
            axis=1
        )

        return distances_squared / (radius ** 2) - 1.0
    else:
        a1, a2, a3, eps1, eps2, rx, ry, rz, tx, ty, tz = params
        R = Rotation.from_rotvec([rx, ry, rz]).as_matrix()
        t = np.array([tx, ty, tz], dtype=float)
        P = np.asarray(points, dtype=float)
        P_canon = (P - t) @ R
        x, y, z = P_canon[:, 0], P_canon[:, 1], P_canon[:, 2]
        return F(x, y, z, a1, a2, a3, eps1, eps2) - 1.0


#--------------------------------------------------------------------------
def E1_total(
    f: np.ndarray,
    params: np.ndarray,
    data: np.ndarray,
    eps: float,
) -> float:
    """
    Total unary energy sum_{p in D} E1(f_p) for a binary labeling f.

    Same definition as Eq. (5), built from the same arrays as ``unary_costs_E1``:

        sum_p E1(f_p) = sum_p [ f_p=1 ? D_p(1) : D_p(0) ]

    f : (N,) with values in {0, 1} (0=outlier, 1=inlier).

    Useful for sanity checks before wiring graph-cut.
    """
    f = np.asarray(f, dtype=int).ravel()
    cost_outlier, cost_inlier = unary_costs_E1(params, data, eps)
    if f.shape[0] != cost_inlier.shape[0]:
        raise ValueError(f"f length {f.shape[0]} != N={cost_inlier.shape[0]}")
    return float(np.where(f == 1, cost_inlier, cost_outlier).sum())


#--------------------------------------------------------------------------
def geometric_residual_per_point(params: np.ndarray, data: np.ndarray) -> np.ndarray:
    """
    Signed geometric residual d(p, h) for each point (same definition as fitting).

    params : (11,) superquadric + pose, see fitGeometricModel
    data   : (N, 3)
    Returns:
        (N,) float
    """
    P = np.asarray(data, dtype=float)
    return np.asarray(geometric_residuals(params, P), dtype=float)


#--------------------------------------------------------------------------
def initial_labeling_from_consensus(
    params: np.ndarray,
    data: np.ndarray,
    eps: float,
) -> np.ndarray:
    """
    Binary labeling f_j from Eq. (2): 1 if |d(p)| < ε, else 0.

    builds the starting binary labeling f_j that GAIR-RANSAC uses 
    before graph-cut refinement. Same rule as computeConsensus in singlemodel_GAIN_RANSAC
    (geometric residual threshold).
    """
    d = geometric_residual_per_point(params, data)
    return (np.abs(d) < eps).astype(np.int8)


#--------------------------------------------------------------------------
def normalized_residual_err(
    params: np.ndarray,
    data: np.ndarray,
    eps: float,
) -> np.ndarray:
    """
    err(p, h_j) from Eq. (5): normalized absolute residual, capped at 1.

    err(p) = min(|d(p)| / ε, 1)

    Parameters
    ----------
    params : model parameters h_j (same vector as fitGeometricModel output).
    data   : (N, 3) point cloud D.
    eps    : inlier threshold ε (> 0), same as computeConsensus.

    Returns
    -------
    err : (N,) array in [0, 1].
    """
    if eps <= 0:
        raise ValueError("eps must be positive for normalized_residual_err")
    d = geometric_residual_per_point(params, data)
    return np.minimum(np.abs(d) / eps, 1.0)


def unary_costs_E1(
    params: np.ndarray,
    data: np.ndarray,
    eps: float,
):
    """
    Unary costs for binary graph cut (two labels: 0 = outlier, 1 = inlier).

    Returns
    -------
    cost_outlier : (N,)  D_p(f_p=0) = 1  for all p (Eq. 5)
    cost_inlier  : (N,)  D_p(f_p=1) = err(p, h_j)
    """
    P = np.asarray(data, dtype=float)
    n = P.shape[0]
    err = normalized_residual_err(params, data, eps)
    cost_outlier = np.ones(n, dtype=float)
    cost_inlier = err.astype(float, copy=False)
    return cost_outlier, cost_inlier


def _compute_binary_metrics_from_labels(gt_outlier: np.ndarray, pred_outlier: np.ndarray):
    """Return (tp, fp, fn, tn, precision, recall, f1, miscls) with positive=outlier."""
    gt_outlier = np.asarray(gt_outlier, dtype=bool).reshape(-1)
    pred_outlier = np.asarray(pred_outlier, dtype=bool).reshape(-1)
    if gt_outlier.shape != pred_outlier.shape:
        raise ValueError(f"gt/pred shape mismatch: {gt_outlier.shape} vs {pred_outlier.shape}")

    tp = int(np.sum((pred_outlier == True) & (gt_outlier == True)))
    fp = int(np.sum((pred_outlier == True) & (gt_outlier == False)))
    fn = int(np.sum((pred_outlier == False) & (gt_outlier == True)))
    tn = int(np.sum((pred_outlier == False) & (gt_outlier == False)))

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float((2.0 * precision * recall) / (precision + recall)) if (precision + recall) > 0 else 0.0
    miscls = float(np.mean(pred_outlier != gt_outlier))
    return tp, fp, fn, tn, precision, recall, f1, miscls