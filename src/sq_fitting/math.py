import numpy as np
from scipy.spatial import KDTree # for chamfer distance


#--------------------------------------------------------------------------
def F(xc, yc, zc, a1, a2, a3, eps1, eps2):
    """
    Canonical superquadric implicit function.
    """
    term1 = (np.abs(xc) / a1) ** (2.0 / eps2)
    term2 = (np.abs(yc) / a2) ** (2.0 / eps2)
    term3 = (np.abs(zc) / a3) ** (2.0 / eps1)
    first_piece = (term1 + term2) ** (eps2 / eps1)
    return first_piece + term3


#--------------------------------------------------------------------------
def superquadric_gradient(xc, yc, zc, a1, a2, a3, eps1, eps2):
    """
    Gradient of the canonical superquadric implicit function F.

    For F(x, y, z) = (|x|/a1)^(2/eps2) + (|y|/a2)^(2/eps2))^(eps2/eps1) + (|z|/a3)^(2/eps1),
    the partial derivatives are computed analytically and vectorized over the inputs.
    """
    xc = np.asarray(xc, dtype=float)
    yc = np.asarray(yc, dtype=float)
    zc = np.asarray(zc, dtype=float)

    # Common terms
    ux = np.abs(xc) / a1
    uy = np.abs(yc) / a2
    uz = np.abs(zc) / a3

    # Avoid numerical issues when coordinates are exactly 0
    # (sign(0) = 0 so the derivative contribution is 0 there).
    sign_x = np.sign(xc)
    sign_y = np.sign(yc)
    sign_z = np.sign(zc)

    # Powers appearing in F
    Ax = ux ** (2.0 / eps2)
    Ay = uy ** (2.0 / eps2)
    Az = uz ** (2.0 / eps1)

    S = Ax + Ay

    # dF/dx and dF/dy come from the first term
    # F1 = S^(eps2/eps1)
    # dF1/dx = (eps2/eps1) * S^(eps2/eps1 - 1) * dS/dx
    # dS/dx = (2/eps2) * (sign(x)/a1) * ux^(2/eps2 - 1)
    common_xy = (2.0 / (eps1)) * (S ** (eps2 / eps1 - 1.0))

    # To avoid invalid operations when ux or uy are zero, we guard exponents.
    pow_x = np.where(ux > 0, ux ** (2.0 / eps2 - 1.0), 0.0)
    pow_y = np.where(uy > 0, uy ** (2.0 / eps2 - 1.0), 0.0)

    dFx = common_xy * (sign_x / a1) * pow_x
    dFy = common_xy * (sign_y / a2) * pow_y

    # dF/dz comes only from the second term: Az = uz^(2/eps1)
    # dAz/dz = (2/eps1) * uz^(2/eps1 - 1) * (sign(z)/a3)
    pow_z = np.where(uz > 0, uz ** (2.0 / eps1 - 1.0), 0.0)
    dFz = (2.0 / eps1) * (sign_z / a3) * pow_z

    return dFx, dFy, dFz


#--------------------------------------------------------------------------
def chamfer_distance(P, Q):
    """
    Symmetric Chamfer distance between two point clouds.

    CD(P, Q) = mean_{p in P} min_{q in Q} ||p-q||^2
             + mean_{q in Q} min_{p in P} ||q-p||^2

    Parameters
    ----------
    P : (N, 3) array-like
    Q : (M, 3) array-like

    Returns
    -------
    float
        Symmetric Chamfer distance.
    """

    P = np.asarray(P, dtype=float)
    Q = np.asarray(Q, dtype=float)

    d_PQ, _ = KDTree(Q).query(P)
    d_QP, _ = KDTree(P).query(Q)

    return float(np.mean(d_PQ ** 2) + np.mean(d_QP ** 2))


#--------------------------------------------------------------------------
def evaluate_fit_chamfer(primitive_type, params, inlier_points, n_surface=1000):
    """
    Chamfer distance between the inlier point cloud and the fitted surface.

    Samples ``n_surface`` points on the superquadric defined by ``params``
    (in world coordinates) and returns ``chamfer_distance(inlier_points, surface)``.

    Parameters
    ----------
    params        : (11,) [a1, a2, a3, eps1, eps2, rx, ry, rz, tx, ty, tz]
    inlier_points : (K, 3) inlier subset of the point cloud
    n_surface     : number of surface points to sample (default 1000)

    Returns
    -------
    float
        Symmetric Chamfer distance (lower = better fit).
    """
    from .sampling import sample_superquadric_surface, sample_sphere_surface
    if (primitive_type == "sphere"):
        surface = sample_sphere_surface(params, n_points=n_surface)
    else:
        surface = sample_superquadric_surface(params, n_points=n_surface)
    return chamfer_distance(inlier_points, surface)
