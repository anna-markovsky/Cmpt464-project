import numpy as np
from scipy.spatial.transform import Rotation
from .math import F, superquadric_gradient

#------------------------------------------------------------------------------------------
def _signed_power(values, power):
    """Compute sign(x) * |x|**power elementwise."""
    values = np.asarray(values, dtype=float)
    return np.sign(values) * (np.abs(values) ** power)


#------------------------------------------------------------------------------------------
def _superquadric_surface_xyz(a1, a2, a3, eps1, eps2, eta, omega):
    """Parametric superquadric surface coordinates."""
    cos_eta = np.cos(eta)
    sin_eta = np.sin(eta)
    cos_omega = np.cos(omega)
    sin_omega = np.sin(omega)

    x = a1 * _signed_power(cos_eta, eps1) * _signed_power(cos_omega, eps2)
    y = a2 * _signed_power(cos_eta, eps1) * _signed_power(sin_omega, eps2)
    z = a3 * _signed_power(sin_eta, eps1)
    return x, y, z


#------------------------------------------------------------------------------------------
def _superquadric_surface_xyz_vec(eta, omega, a1, a2, a3, eps1, eps2):
    """Vector-friendly: eta, omega same shape, returns (N,3) or broadcast shapes."""
    x, y, z = _superquadric_surface_xyz(a1, a2, a3, eps1, eps2, eta, omega)
    return np.stack(
        [np.asarray(x, dtype=float), np.asarray(y, dtype=float), np.asarray(z, dtype=float)],
        axis=-1,
    )


#------------------------------------------------------------------------------------------
def _surface_area_element(eta, omega, a1, a2, a3, eps1, eps2, h=1e-4):
    """
    Magnitude of the normal vector ||∂S/∂η × ∂S/∂ω|| = dA / (dη dω) for the
    parametric map S(η,ω). Used for (approximate) area-uniform sampling.
    """
    eta = np.asarray(eta, dtype=float)
    omega = np.asarray(omega, dtype=float)
    # ∂S/∂η
    s_pe = _superquadric_surface_xyz_vec(eta + h, omega, a1, a2, a3, eps1, eps2)
    s_me = _superquadric_surface_xyz_vec(eta - h, omega, a1, a2, a3, eps1, eps2)
    d_eta = (s_pe - s_me) / (2.0 * h)
    # ∂S/∂ω (wrap omega for finite difference near 0 / 2π)
    o_p = omega + h
    o_m = omega - h
    s_po = _superquadric_surface_xyz_vec(eta, o_p, a1, a2, a3, eps1, eps2)
    s_mo = _superquadric_surface_xyz_vec(eta, o_m, a1, a2, a3, eps1, eps2)
    d_omega = (s_po - s_mo) / (2.0 * h)
    cross = np.cross(d_eta, d_omega)
    return np.linalg.norm(cross, axis=-1)


#------------------------------------------------------------------------------------------
def _sample_points_from_triangle_mesh(vertices, faces, n_points):
    """Sample points uniformly over a 3D triangle mesh by face area."""
    triangles = vertices[faces]
    vec1 = triangles[:, 1] - triangles[:, 0]
    vec2 = triangles[:, 2] - triangles[:, 0]
    areas = 0.5 * np.linalg.norm(np.cross(vec1, vec2), axis=1)

    valid = areas > 1e-12
    if not np.any(valid):
        raise ValueError("Triangle mesh has zero area; cannot sample surface points")

    triangles = triangles[valid]
    probs = areas[valid] / areas[valid].sum()
    tri_idx = np.random.choice(triangles.shape[0], size=n_points, p=probs)
    chosen = triangles[tri_idx]

    u = np.random.rand(n_points)
    v = np.random.rand(n_points)
    sqrt_u = np.sqrt(u)

    w0 = 1.0 - sqrt_u
    w1 = sqrt_u * (1.0 - v)
    w2 = sqrt_u * v

    return (
        w0[:, None] * chosen[:, 0]
        + w1[:, None] * chosen[:, 1]
        + w2[:, None] * chosen[:, 2]
    )

#------------------------------------------------------------------------------------------
def sample_superquadric_point_cloud(
    a1, a2, a3, eps1, eps2,
    n_points=2000,
    tol=0.02,
    max_trials=2_000_000,
    batch_size=100_000
):
    """
    Point cloud on the superquadric surface F(x,y,z)=1 in canonical form.

    Sampling strategy:
    1. Build a dense triangle mesh from the parametric surface S(η,ω).
    2. Sample triangles proportionally to their 3D area.
    3. Sample uniformly inside each chosen triangle.
    4. Project the sampled points back to the exact implicit surface using the
       homogeneity of the superquadric function.

    This gives a much better approximation of uniform-by-surface-area sampling
    than uniform angles or coarse Jacobian-weighted parameter cells.
    """
    if n_points <= 0:
        return np.empty((0, 3))

    n_eta = min(384, max(96, int(np.sqrt(max(n_points, 512))) * 4))
    n_omega = min(384, max(96, int(np.sqrt(max(n_points, 512))) * 4))

    eta_vals = np.linspace(-0.5 * np.pi, 0.5 * np.pi, n_eta)
    omega_vals = np.linspace(0.0, 2.0 * np.pi, n_omega + 1)
    eta_grid, omega_grid = np.meshgrid(eta_vals, omega_vals, indexing="ij")
    x, y, z = _superquadric_surface_xyz(a1, a2, a3, eps1, eps2, eta_grid, omega_grid)
    vertices = np.column_stack((x.ravel(), y.ravel(), z.ravel()))

    faces = []
    n_cols = omega_vals.size
    for i in range(n_eta - 1):
        row0 = i * n_cols
        row1 = (i + 1) * n_cols
        for j in range(n_cols - 1):
            v00 = row0 + j
            v01 = row0 + j + 1
            v10 = row1 + j
            v11 = row1 + j + 1
            faces.append((v00, v10, v11))
            faces.append((v00, v11, v01))

    mesh_points = _sample_points_from_triangle_mesh(vertices, np.asarray(faces, dtype=int), n_points)

    # Project mesh samples back to the exact implicit surface.
    # Superquadrics are homogeneous: F(s p) = s^(2/eps1) F(p).
    vals = F(
        mesh_points[:, 0],
        mesh_points[:, 1],
        mesh_points[:, 2],
        a1,
        a2,
        a3,
        eps1,
        eps2,
    )
    vals = np.maximum(np.asarray(vals, dtype=float), 1e-12)
    scale = vals ** (-0.5 * eps1)
    points = mesh_points * scale[:, None]

    vals = F(points[:, 0], points[:, 1], points[:, 2], a1, a2, a3, eps1, eps2)
    if not np.all(np.isfinite(vals)):
        raise ValueError("Generated non-finite superquadric surface points")

    return points



#------------------------------------------------------------------------------------------
def compute_superquadric_normals(points, a1, a2, a3, eps1, eps2, eps=1e-8):
    """
    Compute unit surface normals for points on the canonical superquadric F(x,y,z)=1
    using the analytical gradient of F.

    points : (N,3) array on or near the surface.
    Returns:
        normals : (N,3) array of unit vectors. Where the gradient magnitude is
                  too small, the normal is set to [0,0,0].
    """
    P = np.asarray(points, dtype=float)
    dFx, dFy, dFz = superquadric_gradient(
        P[:, 0], P[:, 1], P[:, 2],
        a1, a2, a3, eps1, eps2
    )
    normals = np.stack([dFx, dFy, dFz], axis=1)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)

    mask = norms[:, 0] > eps
    normals[mask] /= norms[mask]
    normals[~mask] = np.array([0.0, 0.0, 0.0], dtype=float)

    return normals



#------------------------------------------------------------------------------------------
def sample_superquadric_point_cloud_with_normals(
    a1, a2, a3, eps1, eps2,
    n_points=2000,
    tol=0.02,
    max_trials=2_000_000,
    batch_size=100_000
):
    """
    Wrapper around sample_superquadric_point_cloud that also returns
    analytic surface normals for each sampled point.

    Returns:
        points  : (N,3) array on/near the surface F=1
        normals : (N,3) array of unit normals at those points
    """
    points = sample_superquadric_point_cloud(
        a1, a2, a3, eps1, eps2,
        n_points=n_points,
        tol=tol,
        max_trials=max_trials,
        batch_size=batch_size,
    )
    if points.size == 0:
        return points, np.empty((0, 3))

    normals = compute_superquadric_normals(points, a1, a2, a3, eps1, eps2)
    return points, normals


#------------------------------------------------------------------------------------------
def apply_random_pose(points, trans_bounds=(-3.0, 3.0), rng=None):
    """
    Applies a random 3D rotation and translation to the point cloud.

    Returns:
        transformed_points : (N,3) points in world frame
        R                  : (3,3) rotation matrix
        t                  : (3,) translation vector
        euler_angles       : (3,) xyz Euler angles in degrees
    """
    rng = np.random.default_rng() if rng is None else rng
    rot = Rotation.random(random_state=rng)
    R = rot.as_matrix()
    euler_angles = rot.as_euler("xyz", degrees=True)

    t = rng.uniform(trans_bounds[0], trans_bounds[1], size=3)

    transformed_points = points @ R.T + t

    return transformed_points, R, t, euler_angles


#------------------------------------------------------------------------------------------
def add_noise_and_outliers(
    points,
    normals,
    sigma=0.01,
    sigma_normal=0.0,
    outliers_perc=[0.1, 0.2, 0.3, 0.4],
    rng=None,
    return_labels=False,
):
    """
    Adds Gaussian noise to points and their normals, then creates multiple versions
    by ADDING random outliers in [-1,1]^3 with random unit normals.
    """
    rng = np.random.default_rng() if rng is None else rng
    N = points.shape[0]
    noisy_versions = {}
    # Calculate bounding box of the *transformed* points to scatter outliers accurately
    padding = 1.0
    min_bounds = np.min(points, axis=0) - padding
    max_bounds = np.max(points, axis=0) + padding
    
    for p in outliers_perc:
        # 1) Add Gaussian noise to inliers' positions
        position_noise = rng.normal(0.0, sigma, size=points.shape)
        noisy_points = points + position_noise

        # 2) Add Gaussian noise to inliers' normals and re-normalize
        normal_noise = rng.normal(0.0, sigma_normal, size=normals.shape)
        noisy_inlier_normals = normals + normal_noise
        norms = np.linalg.norm(noisy_inlier_normals, axis=1, keepdims=True)
        # Avoid division by zero
        noisy_inlier_normals = np.divide(noisy_inlier_normals, norms, out=np.zeros_like(noisy_inlier_normals), where=norms>1e-8)

        # 3) Generate outliers uniformly
        n_outliers = int(p * N)

        if n_outliers > 0:
            outliers = rng.uniform(min_bounds, max_bounds, size=(n_outliers, 3))
            
            # 4) Generate random unit normals for outliers (points on a unit sphere)
            outlier_normals = rng.normal(0.0, 1.0, size=(n_outliers, 3))
            outlier_norms = np.linalg.norm(outlier_normals, axis=1, keepdims=True)
            outlier_normals = np.divide(outlier_normals, outlier_norms, out=np.zeros_like(outlier_normals), where=outlier_norms>1e-8)

            # 5) Append outliers and their generated normals
            corrupted_points = np.vstack([noisy_points, outliers])
            corrupted_normals = np.vstack([noisy_inlier_normals, outlier_normals])
            labels = np.concatenate(
                [np.zeros((N,), dtype=int), np.ones((n_outliers,), dtype=int)],
                axis=0,
            )
        else:
            corrupted_points = noisy_points
            corrupted_normals = noisy_inlier_normals
            labels = np.zeros((N,), dtype=int)

        # Store (points, normals) or (points, normals, labels)
        if return_labels:
            noisy_versions[p] = (corrupted_points, corrupted_normals, labels)
        else:
            noisy_versions[p] = (corrupted_points, corrupted_normals)

    return noisy_versions

def sample_sphere_surface(params, n_points=1000):
    """
    Uniformly sample points on a sphere.

    Parameters
    ----------
    params : array-like
        [cx, cy, cz, r]
    n_points : int
        Number of surface points to generate.

    Returns
    -------
    points : (n_points, 3) ndarray
    """
    params = np.asarray(params, dtype=float)

    if params.shape != (4,):
        raise ValueError(
            f"Expected 4 sphere parameters, got {params.shape}"
        )

    centroid = params[:3]
    radius = params[3]

    if radius <= 0:
        raise ValueError("Sphere radius must be positive")

    # Generate random directions
    vec = np.random.normal(size=(n_points, 3))

    # Normalize directions to unit length
    norms = np.linalg.norm(vec, axis=1, keepdims=True)
    unit_vec = vec / np.maximum(norms, 1e-12)

    # Scale by radius and translate to sphere centre
    surface_points = centroid + radius * unit_vec

    return surface_points


#------------------------------------------------------------------------------------------
#def sample_sphere_surface(params, n_points=1000):
#    """
#    Sample points on a sphere surface in world coordinates.
#
#    Unpacks the full 11-parameter vector, samples the canonical surface,
#    then applies the stored rotation and translation.
#
#    Parameters
#    ----------
#    params : 
#    n_points : number of surface points to sample
#
#    Returns
#    -------
#    (n_points, 3) array in world coordinates
#    """
#    centroid = params[:3]
#    r = params[3]
#
#    vec = np.random.normal(size=(centroid, 3))
#    unit_vec = vec / np.linalg.norm(vec, axis=1, keepdims=True)

    # Scale by radius and shift to world center
#    world_coord = centroid + r * unit_vec

    #return world_coord
#------------------------------------------------------------------------------------------
def sample_superquadric_surface(params, n_points=1000):
    """
    Sample points on a superquadric surface in world coordinates.

    Unpacks the full 11-parameter vector, samples the canonical surface,
    then applies the stored rotation and translation.

    Parameters
    ----------
    params : (11,) array [a1, a2, a3, eps1, eps2, rx, ry, rz, tx, ty, tz]
    n_points : number of surface points to sample

    Returns
    -------
    (n_points, 3) array in world coordinates
    """
    a1, a2, a3, eps1, eps2, rx, ry, rz, tx, ty, tz = params
    canon = sample_superquadric_point_cloud(a1, a2, a3, eps1, eps2, n_points=n_points)
    R = Rotation.from_rotvec([rx, ry, rz]).as_matrix()
    t = np.array([tx, ty, tz], dtype=float)
    return canon @ R.T + t