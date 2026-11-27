import struct
import numpy as np



#--------------------------------------------------------------------------
def save_points(filename, points, a1, a2, a3, eps1, eps2, t, euler, outlier_perc=0.0, normals=None):
    """
    Saves the point cloud (and optionally normals) to a text file with a descriptive header.

    If normals is provided (shape (N,3)), the file will contain 6 columns:
        x y z nx ny nz
    Otherwise it will contain only the 3 coordinates:
        x y z
    """
    points = np.asarray(points, dtype=float)
    if normals is not None and normals.size > 0:
        normals = np.asarray(normals, dtype=float)
        if normals.shape != points.shape:
            raise ValueError(f"normals shape {normals.shape} does not match points shape {points.shape}")
        data_to_save = np.hstack([points, normals])
        header_last = "x y z nx ny nz"
    else:
        data_to_save = points
        header_last = "x y z"

    header = (
        f"# Superquadric parameters\n"
        f"# a1 a2 a3 = {a1:.6f} {a2:.6f} {a3:.6f}\n"
        f"# eps1 eps2 = {eps1:.6f} {eps2:.6f}\n"
        f"# t_x t_y t_z = {t[0]:.6f} {t[1]:.6f} {t[2]:.6f}\n"
        f"# rot_euler_xyz(deg) = {euler[0]:.6f} {euler[1]:.6f} {euler[2]:.6f}\n"
        f"# outliers_percentage = {outlier_perc:.6f}\n"
        f"{header_last}"
    )
    np.savetxt(
        filename,
        data_to_save,
        fmt="%.6f",
        header=header,
        comments=""
    )
    print(f"Point cloud saved to '{filename}'")


def save_labels(filename, labels):
    """
    Save per-point labels aligned with a point cloud.

    Convention:
      - 0 = inlier (belongs to the primitive)
      - 1 = outlier
    """
    labels = np.asarray(labels).reshape(-1)
    header = "# label (0=inlier, 1=outlier)"
    np.savetxt(filename, labels.astype(int), fmt="%d", header=header, comments="")
    print(f"Labels saved to '{filename}'")


def load_labels(path):
    """Load labels saved with save_labels()."""
    data = np.genfromtxt(path, comments="#")
    data = np.atleast_1d(data)
    data = data[~np.isnan(data)]
    return data.astype(int)



#--------------------------------------------------------------------------
def load_points_and_normals(path):
    """
    Load a point cloud (and optionally normals) saved with save_points().

    Returns:
        points  : (N,3) array of coordinates
        normals : (N,3) array of normals, or None if not present in the file.
    """
    data = np.genfromtxt(
        path,
        comments="#",
        skip_header=1  # skips the "x y z" or "x y z nx ny nz" header line
    )

    # Handle the case of a single point and clean NaN rows (e.g. trailing blank line)
    data = np.atleast_2d(data)
    data = data[~np.isnan(data).any(axis=1)]

    if data.shape[1] < 3:
        raise ValueError(f"Expected at least 3 columns in {path}, got shape {data.shape}")

    points = data[:, :3]
    normals = None
    if data.shape[1] >= 6:
        normals = data[:, 3:6]

    return points, normals


#--------------------------------------------------------------------------
def _is_ascii_stl(path):
    """Detect ASCII vs binary STL. Both can start with 'solid'; the reliable
    discriminator is whether the file size matches the binary layout
    (80 + 4 + n_tri × 50 bytes)."""
    import os
    try:
        with open(path, "rb") as f:
            header = f.read(84)
        if len(header) < 84:
            return True  # too small for binary; ASCII or empty
        n_tri = struct.unpack("<I", header[80:84])[0]
        size = os.path.getsize(path)
        return size != 84 + n_tri * 50
    except Exception:
        return True  # on any read error, fall through to ASCII parser


def _load_ascii_stl(path):
    """Hand-parsed ASCII STL → (face_normals, v0, v1, v2) arrays of shape (T, 3)."""
    normals_l, vertices_l = [], []
    with open(path, "r", errors="ignore") as f:
        cur_norm = None
        cur_verts = []
        for line in f:
            tok = line.strip().split()
            if not tok:
                continue
            if tok[0] == "facet" and len(tok) >= 5 and tok[1] == "normal":
                cur_norm = [float(tok[2]), float(tok[3]), float(tok[4])]
                cur_verts = []
            elif tok[0] == "vertex" and len(tok) >= 4:
                cur_verts.append([float(tok[1]), float(tok[2]), float(tok[3])])
            elif tok[0] == "endfacet":
                if cur_norm is not None and len(cur_verts) == 3:
                    normals_l.append(cur_norm)
                    vertices_l.append(cur_verts)
                cur_norm, cur_verts = None, []
    if not normals_l:
        raise ValueError(f"ASCII STL {path} contained no triangles.")
    face_normals = np.asarray(normals_l, dtype=np.float64)
    verts = np.asarray(vertices_l, dtype=np.float64)  # (T, 3, 3)
    return face_normals, verts[:, 0], verts[:, 1], verts[:, 2]


def load_stl_as_point_cloud(path, n_points=2000, seed=None):
    """
    Load an STL file (binary or ASCII) and return a uniformly sampled point
    cloud with normals.

    Sampling strategy:
      - Each triangle contributes points proportional to its area.
      - Point positions are sampled uniformly inside each chosen triangle.
      - Normals are taken from the face normal stored in the STL (constant per triangle).

    Parameters
    ----------
    path     : path to an STL file (binary or ASCII).
    n_points : number of points to sample from the surface.
    seed     : RNG seed for reproducibility.

    Returns
    -------
    points  : (n_points, 3) float64 array in the STL coordinate frame.
    normals : (n_points, 3) float64 array of unit face normals.
    """
    rng = np.random.default_rng(seed)

    # Binary STL: 80-byte header, uint32 count, then n * 50-byte records.
    # Each record: 3×float32 normal + 3×3×float32 vertices + uint16 attribute = 50 bytes.
    _tri_dtype = np.dtype([
        ("normal", np.float32, (3,)),
        ("v0",     np.float32, (3,)),
        ("v1",     np.float32, (3,)),
        ("v2",     np.float32, (3,)),
        ("attr",   np.uint16),
    ])  # 4*3*4 + 2 = 50 bytes per record

    if _is_ascii_stl(path):
        face_normals, v0, v1, v2 = _load_ascii_stl(path)
        n_tri = face_normals.shape[0]
    else:
        with open(path, "rb") as f:
            f.read(80)  # skip header
            n_tri = struct.unpack("<I", f.read(4))[0]
            raw = f.read(n_tri * 50)

        tris = np.frombuffer(raw, dtype=_tri_dtype)
        face_normals = tris["normal"].astype(np.float64)   # (T, 3)
        v0 = tris["v0"].astype(np.float64)                 # (T, 3)
        v1 = tris["v1"].astype(np.float64)                 # (T, 3)
        v2 = tris["v2"].astype(np.float64)                 # (T, 3)

    # Normalize face normals (some STL exporters store un-normalized or zero normals)
    e1 = v1 - v0
    e2 = v2 - v0
    cross = np.cross(e1, e2)
    cross_norms = np.linalg.norm(cross, axis=1, keepdims=True)
    valid = (cross_norms[:, 0] > 1e-12)[:, None]   # (T, 1) for broadcasting
    # Prefer computed normal; fall back to stored normal where degenerate
    computed = np.where(valid, cross / np.maximum(cross_norms, 1e-12), face_normals)
    unit_normals = computed / np.maximum(np.linalg.norm(computed, axis=1, keepdims=True), 1e-12)

    # Triangle areas = 0.5 * ||e1 × e2||
    areas = 0.5 * cross_norms[:, 0]
    total_area = areas.sum()
    if total_area < 1e-12:
        raise ValueError(f"STL file {path} has zero total surface area.")
    probs = areas / total_area

    # Sample triangles proportional to area
    chosen = rng.choice(n_tri, size=n_points, p=probs)

    # Uniform barycentric sampling inside each chosen triangle
    u = rng.random(n_points)
    v = rng.random(n_points)
    sqrt_u = np.sqrt(u)
    w0 = 1.0 - sqrt_u
    w1 = sqrt_u * (1.0 - v)
    w2 = sqrt_u * v

    pts = (w0[:, None] * v0[chosen]
           + w1[:, None] * v1[chosen]
           + w2[:, None] * v2[chosen])
    nrm = unit_normals[chosen]

    return pts, nrm