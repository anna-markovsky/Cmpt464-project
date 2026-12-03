import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

"""
Load and normalize a .ply file.
Input: file path
Outputs:
- points and normals, to be used in sequential_RANSAC()
- spacing, to adjust EPS
"""
def process_ply(path):
    print(f"Loading {path.name} ...")

    pcd = o3d.io.read_point_cloud(path)
    points = np.asarray(pcd.points)
    print("Number of points:", points.shape[0])
    print("Point array shape:", points.shape)
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=0.025,
            max_nn=30
        )
    )
    bbox = points.max(axis=0) - points.min(axis=0)
    scale = float(np.max(bbox))
    points_norm = (points - points.min(axis=0)) / scale

    # measure spacing in normalised units
    d, _ = cKDTree(points_norm).query(points_norm, k=2)
    spacing = float(np.median(d[:, 1]))
    print("median spacing:", spacing)

    # normals computed in normalised coordinates
    pcd_n = o3d.geometry.PointCloud()
    pcd_n.points = o3d.utility.Vector3dVector(points_norm)
    pcd_n.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=4 * spacing, max_nn=30)
    )

    normals = np.asarray(pcd_n.normals)
    #points, normals = load_stl_as_point_cloud(str(STL_FILE), n_points=N_POINTS, seed=0)

    # Normalise to unit bounding-box so EPS is meaningful regardless of STL units
    bbox = points.max(axis=0) - points.min(axis=0)
    scale = float(np.max(bbox))
    points_norm = (points - points.min(axis=0)) / scale
    bbox_min = points.min(axis=0)
    bbox_max = points.max(axis=0)
    bbox_size = bbox_max - bbox_min

    print("Bounding box min:", bbox_min)
    print("Bounding box max:", bbox_max)
    print("Bounding box size:", bbox_size)
    print(f"  Sampled {len(points_norm)} points  |  "
        f"bbox after normalisation: {points_norm.max(axis=0) - points_norm.min(axis=0)}")

    return points_norm, normals, spacing
