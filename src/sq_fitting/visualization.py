import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from scipy.spatial.transform import Rotation as _Rotation

from .sampling import sample_superquadric_point_cloud, sample_sphere_surface


def plot_point_cloud(points, title="Superquadric"):
    """
    Plots the point cloud in a 3D scatter plot.
    """
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(points[:,0], points[:,1], points[:,2], s=10)

    ax.set_xlabel("x-axis")
    ax.set_ylabel("y-axis")
    ax.set_zlabel("z-axis")
    ax.set_title(title)
    
    # --- Compute dynamic limits ---
    mins = points.min(axis=0)
    maxs = points.max(axis=0)

    # add small margin
    margin = 0.05 * (maxs - mins)
    mins -= margin
    maxs += margin

    ax.set_xlim(mins[0], maxs[0])
    ax.set_ylim(mins[1], maxs[1])
    ax.set_zlim(mins[2], maxs[2])

    # --- Keep equal aspect ratio (IMPORTANT for geometry) ---
    max_range = (maxs - mins).max() / 2.0
    mid = (maxs + mins) / 2.0

    ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
    ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
    ax.set_zlim(mid[2] - max_range, mid[2] + max_range)

    ax.set_box_aspect([1, 1, 1])

    plt.tight_layout()
    plt.show(block=False)  #so we it doesn't stop at this plot

def plot_patches(patches, data):

    fig = plt.figure(figsize=(8,7))
    ax = fig.add_subplot(111, projection='3d')

    # generate distinct colors
    #cmap = plt.cm.get_cmap('tab20', len(patches))
    cmap = plt.colormaps.get_cmap('tab20').resampled(len(patches))
    for pid, patch in enumerate(patches):
        patch_points = data[patch]

        ax.scatter(
            patch_points[:,0],
            patch_points[:,1],
            patch_points[:,2],
            s=6,
            color=cmap(pid),
            label=f'Patch {pid}'
        )

    ax.set_title("3D Visualization of Graph Patches")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")

    # keep axes proportional
    ax.set_box_aspect([1,1,1])

    plt.tight_layout()
    plt.show(block=False)

def plot_MSS(
    mss_indices,
    data,
    title=None,
    ax=None,
    show=True,
):
    """
    Plot the full point cloud and highlight the MSS points.

    Parameters
    ----------
    mss_indices : array-like
        Indices of the MSS points in `data`.
    data : (N,3) array-like
        Point cloud.
    title : str or None
        Plot title.
    ax : matplotlib 3D axis or None
        If provided, draw on this axis. Useful for subplots.
    show : bool
        Whether to call plt.show() if this function creates the figure.
    """
    P = np.asarray(data, dtype=float)
    mss_indices = np.asarray(mss_indices, dtype=int)

    created_fig = False
    if ax is None:
        fig = plt.figure(figsize=(8, 7))
        ax = fig.add_subplot(111, projection="3d")
        created_fig = True

    ax.scatter(
        P[:, 0], P[:, 1], P[:, 2],
        s=5, c="gray", alpha=0.5, label="all points"
    )
    ax.scatter(
        P[mss_indices, 0], P[mss_indices, 1], P[mss_indices, 2],
        s=40, c="red", alpha=0.9, label="MSS points"
    )

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")

    if title is None:
        title = "Point cloud + Minimal Sample Set (red)"
    ax.set_title(title)

    ax.set_box_aspect([1, 1, 1])

    if created_fig:
        plt.tight_layout()
        if show:
            plt.show()

    return ax

def plot_normals_3d(
    data,
    normals,
    arrow_length=0.1,
    subsample=1,
    point_size=4,
    point_color="gray",
    normal_color="green",
    title=None,
    show=True,
    ax=None,
    seed=None,
):
    """
    Plot the point cloud with normal vectors as 3D arrows (quiver).

    Input:
    data : (N,3) array_like
        3D point cloud.
    normals : (N,3) array_like
        Unit normals at each point. Rows with zero normal are skipped for quiver.

    Optional:
    arrow_length : float
        Length of the quiver arrows in world units.
    subsample : int
        Plot one normal every subsample points (1 = all, 10 = every 10th).
    point_size, point_color : scatter style for points.
    normal_color : color for the quiver arrows.
    title : str or None
    show : bool
    ax : Axes3D or None
    seed : int or None
        Unused (kept for API compatibility).

    Returns:
    ax : Axes3D
    """
    P = np.asarray(data, dtype=float)
    V = np.asarray(normals, dtype=float).copy()
    N = P.shape[0]
    if V.shape[0] != N or V.shape[1] != 3:
        raise ValueError("normals must have shape (N, 3) matching data")

    # Ensure normals are finite (PCA can yield NaN in degenerate cases); treat NaN as zero so they are skipped
    V = np.nan_to_num(V, nan=0.0, posinf=0.0, neginf=0.0)

    # Mask: skip zero normals; subsample for clarity
    nnorm = np.linalg.norm(V, axis=1)
    valid = nnorm > 1e-6
    valid_idx = np.where(valid)[0]
    if subsample > 1 and len(valid_idx) > 0:
        valid_idx = valid_idx[::subsample]
        valid = np.zeros(N, dtype=bool)
        valid[valid_idx] = True

    created_fig = ax is None
    if ax is None:
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection="3d")

    ax.scatter(P[:, 0], P[:, 1], P[:, 2], s=point_size, c=point_color, alpha=0.6, label="points")

    if np.any(valid):
        px = P[valid, 0]
        py = P[valid, 1]
        pz = P[valid, 2]
        u = V[valid, 0] * arrow_length
        v = V[valid, 1] * arrow_length
        w = V[valid, 2] * arrow_length
        ax.quiver(px, py, pz, u, v, w, color=normal_color, alpha=0.8, arrow_length_ratio=0.15, label="normals")

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    if title is None:
        title = "Point cloud + surface normals"
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=8)
    ax.set_xlim(P[:, 0].min(), P[:, 0].max())
    ax.set_ylim(P[:, 1].min(), P[:, 1].max())
    ax.set_zlim(P[:, 2].min(), P[:, 2].max())
    ax.set_box_aspect([1, 1, 1])

    if created_fig and show:
        ax.get_figure().tight_layout()
        plt.show()

    return ax
def plot_sphere_fit(
    data,
    params,
    inliers=None,
    n_model_points=2500,
    title=None,
    ax=None,
    show=True,
):
    """Same look as plot_superquadric_fit: gray = data, red = inliers, blue = sampled sphere.
    params = [cx, cy, cz, r]."""
    P = np.asarray(data, dtype=float)
    params = np.asarray(params, dtype=float).ravel()
    model_pts = sample_sphere_surface(params, n_points=n_model_points)

    created_fig = False
    if ax is None:
        fig = plt.figure(figsize=(9, 7))
        ax = fig.add_subplot(111, projection="3d")
        created_fig = True

    if inliers is not None:
        inliers = np.asarray(inliers, dtype=int)
        ax.scatter(P[:, 0], P[:, 1], P[:, 2], s=3, c="gray", alpha=0.15, label="data (all)")
        ax.scatter(P[inliers, 0], P[inliers, 1], P[inliers, 2], s=6, c="red", alpha=0.6, label="inliers")
    else:
        ax.scatter(P[:, 0], P[:, 1], P[:, 2], s=4, c="gray", alpha=0.4, label="data")

    ax.scatter(model_pts[:, 0], model_pts[:, 1], model_pts[:, 2],
               s=3, c="blue", alpha=0.35, label="fitted sphere (sampled)")

    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    if title is None:
        c = params[:3]
        title = f"Data + fitted sphere  (center=({c[0]:.2f},{c[1]:.2f},{c[2]:.2f}), r={params[3]:.3f})"
    ax.set_title(title)
    ax.set_box_aspect([1, 1, 1])

    if created_fig:
        plt.tight_layout()
        if show:
            plt.show()
    return ax
def plot_superquadric_fit(
    data,
    params,
    inliers=None,
    n_model_points=2500,
    tol=0.02,
    title=None,
    ax=None,
    show=True,
):
    """
    Overlay data points with a sampled point cloud from the fitted superquadric.

    params :
      - canonical-only: [a1, a2, a3, eps1, eps2]
      - with pose:      [a1, a2, a3, eps1, eps2, rx, ry, rz, tx, ty, tz]

    If pose is provided, the sampled model points are transformed to world frame:
        p_world = p_canon @ R^T + t
    """

    P = np.asarray(data, dtype=float)
    params = np.asarray(params, dtype=float).ravel()
    a1, a2, a3, eps1, eps2 = params[:5]

    model_pts = sample_superquadric_point_cloud(
        a1, a2, a3, eps1, eps2, n_points=n_model_points, tol=tol
    )

    if params.size >= 11:
        rx, ry, rz, tx, ty, tz = params[5:11]
        R = _Rotation.from_rotvec([rx, ry, rz]).as_matrix()
        t = np.array([tx, ty, tz], dtype=float)
        model_pts = model_pts @ R.T + t

    created_fig = False
    if ax is None:
        fig = plt.figure(figsize=(9, 7))
        ax = fig.add_subplot(111, projection="3d")
        created_fig = True

    if inliers is not None:
        inliers = np.asarray(inliers, dtype=int)
        ax.scatter(P[:, 0], P[:, 1], P[:, 2], s=3, c="gray", alpha=0.15, label="data (all)")
        ax.scatter(P[inliers, 0], P[inliers, 1], P[inliers, 2], s=6, c="red", alpha=0.6, label="inliers")
    else:
        ax.scatter(P[:, 0], P[:, 1], P[:, 2], s=4, c="gray", alpha=0.4, label="data")

    ax.scatter(
        model_pts[:, 0], model_pts[:, 1], model_pts[:, 2],
        s=3, c="blue", alpha=0.35, label="fitted model (sampled)"
    )

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")

    if title is None:
        title = "Data + fitted superquadric (sampled points)"
    ax.set_title(title)

    ax.set_box_aspect([1, 1, 1])

    if created_fig:
        plt.tight_layout()
        if show:
            plt.show()

    return ax

def plot_graph_3d(
    data,
    G,
    r,
    edge_subsample=1.0,
    edge_alpha=0.15,
    edge_color="b",
    edge_linewidth=0.4,
    point_size=4,
    point_alpha=0.7,
    point_color="gray",
    title=None,
    show=True,
    ax=None,
    seed=None,
):
    """
    Plot the neighbourhood graph in 3D over the point cloud.

    Input:
    data : (N,3) array_like
        3D point cloud (same as passed to initializeGraph).
    G : list[list[int]]
        Neighbourhood graph from initializeGraph(). G[i] = neighbour indices of point i.
    r : float
        Radius used to build the graph (for title/annotation).

    Optional:
    edge_subsample : float in (0, 1]
        Fraction of points whose edges are drawn. 1.0 = all edges; < 1 for fewer lines (faster/clearer).
    edge_alpha : float
        Transparency of edge lines.
    edge_color : color
        Matplotlib color for edges.
    edge_linewidth : float
        Line width for edges.
    point_size : float
        Scatter point size.
    point_alpha : float
        Transparency of points.
    point_color : color
        Matplotlib color for points.
    title : str or None
        Axes title. If None, a default with r and edge count is used.
    show : bool
        If True, call plt.show() (ignored if ax is provided).
    ax : Axes3D or None
        If provided, draw on this axes and do not create a new figure; show is not called.
    seed : int or None
        Random seed for edge_subsample < 1; None for no seed.

    Output:
    ax : Axes3D
        The axes used for drawing (existing or newly created).
    """
    P = np.asarray(data, dtype=float)
    N = P.shape[0]

    if seed is not None and edge_subsample < 1.0:
        rng = np.random.default_rng(seed)
        draw_point = rng.random(N) < edge_subsample
    else:
        draw_point = np.ones(N, dtype=bool) if edge_subsample >= 1.0 else (np.random.rand(N) < edge_subsample)

    segments = []
    for i in range(N):
        if not draw_point[i]:
            continue
        for j in G[i]:
            if i < j:
                segments.append(np.array([P[i], P[j]]))

    created_fig = ax is None
    if ax is None:
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection="3d")

    ax.scatter(
        P[:, 0], P[:, 1], P[:, 2],
        s=point_size, c=point_color, alpha=point_alpha, label="points"
    )
    if segments:
        lc = Line3DCollection(
            segments,
            colors=edge_color,
            alpha=edge_alpha,
            linewidths=edge_linewidth,
            label="graph edges",
        )
        ax.add_collection3d(lc)

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    if title is None:
        title = f"Point cloud + graph (r={r:.4f}, {len(segments)} edges)"
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=8)
    ax.set_xlim(P[:, 0].min(), P[:, 0].max())
    ax.set_ylim(P[:, 1].min(), P[:, 1].max())
    ax.set_zlim(P[:, 2].min(), P[:, 2].max())
    ax.set_box_aspect([1, 1, 1])

    if created_fig:
        ax.get_figure().tight_layout()
        if show:
            plt.show()

    return ax
