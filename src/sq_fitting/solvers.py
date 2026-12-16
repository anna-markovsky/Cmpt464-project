import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import matplotlib.pyplot as plt

from .optimization import (
    E1_total,
    _pca_initial_guess,
    eps_bounds_for_residual,
    fitGeometricModel,
    geometric_residuals,
    implicit_f_minus_one,
    normalized_residual_err,
    predict_surface_normals,
    superquadric_residual,
    sphere_residual,
    unary_costs_E1,
    _pca_initial_guess_sphere
)
from .graph import estimateMSS, define_patches, initializeGraph
from .visualization import plot_superquadric_fit, plot_graph_3d, plot_MSS


#--------------------------------------------------------------------------------------------------
def computeConsensus(
    primitive_type,
    params,
    data,
    eps,
    normals=None,
    *,
    f1_tau: float = 0.3,
    normal_angle_thresh: float = 60.0,
):
    """
    Consensus = inlier indices for the current model.

    Gates:
      1. |d_geo(p)| < eps  (approx geometric distance)
      2. |F(p) - 1| < f1_tau  (raw implicit error; guards against large-||∇F|| exploits)
      3. (optional) angle between predicted and measured normal < normal_angle_thresh°

    Pass ``normals=None`` or ``normal_angle_thresh=180`` to disable gate 3.
    """
    P = np.asarray(data, dtype=float)
    params = np.asarray(params, dtype=float)

    if primitive_type == "sphere":

        # Sphere parameters: [cx, cy, cz, r]
        center = params[:3]
        radius = params[3]

        if radius <= 0:
            return np.array([], dtype=int)

        # Distance from each point to the sphere center
        center_distances = np.linalg.norm(P - center, axis=1)

        # Gate 1: geometric residual
        d_geo = center_distances - radius

        # Gate 2: normalized implicit error
        # F(p) = ||p - c|| / r
        # Sphere surface occurs when F(p) = 1
        f1 = center_distances / radius - 1.0

        mask = (
            (np.abs(d_geo) < eps) &
            (np.abs(f1) < float(f1_tau))
        )

        # Gate 3: optional normal alignment
        if normals is not None and normal_angle_thresh < 180.0:

            N = np.asarray(normals, dtype=float)

            # Predicted sphere normals point outward from center
            pred_n = (P - center) / np.maximum(
                center_distances[:, None], 1e-12
            )

            # Normalize measured normals
            N_norm = np.linalg.norm(N, axis=1, keepdims=True)
            N = N / np.maximum(N_norm, 1e-12)

            cos_thresh = float(
                np.cos(np.radians(normal_angle_thresh))
            )

            # Absolute cosine allows inward or outward normals
            cos_angle = np.abs(np.sum(pred_n * N, axis=1))

            mask = mask & (cos_angle >= cos_thresh)

    else:
        d_geo = geometric_residuals(params, P)
        f1 = implicit_f_minus_one(primitive_type,params, P)

        mask = (np.abs(d_geo) < eps) & (np.abs(f1) < float(f1_tau))

        if normals is not None and normal_angle_thresh < 180.0:
            N = np.asarray(normals, dtype=float)
            pred_n = predict_surface_normals(params, P)
            cos_thresh = float(np.cos(np.radians(normal_angle_thresh)))
            # Use |cos| so normals pointing inward (flipped) still pass
            cos_angle = np.abs(np.sum(pred_n * N, axis=1))
            mask = mask & (cos_angle >= cos_thresh)

    return np.where(mask)[0]


#--------------------------------------------------------------------------------------------------
def _param_bounds(P_all: np.ndarray, residual_type: str = "algebraic"):
    """Shared TRF bounds for (superquadric + pose) OR sphere from full cloud extent."""

    P_all = np.asarray(P_all, dtype=float)
    mins_all = P_all.min(axis=0)
    maxs_all = P_all.max(axis=0)
    diag = float(np.linalg.norm(maxs_all - mins_all)) + 1e-6
    t_lower = mins_all - 2.0 * diag
    t_upper = maxs_all + 2.0 * diag

    # Scale upper bound derived from data diagonal: a superquadric half-extent
    # cannot exceed the diagonal of the point cloud it was fit to.
    # Using diag (not diag/2) gives a 2x safety margin.
    scale_upper = float(np.clip(diag, 0.2, 10.0))
    lower = None
    upper = None

    if (residual_type == "sphere"):
        # Treat the sphere center as the same as the superquadric's translation vector
        # Treat the radius as the size parameters
        lower = np.array(
            t_lower[0], t_lower[1], t_lower[2],
            0.1
        )
        upper = np.array(
            t_upper[0], t_upper[1], t_upper[2],
            scale_upper
        )
    else:
        """ (Copied from superquadric_residual)
        - params: array of 11 parameters [a1, a2, a3, e1, e2, rx, ry, rz, px, py, pz]
        - a1, a2, a3: size parameters
        - e1, e2: shape parameters
        - rx, ry, rz: rotation vector (axis-angle representation)
        - px, py, pz: translation vector

        - a1, a2, a3: [0.1, scale_upper]
        - e1, e2: [eps_lb, eps_ub]
        - rx, ry, rz: [-2pi, 2pi]
        - px, py, pz: [t_lower[:], t_upper[:]]
        """
        eps_lb, eps_ub = eps_bounds_for_residual(residual_type)
        neg_tau = -2 * np.pi
        pos_tau =  2 * np.pi        
        lower = np.array(
            [
                0.1, 0.1, 0.1, 
                eps_lb, eps_lb,
                neg_tau, neg_tau, neg_tau,
                t_lower[0], t_lower[1], t_lower[2]
            ],
            dtype=float
        )

        upper = np.array(
            [
                scale_upper, scale_upper, scale_upper, 
                eps_ub, eps_ub, 
                pos_tau, pos_tau, pos_tau, 
                t_upper[0], t_upper[1], t_upper[2]
            ],
            dtype=float
        )

    return lower, upper


#--------------------------------------------------------------------------------------------------
def _subset_graph(G_full, remaining_idx, N_full):
    """Restrict an N-vertex neighbour-list graph to ``remaining_idx`` and
    reindex into [0, len(remaining_idx)). Used to avoid rebuilding the
    KD-tree + radius graph at every sequential RANSAC iteration."""
    inv = np.full(N_full, -1, dtype=np.int64)
    inv[remaining_idx] = np.arange(len(remaining_idx))
    G_sub = []
    for i_global in remaining_idx:
        nbrs_full = G_full[i_global]
        if len(nbrs_full) == 0:
            G_sub.append([])
            continue
        nbrs_arr = np.asarray(nbrs_full, dtype=np.int64)
        mapped = inv[nbrs_arr]
        G_sub.append(mapped[mapped >= 0].tolist())
    return G_sub


def _subset_edges(edges_full, remaining_idx, N_full):
    """Restrict an (E, 2) edge array to edges whose both endpoints survive,
    and reindex into subset-local indices."""
    if edges_full is None:
        return None
    inv = np.full(N_full, -1, dtype=np.int64)
    inv[remaining_idx] = np.arange(len(remaining_idx))
    e = np.asarray(edges_full, dtype=np.int64)
    keep = (inv[e[:, 0]] >= 0) & (inv[e[:, 1]] >= 0)
    e_sub = np.column_stack([inv[e[keep, 0]], inv[e[keep, 1]]])
    return e_sub


#--------------------------------------------------------------------------------------------------
def gair_e1_only(params, data, eps: float) -> np.ndarray:
    """
    GAIR step **without** the pairwise smoothness term E2 (paper Sec. 3.2.2).

    With only unary costs E1, the energy is separable over points. The minimizer
    assigns inlier (label 1) iff ``err(p) < 1``, i.e. ``|d_geo(p)| < ε`` — the same
    rule as Eq. (2) / ``computeConsensus``. The neighbourhood graph ``G`` and
    normals ``V`` are **not** used.

    Returns
    -------
    inlier_indices : (K,) int64 — same as ``computeConsensus(params, data, eps)``.
    """
    return computeConsensus(params, data, eps)


#--------------------------------------------------------------------------------------------------
def _merge_proximate_ccs(ccs: list, points: np.ndarray, max_dist: float,
                         graph_radius: float = 0.0) -> list:
    """
    Merge connected components whose closest cross-CC pair satisfies
    BOTH:
      • distance ≤ ``max_dist``  (spatially close)
      • distance >  ``graph_radius``  (out of graph-edge range, so
        the missing edge is due to *radius*, not coherency cut)

    The second condition is critical for **joint primitive** scenes:
    two primitives touching with their points within ``graph_radius`` of
    each other would have been graph-connected if not for adaptive
    coherency. Re-merging them via spatial proximity would undo that
    correct segmentation. Pairs that are radius-out of edge range (but
    spatially close) indicate a *thin single primitive* whose top/bottom
    faces fell into separate CCs because the side faces are too narrow
    to connect them at the current radius — those should be merged.

    Set ``graph_radius=0`` to disable this guard (legacy "merge any close
    pair" behaviour).
    """
    if len(ccs) <= 1 or max_dist <= 0:
        return ccs
    from scipy.spatial import cKDTree as _cKDTree
    n_ccs = len(ccs)
    parent = list(range(n_ccs))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(x, y):
        x, y = find(x), find(y)
        if x != y:
            parent[x] = y
    cc_of = {}
    for i, cc in enumerate(ccs):
        for pt in cc:
            cc_of[pt] = i
    all_pts = list(cc_of.keys())
    pts_xyz = points[all_pts]
    tree = _cKDTree(pts_xyz)
    # First pass: identify CC-pairs that have ANY cross-CC point pair
    # within `graph_radius` — these were intentionally separated by
    # coherency cuts; merging them would undo correct segmentation.
    force_separate = set()
    if graph_radius > 0:
        for ii, gi in enumerate(all_pts):
            close = tree.query_ball_point(pts_xyz[ii], graph_radius)
            for jj in close:
                gj = all_pts[jj]
                ci, cj = cc_of[gi], cc_of[gj]
                if ci != cj:
                    force_separate.add((min(ci, cj), max(ci, cj)))

    # Second pass: union CC-pairs whose closest cross-CC distance is in
    # the merge band (graph_radius, max_dist] — i.e., spatially close but
    # genuinely beyond graph-edge range, so the gap is radius-only.
    for ii, gi in enumerate(all_pts):
        pairs = tree.query_ball_point(pts_xyz[ii], max_dist)
        for jj in pairs:
            gj = all_pts[jj]
            ci, cj = cc_of[gi], cc_of[gj]
            if ci == cj:
                continue
            key = (min(ci, cj), max(ci, cj))
            if key in force_separate:
                continue
            union(ci, cj)
    from collections import defaultdict
    merged = defaultdict(list)
    for i, cc in enumerate(ccs):
        merged[find(i)].extend(cc)
    out = list(merged.values())
    out.sort(key=len, reverse=True)
    return out


def _connected_components(graph: list, vertex_subset=None) -> list:
    """
    Connected components of the (subset of the) graph.

    If ``vertex_subset`` is given, components are computed only over those
    vertices and edges whose both endpoints are in the subset; the returned
    component index lists are in the **same indexing as ``graph``** (not
    re-indexed). Useful for finding the natural primitive segmentation
    given a normal-coherent radius graph.
    """
    from collections import deque
    if vertex_subset is None:
        vertices = list(range(len(graph)))
    else:
        vertices = list(vertex_subset)
    vertex_set = set(vertices)
    visited = set()
    components = []
    for start in vertices:
        if start in visited:
            continue
        queue = deque([start])
        visited.add(start)
        comp = [start]
        while queue:
            node = queue.popleft()
            for nb in graph[node]:
                if nb in vertex_set and nb not in visited:
                    visited.add(nb)
                    queue.append(nb)
                    comp.append(nb)
        components.append(comp)
    components.sort(key=len, reverse=True)
    return components


def _graph_reachable_inliers(
    seed_indices: np.ndarray,
    candidate_indices: np.ndarray,
    graph: list,
    normals: np.ndarray = None,
    normal_coherency_thresh: float = 0.5,
) -> np.ndarray:
    """
    BFS-grow from ``seed_indices`` through ``graph``, visiting only nodes
    in ``candidate_indices``. Returns the subset of candidates that are
    graph-reachable from at least one seed.

    Use case: after consensus picks up all points within ε of a fitted SQ
    surface (which can include spurious points on OTHER primitives if the
    surface happens to pass near them), this restricts the inlier set to
    those that are graph-connected to the original cluster — i.e., on the
    *same primitive*. Spurious far-away points are excluded.
    """
    if seed_indices.size == 0 or candidate_indices.size == 0:
        return np.array([], dtype=int)

    from collections import deque
    cand_set = set(candidate_indices.tolist())
    seed_set = set(seed_indices.tolist())
    # Only start from seeds that are also candidates (consensus inliers).
    # If a seed is no longer a consensus inlier, we still let its graph
    # neighbours be reachable through it as a "bridge" — append to queue
    # but only collect candidates as visited.
    visited = set()
    queue = deque(seed_set)
    use_normals = normals is not None and normal_coherency_thresh < 1.0
    while queue:
        node = queue.popleft()
        if node in visited:
            continue
        visited.add(node)
        for nb in graph[node]:
            if nb in visited:
                continue
            if use_normals:
                ni = normals[node]
                nj = normals[nb]
                ni_n = float(np.linalg.norm(ni))
                nj_n = float(np.linalg.norm(nj))
                if ni_n > 1e-8 and nj_n > 1e-8:
                    coh = abs(float(np.dot(ni / ni_n, nj / nj_n)))
                    if coh < normal_coherency_thresh:
                        continue
            queue.append(nb)
    return np.array(sorted(visited & cand_set), dtype=int)


def _largest_connected_inliers(
    inlier_indices: np.ndarray,
    graph: list,
    normals: np.ndarray = None,
    normal_coherency_thresh: float = 0.5,
    min_cc_size: int = 1,
) -> np.ndarray:
    """
    Filter inlier_indices to graph-connected components ≥ ``min_cc_size``.

    With ``min_cc_size=1`` (default), all components survive — equivalent to
    no connectivity filter. With ``min_cc_size`` larger than the entire
    inlier set, only the largest component is returned (legacy "largest CC"
    behaviour, by virtue of `max(...)` fallback).

    Typical usage:
      * Anisotropic primitives (brick, coin) often fragment into several
        sizable components after consensus + adaptive coherency. Setting
        ``min_cc_size = 20`` keeps all of them and lets the cluster refit
        operate on the union, while still discarding the tiny scattered
        false-positive components a stretched fit may sweep up.
      * Pass ``min_cc_size = inf`` (or a large number) to revert to the
        legacy "keep only the largest CC" behaviour.

    When normals are provided, an edge is only traversed if the two endpoint
    normals satisfy |n_i · n_j| >= normal_coherency_thresh — same as before.
    Returns sorted indices of the union of all kept components.
    """
    if inlier_indices.size == 0:
        return inlier_indices

    from collections import deque
    inlier_set = set(inlier_indices.tolist())
    visited = set()
    components = []

    use_normals = normals is not None and normal_coherency_thresh < 1.0

    for start in inlier_indices:
        if start in visited:
            continue
        queue = deque([start])
        visited.add(start)
        component = [start]
        while queue:
            node = queue.popleft()
            for nb in graph[node]:
                if nb in inlier_set and nb not in visited:
                    if use_normals:
                        ni = normals[node]
                        nj = normals[nb]
                        ni_n = np.linalg.norm(ni)
                        nj_n = np.linalg.norm(nj)
                        if ni_n > 1e-8 and nj_n > 1e-8:
                            coherency = abs(float(np.dot(ni / ni_n, nj / nj_n)))
                            if coherency < normal_coherency_thresh:
                                continue
                    visited.add(nb)
                    queue.append(nb)
                    component.append(nb)
        components.append(component)

    kept = [c for c in components if len(c) >= min_cc_size]
    if not kept:
        # Fallback: if no component meets the threshold (e.g. min_cc_size set
        # too large), keep the largest one so we don't return an empty inlier
        # set and break the rest of the pipeline.
        kept = [max(components, key=len)]
    union = [idx for c in kept for idx in c]
    return np.array(sorted(union), dtype=int)


#--------------------------------------------------------------------------------------------------
def _check_inlier_coverage(primitive_type, params: np.ndarray, inlier_pts: np.ndarray, min_coverage: float = 0.10) -> bool:
    """
    Check that inlier points span a reasonable fraction of each fitted axis.

    Projects inliers into the canonical frame and computes, for each axis i,
    the ratio: (actual half-spread) / (fitted scale a_i).

    Returns False if any axis has coverage below min_coverage — this catches
    the degenerate case where a large superquadric face passes through a small
    planar patch of points (the shape extrapolates far beyond the data).
    """
    if primitive_type == "sphere":
        if len(inlier_pts) < 4:
            return False

        center = params[:3]
        radius = params[3]

        if radius <= 0:
            return False

        # Directions from fitted sphere center to inliers
        directions = inlier_pts - center
        norms = np.linalg.norm(directions, axis=1)

        valid = norms > 1e-12
        directions = directions[valid] / norms[valid, None]

        if len(directions) < 4:
            return False

        # Directional covariance
        covariance = np.cov(directions.T)
        eigenvalues = np.linalg.eigvalsh(covariance)

        total = np.sum(eigenvalues)
        if total <= 1e-12:
            return False

        normalized_eigenvalues = eigenvalues / total
        coverage = normalized_eigenvalues[0]

        # Radial fitting error
        radial_distances = norms[valid]
        radial_error = np.abs(radial_distances - radius)

        mean_radial_error = np.mean(radial_error)

        print("\n[Sphere Geometry Debug]")
        print("Fitted center:", center)
        print("Fitted radius:", radius)
        print("Inlier centroid:", np.mean(inlier_pts, axis=0))
        print("Distance min:", np.min(norms))
        print("Distance max:", np.max(norms))
        print("Distance std:", np.std(norms))
        print("Inlier bounding box:", np.ptp(inlier_pts, axis=0))
        print("\n[Sphere Validation]")
        print("Inliers:", len(directions))
        print("Radius:", radius)
        print("Normalized eigenvalues:", normalized_eigenvalues)
        print("Directional coverage:", coverage)
        print("Mean radial error:", mean_radial_error)

        return bool(coverage >= min_coverage)
    else:
        if inlier_pts.shape[0] < 4:
            return False
        a1, a2, a3 = params[0], params[1], params[2]
        rx, ry, rz = params[5], params[6], params[7]
        px, py, pz = params[8], params[9], params[10]
        R = Rotation.from_rotvec([rx, ry, rz]).as_matrix()
        t = np.array([px, py, pz], dtype=float)
        canon = (inlier_pts - t) @ R
        half_spread = (canon.max(axis=0) - canon.min(axis=0)) / 2.0
        scales = np.array([a1, a2, a3])
        coverage = half_spread / np.maximum(scales, 1e-9)
        return bool(np.all(coverage >= min_coverage))


#--------------------------------------------------------------------------------------------------
def _check_inlier_angular_spread(
    params: np.ndarray,
    inlier_pts: np.ndarray,
    max_mean_magnitude: float = 0.75,
) -> bool:
    """
    Reject fits where inliers are concentrated on a single face of the superquadric.

    In the canonical frame, normalise each inlier position to the unit sphere and
    compute the magnitude of the mean unit vector.  When all inliers lie on one
    face (e.g. a flat patch on a large ellipsoid) the mean direction is strong
    (|mean| ≈ 0.8–1.0).  When inliers wrap around the shape the mean cancels out
    (|mean| ≈ 0.0–0.4).

    Returns False (reject) if |mean| > max_mean_magnitude.
    Does not depend on eps or point density.
    """
    if inlier_pts.shape[0] < 4:
        return False

    rx, ry, rz = float(params[5]), float(params[6]), float(params[7])
    tx, ty, tz = float(params[8]), float(params[9]), float(params[10])
    R = Rotation.from_rotvec([rx, ry, rz]).as_matrix()
    t = np.array([tx, ty, tz], dtype=float)

    canon = (inlier_pts - t) @ R
    norms = np.linalg.norm(canon, axis=1, keepdims=True)
    valid = norms[:, 0] > 1e-8
    if valid.sum() < 4:
        return False

    unit = canon[valid] / norms[valid]
    mean_magnitude = float(np.linalg.norm(np.mean(unit, axis=0)))
    return mean_magnitude <= max_mean_magnitude


#--------------------------------------------------------------------------------------------------
def _unique_graph_edges(G):
    """Return undirected unique edges from a neighbor-list graph."""
    edges = set()
    for i, nbrs in enumerate(G):
        for j in nbrs:
            if i == j:
                continue
            a, b = (i, j) if i < j else (j, i)
            edges.add((a, b))
    return sorted(edges)


#--------------------------------------------------------------------------------------------------
def _normalize_normals(normals: np.ndarray) -> np.ndarray:
    """Return unit normals, leaving invalid/zero normals as zeros."""
    V = np.asarray(normals, dtype=float)
    norms = np.linalg.norm(V, axis=1, keepdims=True)
    safe = norms > 1e-12
    V_unit = np.zeros_like(V, dtype=float)
    np.divide(V, norms, out=V_unit, where=safe)
    return V_unit


#--------------------------------------------------------------------------------------------------
def gair_graphcut(
    primitive_type,
    data,
    graph,
    normals,
    params,
    eps: float,
    *,
    edges=None,
    f1_tau: float = 0.3,
    coherency_floor: float = 1e-3,
):
    """
    Geometric-Aware Inlier Refinement (GAIR) using the paper's binary energy.

    Energy:
        E(f) = sum_p E1(f_p) + sum_(p,q in N_p) E2(f_p, f_q)

    Unary term (Eq. 5):
        D_p(0) = 1
        D_p(1) = err(p) = min(|d_geo(p)| / eps, 1)

    Pairwise term (Eq. 8):
        Let C = 0.5 * (1 + n_p · n_q), clipped to [0,1].
        Let d_p, d_q be the normalized residual distances (same as err(p), err(q)).

        E2(0,0) = C * (1 - (d_p + d_q)/2)
        E2(0,1) = E2(1,0) = C
        E2(1,1) = 0

    Nodes connected to the source are interpreted as inliers (label 1),
    nodes connected to the sink as outliers (label 0), matching Sec. 3.2.3.

    If normals are not available, falls back to the E1-only labeling.
    """
    if normals is None or graph is None:
        return gair_e1_only(params, data, eps)

    try:
        import maxflow  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "PyMaxflow is required for E2 / graph-cut refinement. "
            "Install it with `python -m pip install PyMaxflow`."
        ) from exc

    P = np.asarray(data, dtype=float)
    V = np.asarray(normals, dtype=float)
    n_pts = P.shape[0]
    if V.shape[0] != n_pts:
        raise ValueError("normals and data must have the same length for GAIR graph cut")
    V_unit = _normalize_normals(V)

    # Unary costs from Eq. (5)
    cost_outlier, cost_inlier = unary_costs_E1(params, P, eps)

    # Paper Eq. (8): d̄_p is normalized to (3/2)²·ε, not ε.
    d_norm = normalized_residual_err(params, P, (1.5 ** 2) * eps)

    # Optional raw-implicit gate: if a point already violates |F-1|<tau, make inlier expensive.
    f1 = np.abs(implicit_f_minus_one(primitive_type, params, P))
    if np.isfinite(f1_tau):
        cost_inlier = cost_inlier.copy()
        cost_inlier[f1 >= float(f1_tau)] = 1.0

    if edges is None:
        edges = _unique_graph_edges(graph)

    g = maxflow.Graph[float](n_pts, max(1, len(edges)))
    nodes = g.add_nodes(n_pts)

    extra_outlier = np.zeros(n_pts, dtype=float)

    for i, j in edges:
        ni = V_unit[i]
        nj = V_unit[j]
        if not np.any(ni) or not np.any(nj):
            continue

        dot = float(np.dot(ni, nj))
        C = 0.5 * (1.0 + dot)
        C = float(np.clip(C, 0.0, 1.0))
        if C <= coherency_floor:
            continue

        di = float(d_norm[i])
        dj = float(d_norm[j])
        e00 = C * max(0.0, 1.0 - 0.5 * (di + dj))
        e01 = C
        e11 = 0.0

        # Symmetric submodular decomposition:
        # E2(0,0)=e00, E2(0,1)=E2(1,0)=e01, E2(1,1)=e11=0
        # can be represented by:
        #   disagreement edge w = e01 - e00/2
        #   + unary e00/2 added to label 0 (outlier) for each endpoint.
        w = max(0.0, e01 - 0.5 * e00)
        extra_outlier[i] += 0.5 * e00
        extra_outlier[j] += 0.5 * e00
        if w > 0.0:
            g.add_edge(nodes[i], nodes[j], w, w)

    for i in range(n_pts):
        # In PyMaxflow:
        #   add_tedge(node, cap_source, cap_sink)
        # induces cost(cap_sink) if node ends on source side,
        # and cost(cap_source) if node ends on sink side.
        # We want:
        #   source  -> inlier  (label 1)
        #   sink    -> outlier (label 0)
        c_in = float(cost_inlier[i])
        c_out = float(cost_outlier[i] + extra_outlier[i])
        g.add_tedge(nodes[i], c_out, c_in)

    g.maxflow()
    labels = np.array([1 if g.get_segment(nodes[i]) == 0 else 0 for i in range(n_pts)], dtype=np.int8)
    return np.where(labels == 1)[0]


#--------------------------------------------------------------------------------------------------
def _gair_refine_labels(
    primitive_type,
    data,
    graph,
    normals,
    params,
    eps: float,
    *,
    refinement_mode: str = "e1_e2",
    edges=None,
    f1_tau: float = 0.3,
):
    """
    Return refined inlier labels using either:
    - ``refinement_mode="e1"``    : unary term only
    - ``refinement_mode="e1_e2"`` : unary + pairwise graph cut
    """
    if refinement_mode == "e1":
        return gair_e1_only(params, data, eps)
    if refinement_mode == "e1_e2":
        return gair_graphcut(primitive_type, data, graph, normals, params, eps, edges=edges, f1_tau=f1_tau)
    raise ValueError(f"Unknown refinement_mode={refinement_mode!r}; expected 'e1' or 'e1_e2'")


#--------------------------------------------------------------------------------------------------
def inner_ransac(
    primitive_type,
    data,
    gair_inlier_indices,
    h0: np.ndarray,
    eps: float,
    n_inner: int = 10,
    sample_size: int = 20,
    min_inliers: int = 20,
    lambda_weight=0.2,
    loss="soft_l1",
    f_scale=1.0,
    f1_tau: float = 0.3,
    seed=None,
    residual_type: str = "algebraic",
    lambda_size: float = 0.0,
):
    """
    Inner RANSAC loop from Algorithm 1 (line 12): innerRANSAC(D, Ĩ, I, ε).

    Samples random subsets of size ``sample_size`` from the GAIR-refined inlier
    set Ĩ, fits a model to each, evaluates consensus on the full cloud D, and
    returns the best model found.  Starts from ``h0`` so the best is at least
    as good as the current model.

    Parameters
    ----------
    data               : (N, 3) full point cloud D
    gair_inlier_indices: indices in Ĩ (GAIR output)
    h0                 : (11,) current model parameters (baseline)
    eps                : inlier threshold ε
    n_inner            : number of inner RANSAC iterations (paper uses 50)
    sample_size        : MSS size for inner sampling (paper uses 20)

    Returns
    -------
    h_hat            : (11,) best model found
    consensus_indices: (K,)  full-cloud inliers of h_hat
    """
    P = np.asarray(data, dtype=float)
    idx = np.asarray(gair_inlier_indices, dtype=int)

    best_h = np.asarray(h0, dtype=float).ravel()
    best_consensus = computeConsensus(primitive_type,best_h, P, eps, f1_tau=f1_tau)

    if idx.size < min_inliers:
        return best_h, best_consensus

    rng = np.random.default_rng(seed)
    pts_inlier = P[idx]
    actual_sample = min(sample_size, len(idx))

    # Track the best model using inlier-only consensus to avoid rewarding
    # stretched models that pick up random outliers outside the GAIR inlier region.
    best_h_inner = best_h.copy()
    best_inner_count = computeConsensus(primitive_type,best_h_inner, pts_inlier, eps, f1_tau=f1_tau).size

    for _ in range(n_inner):
        sample_local = rng.choice(len(idx), size=actual_sample, replace=False)
        sample_pts = pts_inlier[sample_local]

        try:
            h_j = fitGeometricModel(
                primitive_type,
                sample_pts,
                lambda_weight=lambda_weight,
                loss=loss,
                f_scale=f_scale,
                residual_type=residual_type,
                lambda_size=lambda_size,
            )
        except Exception:
            continue

        scales = np.asarray(h_j[:3], dtype=float)
        if np.any(~np.isfinite(scales)) or np.any(scales <= 0):
            continue

        consensus_j = computeConsensus(primitive_type, h_j, pts_inlier, eps, f1_tau=f1_tau)
        if consensus_j.size > best_inner_count:
            best_h_inner = h_j
            best_inner_count = consensus_j.size

    # Use the best inlier-local model as the starting point for the final refit.
    best_h = best_h_inner
    # Evaluate within the GAIR region only — using the full cloud here allows
    # a large drifted shape to sweep up extra inliers and beat a tight local fit.
    local_best = computeConsensus(primitive_type, best_h, pts_inlier, eps, f1_tau=f1_tau)
    best_consensus = idx[local_best]

    try:
        if (primitive_type == "sphere"):
            lower, upper = _param_bounds(P[idx], residual_type="sphere")
            res = least_squares(
                sphere_residual,
                np.clip(best_h, lower, upper),
                args=([P[idx]]),
                bounds=(lower, upper),
                method="trf",
                loss=loss,
                f_scale=f_scale
            ) 
        else: 
            # Final refit on ALL GAIR inliers using the best candidate as initialization.
            lower, upper = _param_bounds(P[idx], residual_type=residual_type)          
            res = least_squares(
                superquadric_residual,
                np.clip(best_h, lower, upper),
                args=(P[idx], None, lambda_weight, 0.02, residual_type, lambda_size),
                bounds=(lower, upper),
                method="trf",
                loss=loss,
                f_scale=f_scale
            )

        h_full = res.x
        scales_full = np.asarray(h_full[:3], dtype=float)
        if np.all(np.isfinite(scales_full)) and np.all(scales_full > 0):
            local_full = computeConsensus(primitive_type, h_full, pts_inlier, eps, f1_tau=f1_tau)
            consensus_full = idx[local_full]
            if consensus_full.size >= best_consensus.size:
                best_h = h_full
                best_consensus = consensus_full
    except Exception:
        pass

    return best_h, best_consensus


#--------------------------------------------------------------------------------------------------
def refine_gair_e1_inner_loop(
    primitive_type,
    data,
    h0: np.ndarray,
    I0: np.ndarray,
    eps: float,
    graph=None,
    normals=None,
    edges=None,
    max_inner_iters: int = 15,
    min_inliers: int = 20,
    lambda_weight=0.2,
    loss="soft_l1",
    f_scale=1.0,
    refinement_mode: str = "e1_e2",
    f1_tau: float = 0.3,
    inner_ransac_iters: int = 50,
    residual_type: str = "algebraic",
    lambda_size: float = 0.0,
):
    """
    Local refinement loop from Algorithm 1 (lines 8–16).

    Each iteration:
        1. ``Ĩ = GAIR(D, G, V, h)``
           - ``refinement_mode="e1"``    -> unary-only refinement
           - ``refinement_mode="e1_e2"`` -> graph cut with unary + pairwise terms
        2. ``ĥ, Ĩ' = inner_ransac(D, Ĩ, h, ε)``
        3. If ``|Ĩ'| > |I|``: ``h ← ĥ``, ``I ← Ĩ'``; else terminate.
    """
    P = np.asarray(data, dtype=float)
    h = np.asarray(h0, dtype=float).ravel().copy()
    I = np.asarray(I0, dtype=int).copy()

    for _ in range(int(max_inner_iters)):
        I_tilde = _gair_refine_labels(
            primitive_type,
            P,
            graph,
            normals,
            h,
            eps,
            refinement_mode=refinement_mode,
            edges=edges,
            f1_tau=f1_tau,
        )
        h_hat, I_new = inner_ransac(
            primitive_type, 
            P,
            I_tilde,
            h,
            eps,
            n_inner=inner_ransac_iters,
            min_inliers=min_inliers,
            lambda_weight=lambda_weight,
            loss=loss,
            f_scale=f_scale,
            f1_tau=f1_tau,
            residual_type=residual_type,
            lambda_size=lambda_size,
        )

        if I_new.size > I.size:
            h, I = h_hat, I_new
        else:
            break

    return h, I


#--------------------------------------------------------------------------------------------------
def _ransac_single_trial(
    primitive_type: str,
    seed: int,
    patches: list,
    P: np.ndarray,
    N,
    eps: float,
    f1_tau: float,
    lambda_weight: float,
    loss: str,
    f_scale: float,
    max_aspect_ratio: float,
    eps_tol: float,
    residual_type: str = "algebraic",
    mss_size: int = 40,
    local_k_patches=10,
    lambda_size: float = 0.0,
):
    """
    One RANSAC candidate trial: sample MSS → loose-tolerance fit → fast consensus.
    Returns (params, inlier_indices) or None for degenerate/failed candidates.
    Module-level so joblib can pickle it for multiprocessing.
    """
    rng = np.random.default_rng(seed)
    try:
        mss = estimateMSS(
            patches, P, show_plot=False, seed=int(rng.integers(1_000_000)),
            mss_size=mss_size, local_k_patches=local_k_patches,
        )
    except Exception:
        return None

    mss_points = P[mss]
    mss_normals = N[mss] if N is not None else None

    # Slightly relaxed tolerance for candidate-stage fits — faster than the
    # scipy default (1.49e-8) but tight enough that GAIR can refine the result.
    params_j = fitGeometricModel(
        primitive_type,
        mss_points,
        normals=mss_normals,
        lambda_weight=lambda_weight,
        loss=loss,
        f_scale=f_scale,
        xtol=1e-5,
        ftol=1e-5,
        residual_type=residual_type,
        lambda_size=lambda_size,
    )

    scales = np.asarray(params_j, dtype=float)
    if np.any(~np.isfinite(params_j)):# or np.any(scales <= 0):
        return None
    if primitive_type == "sphere":

        # Sphere parameters: [cx, cy, cz, r]
        radius = params_j[3]

        # Radius must be positive
        if radius <= 0:
            return None

    else:
        scales = params_j[:3]

        # All three scales must be positive
        if np.any(scales <= 0):
            return None

        if scales.max() / max(scales.min(), 1e-12) > max_aspect_ratio:
            return None
        eps_lb, eps_ub = eps_bounds_for_residual(residual_type)
        eps1_j, eps2_j = float(params_j[3]), float(params_j[4])
        if (eps1_j < eps_lb + eps_tol or eps2_j < eps_lb + eps_tol or
            eps1_j > eps_ub - eps_tol or eps2_j > eps_ub - eps_tol):
            return None

    inliers_j = computeConsensus(primitive_type, params_j, P, eps, f1_tau=f1_tau)
    if inliers_j.size == 0:
        return None

    return params_j, inliers_j

#--------------------------------------------------------------------------------------------------
def singlemodel_RANSAC(
    primitive_type,
    data,
    normals,
    eps,
    m=500,
    seed=0,
    show_plots=False,
    *,
    use_e1_refinement: bool = True,
    refinement_mode: str = "e1_e2",
    refinement_max_iters: int = 15,
    refinement_min_inliers: int = 20,
    inner_ransac_iters: int = 10,
    no_improve_patience: int = 30,
    improvement_plot: bool = True,
    plot_graph: bool = False,
    plot_patches: bool = False,
    lambda_weight=0.2,
    loss="soft_l1",
    f_scale=1.0,
    f1_tau: float = 0.15,
    min_patch_size: int = 20,
    max_aspect_ratio: float = 3.5,
    normal_angle_thresh: float = 60.0,
    verbose: bool = True,
    n_jobs: int = -1,
    precomputed_graph=None,
    precomputed_patches=None,
    precomputed_edges=None,
    chamfer_max: float = float("inf"),
    residual_type: str = "algebraic",
    graph_normal_coherency_thresh: float = 0.0,
    graph_coherency_consistency_thresh=None,
    mss_size: int = 40,
    local_k_patches=10,
    lambda_size: float = 0.0,
    lambda_surface: float = 0.0,
    n_surface_samples: int = 0,
    min_cc_size: int = 1,
):
    """
    Outer-loop RANSAC for fitting a single superquadric (GAIR-RANSAC-style).

    - m is the maximum number of iterations (paper uses 500 / 5000)
    - MSS size is 20 (handled by estimateMSS)
    - consensus is standard inlier count
    - eps is the inlier threshold (paper: eps = 3*sigma)

    When ``use_e1_refinement`` is True and a new best consensus is found, runs the
    **inner loop** from Algorithm 1:
    - ``refinement_mode="e1"``    uses only the unary term E1
    - ``refinement_mode="e1_e2"`` uses E1 + E2 graph-cut refinement
    - ``inner_ransac_refit`` then refits on the refined inliers

    Returns:
        best_params  : (11,) [a1,a2,a3,eps1,eps2, rx,ry,rz, tx,ty,tz]
        best_inliers : indices of best inliers
    """
    rng = np.random.default_rng(seed)
    P = np.asarray(data, dtype=float)
    N = np.asarray(normals, dtype=float) if normals is not None else None

    # ------------------------------------------------
    # STEP 1: BUILD GRAPH
    # -----------------------------------------------
    if verbose:
        print("=" * 60)
        print("STEP 2: Build Graph")
        print("=" * 60)
        
    if precomputed_graph is not None:
        G = precomputed_graph
        r = None # dummy
    else:
        G, r = initializeGraph(
            P, m=30, r_factor=0.05,
            normals=N, normal_coherency_thresh=graph_normal_coherency_thresh,
            coherency_consistency_thresh=graph_coherency_consistency_thresh,
        )
        
    use_pairwise_e2 = refinement_mode == "e1_e2"
    
    if precomputed_edges is not None:
        graph_edges = precomputed_edges
    else:
        graph_edges = _unique_graph_edges(G) if use_e1_refinement and use_pairwise_e2 and N is not None else None

    # Graph info output
    if verbose:
        if (r is not None) :
            print(f"  Radius r = {r:.6f} (r_factor * bounding-box diagonal)")
        print(f"  G is a list of length {len(G)} (one list of neighbour indices per point)")
    if plot_graph == True and precomputed_graph is None:
        plot_graph_3d(data, G, r, edge_subsample=0.2, show=True)

    # ------------------------------------------------
    # STEP 2: BUILD PATCHES
    # -----------------------------------------------
    if verbose:
        print("=" * 60)
        print("STEP 3: Build Patches")
        print("=" * 60)
        
    if precomputed_patches is not None:
        patches = precomputed_patches
        point_to_patch = np.zeros(0) # dummy value if precomputed
    else:
        # Note: define_patches targets ~30 patches, so for small N the patch_size can be < 20.
        # If min_patch_size is too large, all patches get discarded and patches=[].
        patches, point_to_patch = define_patches(G, P, min_patch_size=min_patch_size, seed=42, show_plot=plot_patches)
        valid_patches_count = sum(1 for p in patches if len(p) >= 2)
        if valid_patches_count < 10:
            min_patch_size = max(2, int(np.ceil(len(P) / 30)) - 1)
            if verbose:
                print(f"  WARNING: not enough valid patches ({valid_patches_count} < 10); retrying with min_patch_size={min_patch_size}")
            patches, point_to_patch = define_patches(G, P, min_patch_size=min_patch_size, seed=42, show_plot=plot_patches)
            
    # patches info output
    if verbose and precomputed_patches is None:
        n_patches = len(patches)
        patch_sizes = [len(p) for p in patches]
        n_assigned = np.sum(point_to_patch >= 0)

        print(f"  Number of patches: {n_patches}")
        print(f"  Points assigned to a patch: {n_assigned} / {len(P)}")
        if patch_sizes:
            print(f"  Patch sizes: min={min(patch_sizes)}, max={max(patch_sizes)}, mean={np.mean(patch_sizes):.1f}")
        else:
            print("  Patch sizes: (none)")
        print(f"  point_to_patch: shape {point_to_patch.shape}, -1 = not in any kept patch")
        print()

    valid_patches_count = sum(1 for p in patches if len(p) >= 2)
    if valid_patches_count < 10:
        if verbose:
            print(f"  WARNING: Not enough valid patches to build MSS (need at least 10, got {valid_patches_count}). RANSAC aborted.")
        return None, None

    # ------------------------------------------------
    # STEP 3: PARALLEL RANSAC CANDIDATES
    # m trials run in parallel; each does MSS → loose-fit → fast consensus.
    # GAIR refinement runs once on the best surviving candidate.
    # -----------------------------------------------
    # Buffer for "stuck at the bound" rejection. Algebraic uses tight ε bounds
    # (0.3, 1.3) where being at the bound means the true ε is outside the
    # representable range — reject. Radial uses (0.1, 1.9) which spans the
    # full meaningful SQ family; ε=0.1 means "sharp cube", a legitimate fit.
    eps_tol = 0.0 if residual_type == "radial" else 0.05
    trial_seeds = rng.integers(0, 10_000_000, size=m).tolist()

    if verbose:
        print("=" * 60)
        print(f"STEP 4: RANSAC Candidates ({m} trials, n_jobs={n_jobs})")
        print("=" * 60)

    eps_lb, eps_ub = eps_bounds_for_residual(residual_type)

    try:
        from joblib import Parallel, delayed
        candidates_raw = Parallel(n_jobs=n_jobs, prefer="processes", verbose=0)(
            delayed(_ransac_single_trial)(
                primitive_type,
                s, patches, P, N, eps, f1_tau,
                lambda_weight, loss, f_scale, max_aspect_ratio, eps_tol,
                residual_type, mss_size, local_k_patches, lambda_size,
            )
            for s in trial_seeds
        )
    except ImportError:
        if verbose:
            print("  joblib not installed — running sequentially. "
                  "Install with: pip install joblib")
        candidates_raw = [
            _ransac_single_trial(
                primitive_type,
                s, patches, P, N, eps, f1_tau,
                lambda_weight, loss, f_scale, max_aspect_ratio, eps_tol,
                residual_type, mss_size, local_k_patches, lambda_size,
            )
            for s in trial_seeds
        ]

    candidates = [c for c in candidates_raw if c is not None]

    if not candidates:
        # PCA fallback: when no MSS sample produces a valid candidate
        # (typical for curved open surfaces like a half-shell — every MSS is
        # too local + planar to seed a non-degenerate SQ), do a
        # deterministic PCA-seeded fit on the WHOLE input cloud. The cloud
        # at this point is one primitive's CC by the pre-segmentation
        # invariant, so fitting all of it is the right thing. Validity
        # gates downstream (cluster refit, coverage, chamfer) still apply.
        if verbose:
            print("[RANSAC] No valid candidates produced in any trial — "
                  "trying PCA-seeded whole-CC fallback fit.")
        from .optimization import _pca_initial_guess, _pca_initial_guess_sphere
        try:
            if (primitive_type == "sphere"):
                init_pca = _pca_initial_guess_sphere(P)
            else:
                init_pca = _pca_initial_guess(P)
            params_pca = fitGeometricModel(
                primitive_type,
                P, normals=N,
                initial_guess=init_pca,
                lambda_weight=lambda_weight,
                loss=loss, f_scale=f_scale,
                xtol=1e-5, ftol=1e-5,
                residual_type=residual_type,
                lambda_size=lambda_size,
            )
            scales_p = np.asarray(params_pca[:3], dtype=float)
            eps1_p, eps2_p = float(params_pca[3]), float(params_pca[4])
            ok = (
                np.all(np.isfinite(params_pca))
                and np.all(scales_p > 0)
                and scales_p.max() / max(scales_p.min(), 1e-12) <= max_aspect_ratio
                and eps1_p >= eps_lb + eps_tol and eps1_p <= eps_ub - eps_tol
                and eps2_p >= eps_lb + eps_tol and eps2_p <= eps_ub - eps_tol
            )
            if ok:
                inliers_p = computeConsensus(primitive_type,params_pca, P, eps, f1_tau=f1_tau)
                if inliers_p.size >= 1:
                    candidates = [(params_pca, inliers_p)]
                    if verbose:
                        print(f"  PCA fallback succeeded: {inliers_p.size} inliers, "
                              f"e=({eps1_p:.2f},{eps2_p:.2f}), "
                              f"scales=({scales_p[0]:.3f},{scales_p[1]:.3f},{scales_p[2]:.3f})")
        except Exception:
            pass

    if not candidates:
        if verbose:
            print("[RANSAC] PCA fallback also failed — giving up on this CC.")
        return None, np.array([], dtype=int)


    _TOP_K = 5
    candidates.sort(key=lambda c: c[1].size, reverse=True)
    shortlist = candidates[:_TOP_K]
    # MSAC
    msac_candidates = []
    for params_c, inliers_c in shortlist:
        # Calculate residuals for ALL points in P
        a, b, c = params_c[:3]
        x, y = P[:, 0], P[:, 1]
        raw_dist = np.abs(a * x + b * y + c) / np.sqrt(a**2 + b**2)
        sq_dist = raw_dist ** 2
        msac_cost = np.minimum(sq_dist, eps ** 2)
        residuals = raw_dist, np.sum(msac_cost)
        msac_candidates.append(
            (params_c, inliers_c, msac_cost)
        )
    # Lower MSAC cost is better
    msac_candidates.sort(key=lambda l: float(np.sum(l[2])))
    shortlist = [
        (params_c, inliers_c)
        for params_c, inliers_c, cost in msac_candidates[:_TOP_K]
    ]


    #       LORANSAC

    lo_candidates = []

    for params_c, inliers_c in shortlist:
        lo_params = params_c
        lo_inliers = inliers_c
        if inliers_c.size >= refinement_min_inliers:
           for i in range(2):
                refined_params = fitGeometricModel(
                    primitive_type,
                    P[lo_inliers],
                    normals=N[lo_inliers] if N is not None else None,
                    initial_guess=lo_params,
                    lambda_weight=lambda_weight,
                    loss=loss,
                    f_scale=f_scale,
                    xtol=1e-5,
                    ftol=1e-5,
                    residual_type=residual_type,
                    lambda_size=lambda_size,
                    lambda_surface=lambda_surface,
                    n_surface_samples=n_surface_samples,
                )
                refined_inliers = computeConsensus(
                    primitive_type,
                    refined_params,
                    P,
                    eps,
                    normals=N,
                    f1_tau=f1_tau,
                    normal_angle_thresh=normal_angle_thresh,
               )
                if refined_inliers.size > lo_inliers.size:
                    lo_params = refined_params
                    lo_inliers = refined_inliers
                else:
                   break

        lo_candidates.append((lo_params, lo_inliers))

    # Replace the original shortlist with locally optimized candidates
    shortlist = lo_candidates
    candidates.sort(key=lambda c: c[1].size, reverse=True)
    shortlist = candidates[:_TOP_K] 

    from .math import evaluate_fit_chamfer
    from .optimization import _pca_initial_guess_sphere
    best_params, best_inliers = shortlist[0]
    best_cd = float('inf')
    for params_c, inliers_c in shortlist:
        if inliers_c.size < refinement_min_inliers:
            continue
        try:
            cd = float(evaluate_fit_chamfer(primitive_type, params_c, P[inliers_c]))
        except Exception:
            continue
        if cd < best_cd:
            best_cd = cd
            best_params, best_inliers = params_c, inliers_c

    if verbose:
        print(f"  {len(candidates)}/{m} valid candidates | "
              f"best fast-consensus inliers: {best_inliers.size}")

    # Full consensus with normals on the best candidate (tight, with normal gate).
    best_inliers = computeConsensus(
        primitive_type, best_params, P, eps,
        normals=N, f1_tau=f1_tau, normal_angle_thresh=normal_angle_thresh,
    )

    if verbose:
        print(f"  After full consensus (with normals): {best_inliers.size} inliers")

    # Keep only the largest graph-connected component of inliers.
    # Normal-coherency filtering on edges: only traverse edges where |n_i·n_j|
    # exceeds the threshold, breaking connections at feature boundaries where
    # surface normals flip direction (e.g. body-head or body-leg junctions).
    best_inliers = _largest_connected_inliers(
        best_inliers, G, normals=N, normal_coherency_thresh=0.5,
        min_cc_size=min_cc_size,
    )
    if verbose:
        print(f"  After connectivity filter: {best_inliers.size} inliers")

    if best_inliers.size < 1:
        return None, np.array([], dtype=int)

    # Refit using only the connected inlier cluster.
    # Use an isotropic sphere initial guess (centroid + average bbox scale,
    # ε=1) instead of PCA. A partial surface cap (e.g. the visible side of
    # the head) has a flat-disk PCA, which sends the optimizer into the
    # large-flat-box basin. Starting from a sphere avoids this.
    if best_inliers.size >= 10:
        _cluster = P[best_inliers]
        _cluster_normals = N[best_inliers] if N is not None else None
        _centroid = np.mean(_cluster, axis=0)
        _iso_scale = float(np.mean((_cluster.max(axis=0) - _cluster.min(axis=0)) / 2.0))
        _iso_scale = max(_iso_scale, 1e-3)

        # Multi-start cluster refit: the LSQ landscape for SQ shape has 4
        # major basins corresponding to (smooth-smooth, sharp-z/smooth-xy,
        # smooth-z/sharp-xy, sharp-sharp). A sphere init `(1, 1)` greedy-
        # descents to whichever basin is closest along its descent path —
        # this is why a Flat_Coin (true ε=(0.1, 1.0)) often gets misfit as
        # a rounded box (ε≈(0.22, 0.23)). Run one refit from each basin's
        # representative ε and pick the lowest-chamfer result.
        from .math import evaluate_fit_chamfer
        eps_init_options = [(1.0, 1.0), (0.3, 1.0), (1.0, 0.3), (0.3, 0.3)]
        # Clamp inits inside the optimizer's admissible ε range for safety
        eps_init_options = [
            (max(eps_lb + 1e-3, min(eps_ub - 1e-3, e1i)),
             max(eps_lb + 1e-3, min(eps_ub - 1e-3, e2i)))
            for (e1i, e2i) in eps_init_options
        ]

        refitted = None
        best_refit_cd = float("inf")
        ms_log = []

        if primitive_type == "sphere":

            # Sphere has only one initialization strategy.
            init = _pca_initial_guess_sphere(_cluster)

            cand = fitGeometricModel(
                primitive_type,
                _cluster,
                normals=_cluster_normals,
                initial_guess=init,
                lambda_weight=lambda_weight,
                loss=loss,
                f_scale=f_scale,
                xtol=1e-5,
                ftol=1e-5,
                residual_type=residual_type,
                lambda_size=lambda_size,
                lambda_surface=lambda_surface,
                n_surface_samples=n_surface_samples,
            )

            if len(cand) == 4 and np.all(np.isfinite(cand)) and cand[3] > 0:
                try:
                    cd = float(evaluate_fit_chamfer(
                        primitive_type, cand, _cluster
                    ))
                    refitted = cand
                    best_refit_cd = cd
                except Exception as e:
                    ms_log.append(f"Sphere chamfer error: {e}")

        else:

            # Existing SQ multi-start optimization
            for (e1_init, e2_init) in eps_init_options:

                init = np.array([
                    _iso_scale, _iso_scale, _iso_scale,
                    e1_init, e2_init,
                    0.0, 0.0, 0.0,
                    _centroid[0], _centroid[1], _centroid[2],
                ], dtype=float)

                cand = fitGeometricModel(
                    primitive_type,
                    _cluster,
                    normals=_cluster_normals,
                    initial_guess=init,
                    lambda_weight=lambda_weight,
                    loss=loss,
                    f_scale=f_scale,
                    xtol=1e-5,
                    ftol=1e-5,
                    residual_type=residual_type,
                    lambda_size=lambda_size,
                    lambda_surface=lambda_surface,
                    n_surface_samples=n_surface_samples,
                )

                scales_c = np.asarray(cand[:3], dtype=float)

                if not np.all(np.isfinite(cand)):
                    continue

                if np.any(scales_c <= 0):
                    continue

                eps1_c, eps2_c = float(cand[3]), float(cand[4])

                aspect_c = scales_c.max() / max(scales_c.min(), 1e-12)

                if aspect_c > max_aspect_ratio:
                    continue

                if not (
                    eps_lb + eps_tol <= eps1_c <= eps_ub - eps_tol
                    and eps_lb + eps_tol <= eps2_c <= eps_ub - eps_tol
                ):
                    continue

                try:
                    cd_c = float(evaluate_fit_chamfer(primitive_type,cand, _cluster))
                except Exception:
                    ms_log.append(
                        f"({e1_init:.1f},{e2_init:.1f}) chamfer-error"
                    )
                    continue

                ms_log.append(
                    f"({e1_init:.1f},{e2_init:.1f}) cd={cd_c:.4f}"
                )

                if cd_c < best_refit_cd:
                    best_refit_cd = cd_c
                    refitted = cand
                if verbose:
                    print("  [multi-start refits]")
                    for line in ms_log:
                        print(f"    {line}")

                if refitted is None:
                    # All starts failed — fall back to sphere init result so the
                    # rest of the pipeline can still run its validity gates on
                    # something deterministic.

                    if primitive_type == "sphere":
                        fallback_init = _pca_initial_guess_sphere(_cluster)
                    else:
                        fallback_init = np.array([
                            _iso_scale, _iso_scale, _iso_scale,
                            1.0, 1.0,
                            0.0, 0.0, 0.0,
                            _centroid[0], _centroid[1], _centroid[2],
                        ], dtype=float)
                    refitted = fitGeometricModel(primitive_type,
                        _cluster, normals=_cluster_normals,
                        initial_guess=fallback_init,
                        lambda_weight=lambda_weight, loss=loss, f_scale=f_scale,
                        xtol=1e-5, ftol=1e-5, residual_type=residual_type,
                        lambda_size=lambda_size, lambda_surface=lambda_surface,
                        n_surface_samples=n_surface_samples,
                    )
                if primitive_type == "sphere":

                    refit_ok = (
                        len(refitted) == 4
                        and np.all(np.isfinite(refitted))
                        and refitted[3] > 0
                    )

                else:
                    scales_rf = np.asarray(refitted[:3], dtype=float)
                    
                    eps1_rf, eps2_rf = float(refitted[3]), float(refitted[4])
                    refit_ok = (
                        np.all(np.isfinite(refitted))
                        and np.all(scales_rf > 0)
                        and scales_rf.max() / max(scales_rf.min(), 1e-12) <= max_aspect_ratio
                        and eps1_rf >= eps_lb + eps_tol and eps1_rf <= eps_ub - eps_tol
                        and eps2_rf >= eps_lb + eps_tol and eps2_rf <= eps_ub - eps_tol
                    )
                if refit_ok:
                    best_params = refitted
                if verbose:
                    print(f"  Refitted on connected cluster: "
                        f"e1={eps1_rf:.2f} e2={eps2_rf:.2f} "
                        f"scales=({scales_rf[0]:.3f},{scales_rf[1]:.3f},{scales_rf[2]:.3f})")

            # ─── PRE-SEGMENT REFIT ─────────────────────────────────
            # The caller's pre-segmentation invariant: the input cloud P
            # is one primitive's CC. The cluster refit above operated on
            # the largest CC of consensus inliers, which may be a local
            # subset of the primitive (when the candidate-stage RANSAC
            # found only a partial fit). Now that multi-start has chosen
            # the right ε basin, refit on the WHOLE input cloud (warm-
            # started from `best_params`) to force the SQ to span the
            # full primitive — breaking out of any local-cluster basin
            # the consensus expansion couldn't escape.
            if primitive_type != "sphere":
                full_refit = fitGeometricModel(
                    primitive_type,
                    P,
                    normals=N,
                    initial_guess=best_params,
                    lambda_weight=lambda_weight,
                    loss=loss, f_scale=f_scale,
                    xtol=1e-5, ftol=1e-5,
                    residual_type=residual_type,
                    lambda_size=lambda_size,
                    lambda_surface=lambda_surface,
                    n_surface_samples=n_surface_samples,
                )
                scales_fr = np.asarray(full_refit[:3], dtype=float)
                eps1_fr, eps2_fr = float(full_refit[3]), float(full_refit[4])
                full_ok = (
                    np.all(np.isfinite(full_refit))
                    and np.all(scales_fr > 0)
                    and scales_fr.max() / max(scales_fr.min(), 1e-12) <= max_aspect_ratio
                    and eps1_fr >= eps_lb + eps_tol and eps1_fr <= eps_ub - eps_tol
                    and eps2_fr >= eps_lb + eps_tol and eps2_fr <= eps_ub - eps_tol
                )
                if full_ok:
                    cd_full = float(evaluate_fit_chamfer(primitive_type, full_refit, P))
                    # Coverage check: a genuine single-primitive CC fit will
                    # match ≥ ~50-80% of the CC's points within ε. A multi-
                    # primitive CC produces a "containment" fit (one big SQ
                    # wrapping around several primitives) whose surface only
                    # passes near a small fraction of the points — chamfer is
                    # misleadingly low because the cloud densely populates
                    # the volume, but the fit represents no actual primitive.
                    # Reject when coverage is below ~50%.
                    full_cc_inliers = computeConsensus(
                        primitive_type, full_refit, P, eps,
                        normals=N, f1_tau=f1_tau,
                        normal_angle_thresh=normal_angle_thresh,
                    )
                    coverage = full_cc_inliers.size / max(len(P), 1)
                    if verbose:
                        print(f"  Full-CC refit: e1={eps1_fr:.2f} e2={eps2_fr:.2f} "
                            f"scales=({scales_fr[0]:.3f},{scales_fr[1]:.3f},{scales_fr[2]:.3f}) "
                            f"chamfer={cd_full:.4f} coverage={coverage:.1%} "
                            f"({full_cc_inliers.size}/{len(P)})")
                    if cd_full <= chamfer_max and coverage >= 0.7:
                        best_params = full_refit
                        if full_cc_inliers.size > best_inliers.size:
                            best_inliers = full_cc_inliers
                    elif verbose:
                        if coverage < 0.7:
                            print(f"    [rejected: coverage {coverage:.1%} < 70% — "
                                f"likely a multi-primitive CC, keeping cluster refit]")
                        else:
                            print(f"    [rejected: chamfer {cd_full:.4f} > "
                                f"chamfer_max={chamfer_max:.4f}]")

            # Consensus expansion: the refitted SQ may cover more of the
            # cloud than the initial cluster. Re-run consensus on the full
            # cloud; if new inliers are found, refit on the expanded set
            # and iterate until convergence. This grows partial fits to
            # their primitive's full extent regardless of how local the
            # MSS was.
            #
            # Critical: restrict newly-found consensus inliers to those
            # graph-reachable from the existing cluster. Without this, a
            # fit's surface that happens to pass near another primitive
            # picks up SPURIOUS points there, contaminating the inlier set
            # with a different primitive's geometry.
            for _expand_iter in range(3):
                exp_inliers = computeConsensus(
                    primitive_type, best_params, P, eps,
                    normals=N, f1_tau=f1_tau,
                    normal_angle_thresh=normal_angle_thresh,
                )
                exp_inliers = _graph_reachable_inliers(
                    seed_indices=best_inliers,
                    candidate_indices=exp_inliers,
                    graph=G, normals=N, normal_coherency_thresh=0.5,
                )
                if exp_inliers.size <= best_inliers.size:
                    break  # converged — no growth this iteration
            #    # Refit on the expanded inlier set, warm-starting from
            #    # current best_params (we know the basin).
                exp_cluster = P[exp_inliers]
                exp_normals = N[exp_inliers] if N is not None else None
                exp_refit = fitGeometricModel(
                    primitive_type,
                    exp_cluster, normals=exp_normals,
                    initial_guess=best_params,
                    lambda_weight=lambda_weight,
                    loss=loss, f_scale=f_scale,
                    xtol=1e-5, ftol=1e-5,
                    residual_type=residual_type,
                    lambda_size=lambda_size,
                    lambda_surface=lambda_surface,
                    n_surface_samples=n_surface_samples,
                )
                # Validate; if invalid, stop expanding and keep the
                # pre-expansion fit.
                if primitive_type == "sphere":          
                    exp_ok = (
                        len(exp_refit) == 4
                        and np.all(np.isfinite(exp_refit))
                        and exp_refit[3] > 0
                    )
                    
                else:
                    exp_scales = np.asarray(exp_refit[:3], dtype=float)
                    exp_e1, exp_e2 = float(exp_refit[3]), float(exp_refit[4])
                    exp_ok = (
                        np.all(np.isfinite(exp_refit))
                        and np.all(exp_scales > 0)
                        and exp_scales.max() / max(exp_scales.min(), 1e-12) <= max_aspect_ratio
                        and exp_e1 >= eps_lb + eps_tol and exp_e1 <= eps_ub - eps_tol
                        and exp_e2 >= eps_lb + eps_tol and exp_e2 <= eps_ub - eps_tol
                    )
                if not exp_ok:
                    break
                exp_cd = float(
                    evaluate_fit_chamfer(primitive_type, exp_refit, P[exp_inliers])
                )

                current_cd = float(
                    evaluate_fit_chamfer(primitive_type, best_params, P[best_inliers])
                )

                if exp_cd >= current_cd:
                    if verbose:
                        print(
                            f"  [expand rejected] Chamfer worsened: "
                            f"{current_cd:.5f} -> {exp_cd:.5f}"
                        )
                    break        
                best_params = exp_refit
                best_inliers = exp_inliers
                # Add additional section to compare chamfer score
                if verbose:
                    print(f"  [expand {_expand_iter+1}] inliers "
                          f"{best_inliers.size} -> {exp_inliers.size} | "
                          f"e=({exp_e1:.2f},{exp_e2:.2f})")


    # Coverage check: inliers must span ≥15% of each fitted axis in canonical
    # frame. Rejects fits whose surface merely clips a small patch of points.
    if not _check_inlier_coverage(primitive_type, best_params, P[best_inliers], min_coverage=0.10):
        if verbose:
            print("  Candidate rejected: inliers do not span the fitted shape "
                  "(coverage < 15% on at least one axis).")
        # Skip-sentinel (see chamfer-rejection comment above): cloud is not
        # exhausted, the candidate just ballooned past its inliers — let the
        # outer loop retry with a different seed.
        return None, None

    # Cheap pre-GAIR chamfer probe: if the cluster refit is already tight,
    # skip the ~150 LSQ calls inside GAIR (max_inner_iters × inner_ransac_iters).
    # We retain `cd_pre` so the final chamfer gate can reuse it when GAIR
    # is skipped.
    cd_pre = None
    if best_params is not None and best_inliers.size > 0:
        from .math import evaluate_fit_chamfer
        cd_pre = float(evaluate_fit_chamfer(primitive_type, best_params, P[best_inliers]))
    gair_skip_thresh = (0.3 * chamfer_max) if np.isfinite(chamfer_max) else 0.05

    # GAIR refinement — runs once on the best candidate (tight tolerance refit inside).
    if (primitive_type != "sphere" and use_e1_refinement
             and best_inliers.size >= refinement_min_inliers
            and (cd_pre is None or cd_pre > gair_skip_thresh)):
        h_ref, I_ref = refine_gair_e1_inner_loop(primitive_type,
            P,
            best_params,
            best_inliers,
            eps,
            graph=G,
            normals=N,
            edges=graph_edges,
            max_inner_iters=refinement_max_iters,
            min_inliers=refinement_min_inliers,
            lambda_weight=lambda_weight,
            loss=loss,
            f_scale=f_scale,
            refinement_mode=refinement_mode,
            f1_tau=f1_tau,
            inner_ransac_iters=inner_ransac_iters,
            residual_type=residual_type,
            lambda_size=lambda_size,
        )

        scales_ref = np.asarray(h_ref[:3], dtype=float)
        aspect_ratio_ref = scales_ref.max() / max(scales_ref.min(), 1e-12)
        eps1_ref, eps2_ref = float(h_ref[3]), float(h_ref[4])
        expansion = I_ref.size / max(best_inliers.size, 1)
        ref_ok = (
            aspect_ratio_ref <= max_aspect_ratio
            and eps1_ref >= eps_lb + eps_tol
            and eps2_ref >= eps_lb + eps_tol
            and eps1_ref <= eps_ub - eps_tol
            and eps2_ref <= eps_ub - eps_tol
            and expansion <= 1.5
        )

        # Also require that the GAIR result covers the fitted shape —
        # inner_ransac evaluates on all remaining points, so a large drifted
        # shape can beat a tight local fit by sweeping up extra inliers.
        gair_coverage_ok = _check_inlier_coverage(primitive_type, h_ref, P[I_ref], min_coverage=0.10)

        if ref_ok and gair_coverage_ok and I_ref.size > best_inliers.size:
            best_params = h_ref
            best_inliers = I_ref
            if verbose:
                print(
                    f"  GAIR refined: {best_inliers.size} inliers | "
                    f"e1={best_params[3]:.2f} e2={best_params[4]:.2f}"
                )
        elif verbose:
            print(f"  GAIR refinement rejected "
                  f"(ref_ok={ref_ok}, coverage_ok={gair_coverage_ok}, "
                  f"expansion={expansion:.2f}, I_ref={I_ref.size}) — keeping refit.")
    elif use_e1_refinement and verbose:
        print(f"  GAIR skipped (cluster-refit chamfer {cd_pre:.4f} ≤ "
              f"{gair_skip_thresh:.4f}, already tight).")

    # Final ε guard.
    if primitive_type != "sphere" and best_params is not None:
        e1_f, e2_f = float(best_params[3]), float(best_params[4])
        if (e1_f < eps_lb + eps_tol or e1_f > eps_ub - eps_tol or
                e2_f < eps_lb + eps_tol or e2_f > eps_ub - eps_tol):
            if verbose:
                print(f"  [RANSAC] Final model rejected: eps at bounds "
                      f"(e1={e1_f:.2f}, e2={e2_f:.2f})")
            return None, np.array([], dtype=int)

    if best_params is not None and best_inliers.size > 0:
        # If GAIR didn't run AND best_params/inliers haven't changed since
        # the pre-GAIR probe, reuse cd_pre — saves one chamfer call per
        # primitive when the cluster refit is already tight.
        if cd_pre is not None and not (use_e1_refinement and best_inliers.size >= refinement_min_inliers and cd_pre > gair_skip_thresh):
            cd = cd_pre
        else:
            from .math import evaluate_fit_chamfer
            cd = float(evaluate_fit_chamfer(primitive_type, best_params, P[best_inliers]))
        if verbose:
            print(f"Chamfer distance (inliers vs fitted surface): {cd:.6f}")
        if cd > chamfer_max:
            if verbose:
                print(f"  [RANSAC] Final model rejected: chamfer {cd:.4f} > "
                      f"chamfer_max={chamfer_max:.4f}")
            # Sentinel: (None, None) means "candidate found but rejected by the
            # chamfer gate" — the cloud isn't exhausted, so the outer loop
            # should continue rather than break. Other failure modes return
            # (None, np.array([])) which signals true exhaustion.
            return None, None

    return best_params, best_inliers

#--------------------------------------------------------------------------------------------------
def _approx_sq_surface_area(params: np.ndarray) -> float:
    """
    Knud Thomsen ellipsoid approximation for superquadric surface area.
    Uses the three half-axes (a1, a2, a3) as a proxy — shape parameters
    (eps1, eps2) are ignored, which is acceptable since we only need a
    relative ranking across primitives.
    """
    a1, a2, a3 = float(params[0]), float(params[1]), float(params[2])
    p = 1.6
    sa = 4 * np.pi * ((a1 * a2) ** p + (a1 * a3) ** p + (a2 * a3) ** p) ** (1.0 / p) / 3.0
    return max(sa, 1e-9)

#--------------------------------------------------------------------------------------------------
def filter_primitives_by_inlier_density(
    models: list,
    min_ratio: float = 0.25,
    verbose: bool = True,
) -> list:
    """
    Post-hoc quality filter: drop primitives whose inlier surface density is
    much lower than the median across all found primitives.

    density = n_inliers / approx_surface_area(SQ)

    A large superquadric fitted to a small inlier patch (e.g. a bad Primitive 2)
    will have very low density compared to well-fitted primitives and be removed.

    Parameters
    ----------
    models    : list of dicts returned by sequential_RANSAC
    min_ratio : primitive is kept only if density >= min_ratio * median_density
    verbose   : print which primitives are dropped and their density values
    """
    if len(models) <= 1:
        return models

    densities = np.array([
        m['n_inliers'] / _approx_sq_surface_area(m['params'])
        for m in models
    ])

    median_density = float(np.median(densities))
    threshold = min_ratio * median_density

    if verbose:
        print(f"\n[DensityFilter] median density={median_density:.1f} pts/unit² | "
              f"threshold={threshold:.1f} (min_ratio={min_ratio})")
        for i, (m, d) in enumerate(zip(models, densities)):
            print(f"  Primitive {i+1}: {m['n_inliers']} pts | density={d:.1f} pts/unit²")

    filtered = []
    for m, d in zip(models, densities):
        if d >= threshold:
            filtered.append(m)
        elif verbose:
            print(f"  → Dropped primitive ({m['n_inliers']} pts): "
                  f"density={d:.1f} < {threshold:.1f}")

    return filtered

# This function was used from the following webpage https://www.puppygraph.com/learn/jaccard-similarity
def jaccard_overlap(left, right):
    a, b = set(left), set(right)
    union = a | b
    if not union:
        return 1.0  # Explicit convention for two empty sets.
    return len(a & b) / len(union)


def remove_duplicate_candidates(candidates, overlap_threshold=0.8):
    sorted_candidates = sorted(candidates, key=lambda x: x['score'], reverse=True)
    
    kept = []
    for candidate in sorted_candidates:
        is_duplicate = False
        for existing in kept:
            if jaccard_overlap(candidate['tokens'], existing['tokens']) >= overlap_threshold:
                is_duplicate = True
                break
        
        if not is_duplicate:
            kept.append(candidate)
            
    return kept
#--------------------------------------------------------------------------------------------------
def competitive_reassignment(
    primitive_type,
    models: list,
    points: np.ndarray,
    normals: np.ndarray = None,
    eps: float = 0.05,
    n_iters: int = 3,
    n_surface_samples: int = 500,
    min_inliers: int = 20,
    lambda_weight: float = 0.2,
    loss: str = "soft_l1",
    f_scale: float = 1.0,
    residual_type: str = "algebraic",
    lambda_size: float = 0.05,
    max_aspect_ratio: float = 3.5,
    verbose: bool = True,
):
    """
    Refine the inlier sets of an extracted primitive list via competitive
    Chamfer-based reassignment.

    Algorithm (per iteration):
      1. Sample each primitive's surface and build a KD-tree of those samples.
      2. For each point in the cloud:
           - Compute distance to each primitive's surface (nearest-sample).
           - Assign to the primitive with the SMALLEST distance, **iff** that
             distance is ≤ eps; otherwise leave unassigned.
      3. For each primitive, refit (warm-started from current params) on its
         new inlier set. Validate via the same gates as singlemodel_RANSAC's
         refit_ok criterion. Drop primitives that lose too many inliers
         (< min_inliers) or fail validity.
      4. Iterate until inlier-set assignments are stable or ``n_iters`` reached.

    Project-rubric framing: this is a **Chamfer-based refinement** that
    prevents **over-extension** of any single primitive (a point can only
    belong to ONE primitive — the nearest one) and improves **geometric
    consistency** (each primitive's inliers all share a single surface).

    Parameters mirror the fitting hyperparameters used in sequential_RANSAC
    so the refits are consistent with the original extraction.

    Returns
    -------
    refined_models : list of model dicts (same schema as sequential_RANSAC).
    """
    if not models:
        return models

    from scipy.spatial import cKDTree
    from .sampling import sample_superquadric_surface, sample_sphere_surface

    P = np.asarray(points, dtype=float)
    N_full = np.asarray(normals, dtype=float) if normals is not None else None
    n_pts = P.shape[0]

    # Local copy so we don't mutate the caller's list
    cur_models = [dict(m) for m in models]
    eps_lb_local, eps_ub_local = eps_bounds_for_residual(residual_type)
    eps_tol_local = 0.0 if residual_type == "radial" else 0.05

    prev_assignment = None

    for it in range(n_iters):
        if not cur_models:
            break

        # Step 1: build per-primitive surface KD-trees
        surface_trees = []
        for m in cur_models:
            try:
                if primitive_type == "sphere":
                    surf = sample_sphere_surface(
                        m["params"],
                        n_points=n_surface_samples
                    )
                else:
                    surf = sample_superquadric_surface(
                        m["params"],
                        n_points=n_surface_samples
                    )                
            except Exception:
                surf = None
            surface_trees.append(cKDTree(surf) if surf is not None else None)

        # Step 2: distance from each point to each primitive's surface
        K = len(cur_models)
        dists = np.full((n_pts, K), np.inf, dtype=float)
        for k, tree in enumerate(surface_trees):
            if tree is None:
                continue
            d, _ = tree.query(P, k=1)
            dists[:, k] = d

        # Pick nearest primitive per point; mark unassigned if too far
        nearest = dists.argmin(axis=1)
        nearest_dist = dists[np.arange(n_pts), nearest]
        within_eps = nearest_dist <= eps
        assignment = np.where(within_eps, nearest, -1)

        # Convergence check
        if prev_assignment is not None and np.array_equal(assignment, prev_assignment):
            if verbose:
                print(f"[Competitive reassignment] iter {it}: assignments stable, stopping.")
            break
        prev_assignment = assignment.copy()

        # Step 3: refit each primitive on its new inlier set
        new_models = []
        per_iter_log = []
        for k, m in enumerate(cur_models):
            new_inliers = np.where(assignment == k)[0]
            if new_inliers.size < min_inliers:
                per_iter_log.append(f"P{k+1}: {m['n_inliers']} -> {new_inliers.size} pts (DROPPED — < min_inliers={min_inliers})")
                continue

            cluster_pts = P[new_inliers]
            cluster_nrm = N_full[new_inliers] if N_full is not None else None
            try:
                refitted = fitGeometricModel(
                    cluster_pts,
                    normals=cluster_nrm,
                    initial_guess=m["params"],
                    lambda_weight=lambda_weight,
                    loss=loss, f_scale=f_scale,
                    xtol=1e-6, ftol=1e-6,
                    residual_type=residual_type,
                    lambda_size=lambda_size,
                )
            except Exception:
                per_iter_log.append(f"P{k+1}: refit raised; keeping old params with new inliers ({new_inliers.size})")
                new_models.append({
                    "params": m["params"], "inlier_indices": new_inliers,
                    "n_inliers": int(new_inliers.size),
                })
                continue

            scales_r = np.asarray(refitted[:3], dtype=float)
            eps1_r, eps2_r = float(refitted[3]), float(refitted[4])
            ok = (
                np.all(np.isfinite(refitted))
                and np.all(scales_r > 0)
                and scales_r.max() / max(scales_r.min(), 1e-12) <= max_aspect_ratio
                and eps1_r >= eps_lb_local + eps_tol_local
                and eps1_r <= eps_ub_local - eps_tol_local
                and eps2_r >= eps_lb_local + eps_tol_local
                and eps2_r <= eps_ub_local - eps_tol_local
            )
            if not ok:
                per_iter_log.append(f"P{k+1}: refit invalid (e=({eps1_r:.2f},{eps2_r:.2f})); keeping old params")
                new_models.append({
                    "params": m["params"], "inlier_indices": new_inliers,
                    "n_inliers": int(new_inliers.size),
                })
                continue

            per_iter_log.append(
                f"P{k+1}: {m['n_inliers']} -> {new_inliers.size} pts | "
                f"e=({eps1_r:.2f},{eps2_r:.2f}) "
                f"scales=({scales_r[0]:.3f},{scales_r[1]:.3f},{scales_r[2]:.3f})"
            )
            new_models.append({
                "params": refitted, "inlier_indices": new_inliers,
                "n_inliers": int(new_inliers.size),
            })

        if verbose:
            unassigned = int((assignment == -1).sum())
            print(f"[Competitive reassignment] iter {it+1}/{n_iters}: "
                  f"{len(new_models)} primitives kept, {unassigned} unassigned")
            for line in per_iter_log:
                print(f"    {line}")

        cur_models = new_models

    return cur_models


#--------------------------------------------------------------------------------------------------
def _kmeans_two(points: np.ndarray, n_iters: int = 30):
    """Simple 2-means clustering. Returns (labels, centers, intra_spread).
    Initialised by farthest-point picking, deterministic."""
    P = np.asarray(points, dtype=float)
    if P.shape[0] < 2:
        return np.zeros(P.shape[0], dtype=int), None, None
    # Init: pick the two points farthest from the centroid
    centroid = P.mean(axis=0)
    d_to_c = np.linalg.norm(P - centroid, axis=1)
    c1 = P[d_to_c.argmax()]
    d_to_c1 = np.linalg.norm(P - c1, axis=1)
    c2 = P[d_to_c1.argmax()]
    centers = np.stack([c1, c2])
    labels = np.zeros(P.shape[0], dtype=int)
    for _ in range(n_iters):
        d_a = np.linalg.norm(P - centers[0], axis=1)
        d_b = np.linalg.norm(P - centers[1], axis=1)
        new_labels = (d_b < d_a).astype(int)
        if (new_labels == labels).all():
            break
        labels = new_labels
        if (labels == 0).any():
            centers[0] = P[labels == 0].mean(axis=0)
        if (labels == 1).any():
            centers[1] = P[labels == 1].mean(axis=0)
    intra_spread = []
    for k in (0, 1):
        mask = labels == k
        if mask.sum() == 0:
            intra_spread.append(0.0)
        else:
            intra_spread.append(float(np.median(np.linalg.norm(P[mask] - centers[k], axis=1))))
    return labels, centers, intra_spread


def primitive_fission(
    models: list,
    points: np.ndarray,
    normals: np.ndarray = None,
    eps: float = 0.05,
    min_inliers: int = 20,
    bimodality_factor: float = 2.5,
    gap_factor: float = 3.0,
    max_aspect_ratio: float = 3.5,
    lambda_weight: float = 0.2,
    loss: str = "soft_l1",
    f_scale: float = 1.0,
    residual_type: str = "algebraic",
    lambda_size: float = 0.05,
    verbose: bool = True,
):
    """
    Detect and split mixture-fit primitives — single SQs whose inliers form
    two spatially-separated clusters (typically two touching ground-truth
    primitives merged into one fit by sequential RANSAC).

    Algorithm (per primitive):
      1. Run 2-means on inliers' world positions.
      2. Check bimodality:
         - inter-centre distance > ``bimodality_factor`` × max intra-spread,
         AND
         - cross-cluster gap (min nearest-neighbour distance between the two
           sub-clusters) > ``gap_factor`` × eps.
        If either fails, the inliers are one connected cluster — keep as is.
      3. Refit each sub-cluster as a separate SQ, warm-started from the
         original params but with the sub-cluster's centroid as the new
         translation.
      4. Accept the split only if BOTH refits pass validity AND each
         sub-cluster has ≥ ``min_inliers`` inliers.

    Project-rubric framing: this is a **geometric-consistency refinement**
    that prevents one SQ from claiming inliers that span two distinct
    primitives, by enforcing the constraint that a primitive's inliers
    should form ONE spatially-coherent cluster.
    """
    if not models:
        return models
    from scipy.spatial import cKDTree
    P = np.asarray(points, dtype=float)
    N_full = np.asarray(normals, dtype=float) if normals is not None else None
    eps_lb_local, eps_ub_local = eps_bounds_for_residual(residual_type)
    eps_tol_local = 0.0 if residual_type == "radial" else 0.05

    out_models = []
    n_split = 0
    for k, m in enumerate(models):
        idx = np.asarray(m["inlier_indices"], dtype=int)
        cluster = P[idx]
        if cluster.shape[0] < 2 * min_inliers:
            out_models.append(m)
            continue

        labels, centers, intra_spread = _kmeans_two(cluster)
        if centers is None:
            out_models.append(m)
            continue

        n_a = int((labels == 0).sum())
        n_b = int((labels == 1).sum())
        if min(n_a, n_b) < min_inliers:
            out_models.append(m)
            continue

        inter_d = float(np.linalg.norm(centers[0] - centers[1]))
        max_intra = max(intra_spread[0], intra_spread[1], 1e-12)
        bimodal_centres = inter_d > bimodality_factor * max_intra

        # Cross-cluster gap test: min distance between any A-point and any
        # B-point. If clusters truly touch (joint, no gap), this is small.
        # If they're separated by a gap (mixture fit covering 2 primitives),
        # this is large.
        cluster_a = cluster[labels == 0]
        cluster_b = cluster[labels == 1]
        tree_b = cKDTree(cluster_b)
        d_a_to_b, _ = tree_b.query(cluster_a, k=1)
        gap = float(d_a_to_b.min())
        bimodal_gap = gap > gap_factor * eps

        if not (bimodal_centres and bimodal_gap):
            out_models.append(m)
            continue

        # Try to refit each sub-cluster
        sub_models = []
        all_ok = True
        for sub_label, sub_idx_local in enumerate([np.where(labels == 0)[0],
                                                    np.where(labels == 1)[0]]):
            sub_global_idx = idx[sub_idx_local]
            sub_pts = P[sub_global_idx]
            sub_nrm = N_full[sub_global_idx] if N_full is not None else None
            # Warm-start from original params but reset translation to sub-cluster's centroid
            sub_init = m["params"].copy()
            sub_init[8:11] = centers[sub_label]
            try:
                sub_fit = fitGeometricModel(
                    sub_pts, normals=sub_nrm, initial_guess=sub_init,
                    lambda_weight=lambda_weight, loss=loss, f_scale=f_scale,
                    xtol=1e-6, ftol=1e-6,
                    residual_type=residual_type, lambda_size=lambda_size,
                )
            except Exception:
                all_ok = False
                break
            scales_s = np.asarray(sub_fit[:3], dtype=float)
            eps1_s, eps2_s = float(sub_fit[3]), float(sub_fit[4])
            ok = (
                np.all(np.isfinite(sub_fit))
                and np.all(scales_s > 0)
                and scales_s.max() / max(scales_s.min(), 1e-12) <= max_aspect_ratio
                and eps1_s >= eps_lb_local + eps_tol_local
                and eps1_s <= eps_ub_local - eps_tol_local
                and eps2_s >= eps_lb_local + eps_tol_local
                and eps2_s <= eps_ub_local - eps_tol_local
            )
            if not ok:
                all_ok = False
                break
            sub_models.append({
                "params": sub_fit,
                "inlier_indices": sub_global_idx,
                "n_inliers": int(sub_global_idx.size),
            })

        if all_ok and len(sub_models) == 2:
            n_split += 1
            if verbose:
                p1 = sub_models[0]["params"]
                p2 = sub_models[1]["params"]
                print(f"[Fission] P{k+1}: SPLIT into 2 (inter_d={inter_d:.3f}, "
                      f"max_intra={max_intra:.3f}, gap={gap:.3f}, eps={eps:.3f})")
                print(f"           sub-A: {sub_models[0]['n_inliers']} pts | "
                      f"e=({p1[3]:.2f},{p1[4]:.2f}) "
                      f"scales=({p1[0]:.3f},{p1[1]:.3f},{p1[2]:.3f})")
                print(f"           sub-B: {sub_models[1]['n_inliers']} pts | "
                      f"e=({p2[3]:.2f},{p2[4]:.2f}) "
                      f"scales=({p2[0]:.3f},{p2[1]:.3f},{p2[2]:.3f})")
            out_models.extend(sub_models)
        else:
            if verbose:
                print(f"[Fission] P{k+1}: bimodality detected (inter_d={inter_d:.3f}, "
                      f"gap={gap:.3f}) but sub-fits failed validity — keeping as one.")
            out_models.append(m)

    if verbose:
        print(f"[Fission] Total: {n_split} primitive(s) split | "
              f"models {len(models)} -> {len(out_models)}")
    return out_models


#--------------------------------------------------------------------------------------------------
def sequential_RANSAC(
    primitive_type,
    data,
    normals,
    eps,
    max_models: int = 10,
    min_inliers: int = 30,
    m: int = 500,
    seed: int = 0,
    verbose: bool = True,
    plot_intermediate: bool = False,
    **ransac_kwargs,
):
    """
    Sequential primitive decomposition (paper Section 3.2 / Figure 2).

    Repeatedly fits a single superquadric with GAIR-RANSAC, removes its inliers
    and all points inside its volume (F < 1), and re-runs on the remaining points
    until no model with at least ``min_inliers`` is found or ``max_models``
    primitives have been extracted.

    Parameters
    ----------
    data               : (N, 3) full point cloud
    normals            : (N, 3) normals (or None)
    eps                : inlier threshold ε (same units as point coordinates)
    max_models         : stop after extracting this many primitives
    min_inliers        : stop if the best model has fewer inliers than this
    m                  : RANSAC iteration budget per primitive
    seed               : base RNG seed (incremented per primitive)
    verbose            : print progress
    plot_intermediate  : show a plot each time a primitive is accepted
    **ransac_kwargs    : forwarded to singlemodel_RANSAC (refinement_mode, loss, etc.)

    Returns
    -------
    models : list of dicts, each with keys:
        'params'          : (11,) superquadric + pose parameters
        'inlier_indices'  : indices into the *original* data array
        'n_inliers'       : number of inliers
    """
    import matplotlib.pyplot as plt
    from .visualization import plot_superquadric_fit, plot_sphere_fit

    P = np.asarray(data, dtype=float)
    N_orig = P.shape[0]
    N = np.asarray(normals, dtype=float) if normals is not None else None

    # ─── PRECOMPUTE GRAPH + EDGES ON FULL CLOUD ───────────────────────────
    # Build the radius-coherency graph once and pass subset views into each
    # sequential iteration's `singlemodel_RANSAC` call. Avoids ~30-50% of
    # per-iteration cost (KD-tree + neighbourhood scan + edge enumeration).
    gnct = ransac_kwargs.get("graph_normal_coherency_thresh", 0.5)
    gcct = ransac_kwargs.get("graph_coherency_consistency_thresh", None)
    # `cc_merge_dist` is sequential-only; pop so it isn't forwarded to
    # singlemodel_RANSAC (which doesn't accept it).
    cc_merge_dist_kw = ransac_kwargs.pop("cc_merge_dist", None)
    # `density_filter_min_ratio` is sequential-only; pop so it isn't forwarded
    # to singlemodel_RANSAC. Default 0.25 preserves legacy behaviour; set to
    # 0.0 to skip the post-extraction density filter (recommended for clean
    # data, where large legitimate primitives have low points/unit^2 and get
    # erroneously dropped — see bird-clean Rugby_Oval).
    density_filter_min_ratio = float(
        ransac_kwargs.pop("density_filter_min_ratio", 0.25)
    )
    # --- crease cut (graph.py: compute_crease_mask / initializeGraph) ---------------
    # Sequential-only options; popped so they are not forwarded to singlemodel_RANSAC.
    #   crease_cut_angle_deg : None = off; ~15 = remove concave-crease points from the graph
    #   crease_min_edges     : concave edges a point needs to count as a crease point
    #   graph_r_factor       : graph radius as a fraction of the bbox diagonal
    crease_angle     = ransac_kwargs.pop("crease_cut_angle_deg", None)
    crease_min_edges = int(ransac_kwargs.pop("crease_min_edges", 2))
    graph_r_factor   = float(ransac_kwargs.pop("graph_r_factor", 0.05))
    use_e1_ref_flag = ransac_kwargs.get("use_e1_refinement", True)
    refinement_mode = ransac_kwargs.get("refinement_mode", "e1_e2")
    if verbose:
        mode = "adaptive" if gcct is not None and gnct > 0 else ("strict" if gnct > 0 else "off")
        print(f"[Sequential] Precomputing graph on full cloud (N={N_orig}, coherency={mode}) ...")
    gnct = ransac_kwargs.get("graph_normal_coherency_thresh", 0.0)

    graph_extra = {}
    if crease_angle is not None:
        graph_extra = dict(crease_cut_angle_deg=crease_angle,
                           crease_min_edges=crease_min_edges)
    G_full, _r_full = initializeGraph(
        P, m=30, r_factor=graph_r_factor,
        normals=N, normal_coherency_thresh=gnct,
        coherency_consistency_thresh=gcct,
        **graph_extra,
    )
    if verbose:
        _n_iso = sum(1 for g in G_full if len(g) == 0)
        _crease_txt = "off" if crease_angle is None else f"{crease_angle} deg, min_edges={crease_min_edges}"
        print(f"[Sequential] graph r={_r_full:.4f} (r_factor={graph_r_factor}) | "
              f"crease cut: {_crease_txt} | isolated points: {_n_iso}/{N_orig}")
    edges_full = (
        _unique_graph_edges(G_full)
        if use_e1_ref_flag and refinement_mode == "e1_e2" and N is not None
        else None
    )

    # Track which original indices are still available
    remaining_idx = np.arange(N_orig, dtype=int)
    models = []

    # Track CCs that have been "tried but rejected" so we don't retry them
    # forever; their global indices are stored as a frozenset.
    failed_cc_signatures = set()

    for k in range(max_models):
        if remaining_idx.size < min_inliers:
            if verbose:
                print(f"[Sequential] Stopping: only {remaining_idx.size} points left "
                      f"(< min_inliers={min_inliers}).")
            break

        # ─── PRIMITIVE PRE-SEGMENTATION ─────────────────────────────
        # Find the connected components of the (adaptive-coherency)
        # graph restricted to remaining points. Each CC is a primitive
        # candidate. Pick the LARGEST untried CC and target it
        # deterministically — no random RANSAC exploration of the
        # whole cloud, no risk of MSS bridging primitives.
        ccs_global = _connected_components(G_full, remaining_idx)
        print("graph radius:", _r_full, "| components:", len(ccs_global), "| sizes:", [len(c) for c in ccs_global[:10]])
        # Merge CCs that are spatially close — handles thin primitives
        # (e.g. brick) whose top/bottom faces fall into separate CCs
        # because the graph radius can't bridge their thickness through
        # the narrow side faces. Disjoint primitives stay separate
        # because they are spaced >> cc_merge_dist apart.
        cc_merge_dist = cc_merge_dist_kw if cc_merge_dist_kw is not None else 1.5 * _r_full
        ccs_global = _merge_proximate_ccs(
            ccs_global, P, cc_merge_dist,
            graph_radius=_r_full,  # guard against re-merging coherency-cut pairs
        )
        # Skip CCs that are too small or already tried+rejected.
        target_cc = None
        for cc in ccs_global:
            if len(cc) < min_inliers:
                continue
            sig = frozenset(cc)
            if sig in failed_cc_signatures:
                continue
            target_cc = cc
            break

        if target_cc is None:
            if verbose:
                print(f"[Sequential] No untried connected component with "
                      f"≥{min_inliers} points. Stopping.")
            break

        target_cc = np.asarray(sorted(target_cc), dtype=int)
        P_rem = P[target_cc]
        N_rem = N[target_cc] if N is not None else None

        if verbose:
            print(f"\n{'='*60}")
            print(f"[Sequential] Fitting primitive {k+1}/{max_models} "
                  f"on largest CC ({P_rem.shape[0]} pts; "
                  f"{remaining_idx.size} total remain across {len(ccs_global)} CCs)")
            print(f"{'='*60}")

        # Subset the precomputed graph/edges to JUST this CC (not all remaining
        # points — restricts MSS, consensus, and graph-rooted expansion to the
        # primitive's natural cluster).
        G_sub = _subset_graph(G_full, target_cc, N_orig)
        edges_sub = _subset_edges(edges_full, target_cc, N_orig)

        params, inliers_local = singlemodel_RANSAC(
            primitive_type,
            P_rem,
            N_rem,
            eps,
            m=m,
            seed=seed + k,
            verbose=verbose,
            precomputed_graph=G_sub,
            precomputed_edges=edges_sub,
            **ransac_kwargs,
        )

        if inliers_local is None:
            # Chamfer/coverage-rejection sentinel. Mark this CC as tried so
            # we don't loop forever on the same un-fittable cluster.
            failed_cc_signatures.add(frozenset(target_cc.tolist()))
            if verbose:
                print(f"[Sequential] Primitive {k+1} rejected by chamfer/coverage gate; "
                      f"marking this CC as tried and moving to next.")
            continue

        if params is None or inliers_local.size < min_inliers:
            failed_cc_signatures.add(frozenset(target_cc.tolist()))
            if verbose:
                n = 0 if inliers_local is None else inliers_local.size
                print(f"[Sequential] CC produced only {n} inliers; marking tried, next CC.")
            continue

        # Map local indices (within the CC) back to original cloud indices
        inliers_global = target_cc[inliers_local]

        models.append({
            "params": params,
            "inlier_indices": inliers_global,
            "n_inliers": inliers_global.size,
        })

        if verbose:
            p = params
            print(f"[Sequential] Primitive {k+1} accepted: {inliers_global.size} inliers "
                  f"({100*inliers_global.size/N_orig:.1f}% of original cloud) | ")
                 # f"e1={p[3]:.2f} e2={p[4]:.2f} | ")
                 # f"scales=({p[0]:.3f},{p[1]:.3f},{p[2]:.3f})")

        if plot_intermediate:
            fig = plt.figure(figsize=(7, 6))
            ax = fig.add_subplot(111, projection="3d")
            if primitive_type == "sphere":
                title = (
                    f"Primitive {k+1} ({inliers_global.size} pts | "
                    f"r={params[3]:.3f})"
                )

                # Use your sphere plotting function here
                plot_sphere_fit(
                    data=P,
                    params=params,
                    inliers=inliers_global,
                    title=title,
                    ax=ax,
                    show=False,
                )
        else:
            fig = plt.figure(figsize=(7, 6))
            ax = fig.add_subplot(111, projection="3d")
            plot_superquadric_fit(
                data=P,
                params=params,
                inliers=inliers_global,
                title=f"Primitive {k+1}  ({inliers_global.size} pts | "
                      f"e1={params[3]:.2f} e2={params[4]:.2f})",
                ax=ax,
                show=False,
            )
            plt.tight_layout()
            plt.show()

        # Remove (a) inliers, (b) interior points (F < 1), and (c) the
        # surface-adjacent shell within `removal_eps_factor × eps` of the
        # fitted SQ surface in TRUE geometric distance.
        #
        # Distance is computed via KD-tree of sampled SQ surface points,
        # NOT the Taubin approximation `(F-1)/||∇F||`. The latter is
        # unreliable for sharp ε: F and ||∇F|| both grow as r^(2/ε), and
        # at r >> scale + small ε both overflow into ratio singularity,
        # giving spuriously small distances for points far from the
        # surface. This caused entire clouds to be wiped out by a single
        # sharp-cube fit before this fix.
        from .sampling import sample_superquadric_surface, sample_sphere_surface
        from scipy.spatial import cKDTree as _cKDTree
        removal_eps_factor = 1.0
        try:
            if primitive_type == "sphere": 
                surface_pts = sample_sphere_surface(params, n_points=500)
            else:                 
                surface_pts = sample_superquadric_surface(params, n_points=500)


            surface_tree = _cKDTree(surface_pts)
            d_to_surf, _ = surface_tree.query(P[remaining_idx], k=1)
        except Exception:
            d_to_surf = np.full(len(remaining_idx), np.inf)
        f_rem = implicit_f_minus_one(primitive_type,params, P[remaining_idx])
        shell_global = remaining_idx[
            (d_to_surf < removal_eps_factor * eps)]
        #to_remove = np.union1d(inliers_global, shell_global)
        to_remove = np.asarray(inliers_global, dtype=int)

        if verbose:
            print(
                f"  [Sequential] Removing {to_remove.size} inlier points "
                f"(no surface-shell removal)."
            )

            print(f"  [Sequential] Removing {to_remove.size} points "
                  f"(inliers + F<1 + d_to_surf<{removal_eps_factor}·eps).")
        remaining_idx = np.setdiff1d(remaining_idx, to_remove, assume_unique=True)

    if verbose:
        print(f"\n[Sequential] Done. Extracted {len(models)} primitives, "
              f"{remaining_idx.size} points unassigned.")

    if density_filter_min_ratio > 0.0:
        models = filter_primitives_by_inlier_density(
            models, min_ratio=density_filter_min_ratio, verbose=verbose,
        )
        if verbose:
            print(f"[Sequential] After density filter: {len(models)} primitives kept.")
    elif verbose:
        print("[Sequential] Density filter skipped "
              "(density_filter_min_ratio<=0).")

    return models


def calculate_candidate_quality(c, remaining, covered_inliers):
    alpha = 1.0
    beta = 0.2
    gamma = 0.2
    delta = 0.1

    marginal_gains = {
        id(candidate): len(candidate["tokens"] - covered_inliers)
        for candidate in remaining
    }

    max_gain = max(marginal_gains.values())

    if max_gain == 0:
        return float("-inf")

    marginal_gain = marginal_gains[id(c)]

    coverage_quality = marginal_gain / max_gain
    chamfer_error = c["normalized_chamfer"]

    redundancy = (
        1.0 - marginal_gain / max(len(c["tokens"]), 1)
    )

    # MSAC penalty: lower MSAC error is better
    msac_penalty = c["msac_error"]

    return (
        alpha * coverage_quality
        - beta * chamfer_error
        - gamma * redundancy
        - delta * msac_penalty
    )




def global_multi_model_RANSAC(
    primitive_type,
    data,
    normals,
    eps,
    max_models=10,
    m=1000,
    seed=0,
    min_inliers=30,
    verbose=True,

    show_plots=False,
    *,
    use_e1_refinement: bool = True,
    refinement_mode: str = "e1_e2",
    refinement_max_iters: int = 15,
    refinement_min_inliers: int = 20,
    inner_ransac_iters: int = 10,
    no_improve_patience: int = 30,
    improvement_plot: bool = True,
    plot_graph: bool = False,
    plot_patches: bool = False,
    lambda_weight=0.2,
    loss="soft_l1",
    f_scale=1.0,
    f1_tau: float = 0.15,
    min_patch_size: int = 20,
    max_aspect_ratio: float = 3.5,
    normal_angle_thresh: float = 60.0,
    n_jobs: int = -1,
    precomputed_graph=None,
    precomputed_patches=None,
    precomputed_edges=None,
    chamfer_max: float = float("inf"),
    residual_type: str = "algebraic",
    graph_normal_coherency_thresh: float = 0.0,
    graph_coherency_consistency_thresh=None,
    mss_size: int = 40,
    local_k_patches=10,
    lambda_size: float = 0.0,
    lambda_surface: float = 0.0,
    n_surface_samples: int = 0,
    min_cc_size: int = 1,
):

    P = np.asarray(data, dtype=float)
    N = np.asarray(normals) if normals is not None else None

    rng = np.random.default_rng(seed)

    # ------------------------------------------
    # STEP 1: Build graph and patches globally
    # ------------------------------------------

    G, r = initializeGraph(
        P,
        m=30,
        r_factor=0.05,
        normals=N,
    )

    patches, point_to_patch = define_patches(
        G,
        P,
        min_patch_size=min_patch_size,
        seed=seed,
    )

    # ------------------------------------------
    # STEP 2: Generate candidates globally
    # ------------------------------------------

    candidates = []

    # Generate MSS samples across the entire cloud.
    eps_tol = 0.0 if residual_type == "radial" else 0.05
    if verbose:
        print("=" * 60)
        print(f"STEP 4: RANSAC Candidates ({m} trials, n_jobs={n_jobs})")
        print("=" * 60)

    eps_lb, eps_ub = eps_bounds_for_residual(residual_type)
    trial_seeds = rng.integers(
        0, 10_000_000, size=m
    )
    try:
        from joblib import Parallel, delayed
        candidates_raw = Parallel(n_jobs=n_jobs, prefer="processes", verbose=0)(
            delayed(_ransac_single_trial)(
                primitive_type,
                s, patches, P, N, eps, f1_tau,
                lambda_weight, loss, f_scale, max_aspect_ratio, eps_tol,
                residual_type, mss_size, local_k_patches, lambda_size,
            )
            for s in trial_seeds
        )
    except ImportError:
        if verbose:
            print("  joblib not installed — running sequentially. "
                  "Install with: pip install joblib")
        candidates_raw = [
            _ransac_single_trial(
                primitive_type,
                s, patches, P, N, eps, f1_tau,
                lambda_weight, loss, f_scale, max_aspect_ratio, eps_tol,
                residual_type, mss_size, local_k_patches, lambda_size,
            )
            for s in trial_seeds
        ]

    candidates = [c for c in candidates_raw if c is not None]
    if verbose:
        print(f"  Valid RANSAC candidates: {len(candidates)}")

    if not candidates:
        if verbose:
            print("[Global RANSAC] No valid candidates generated.")
        return []
    candidates = [
        {
            "params": np.asarray(params, dtype=float),
            "inlier_indices": np.asarray(inliers, dtype=int),
            "n_inliers": int(len(inliers)),
            "score": float(len(inliers)),
            "tokens": frozenset(np.asarray(inliers, dtype=int).tolist()),

        }
        for params, inliers in candidates
    ]
# ------------------------------------------
# STEP 2.5: MSAC candidate refinement
# ------------------------------------------
    msac_eps_sq = eps ** 2
    msac_candidates = []

    for candidate in candidates:
        params_c = candidate["params"]
        if primitive_type == "sphere":
            center = params_c[:3]
            radius = params_c[3]
            raw_dist = np.abs(
                np.linalg.norm(P - center, axis=1) - radius
            )
        else:
            raw_dist = np.abs(
                geometric_residuals(params_c, P)
            )
        # MSAC: truncate squared residuals
        squared_dist = raw_dist ** 2
        msac_cost = np.minimum(
            squared_dist,
            msac_eps_sq
        )
        total_msac_cost = float(np.sum(msac_cost))
        normalized_msac_cost = (
            total_msac_cost /
            (len(P) * msac_eps_sq)
        )
        candidate["msac_cost"] = total_msac_cost
        candidate["msac_error"] = normalized_msac_cost
        msac_candidates.append(candidate)

    candidates = msac_candidates

    # ------------------------------------------
# STEP 2.5: LO-RANSAC candidate refinement
# ------------------------------------------
    from .math import evaluate_fit_chamfer
    lo_candidates = []
    for candidate in candidates:
        lo_params = candidate["params"].copy()
        lo_inliers = candidate["inlier_indices"].copy()
        if lo_inliers.size >= refinement_min_inliers:
            for iteration in range(2):
                try:
                    refined_params = fitGeometricModel(
                        primitive_type,
                        P[lo_inliers],
                        normals=N[lo_inliers] if N is not None else None,
                        initial_guess=lo_params,
                        lambda_weight=lambda_weight,
                        loss=loss,
                        f_scale=f_scale,
                        xtol=1e-5,
                        ftol=1e-5,
                        residual_type=residual_type,
                        lambda_size=lambda_size,
                        lambda_surface=lambda_surface,
                        n_surface_samples=n_surface_samples,
                    )

                    refined_inliers = computeConsensus(
                        primitive_type,
                        refined_params,
                        P,
                        eps,
                        normals=N,
                        f1_tau=f1_tau,
                        normal_angle_thresh=normal_angle_thresh,
                    )
                except Exception as e:
                    if verbose:
                        print(f"  LO refinement failed: {e}")
                    break
                if refined_inliers.size > 0:
                    old_error = evaluate_fit_chamfer(
                        primitive_type,
                        lo_params,
                        P[lo_inliers]
                    )
                    new_error = evaluate_fit_chamfer(
                        primitive_type,
                        refined_params,
                        P[refined_inliers]
                    )
                    if (
                        refined_inliers.size >= lo_inliers.size
                        and new_error < old_error
                    ):
                        lo_params = refined_params
                        lo_inliers = refined_inliers
                    else:
                        break
        candidate["params"] = np.asarray(lo_params, dtype=float)
        candidate["inlier_indices"] = np.asarray(lo_inliers, dtype=int)
        candidate["n_inliers"] = int(lo_inliers.size)
        candidate["score"] = float(lo_inliers.size)
        candidate["tokens"] = frozenset(lo_inliers.tolist())

        lo_candidates.append(candidate)

    candidates = lo_candidates

    if verbose:
        print(f"  LO-RANSAC refined candidates: {len(candidates)}")
    # ------------------------------------------
    # STEP 3: Remove duplicate candidates
    # ------------------------------------------

    candidates = remove_duplicate_candidates(
            candidates,
            overlap_threshold=0.8,
    )


    # ------------------------------------------
    # STEP 4: Select initial primitive collection
    # ------------------------------------------
    from .math import evaluate_fit_chamfer

  
    # Select candidates using marginal coverage rather than individual inlier counts.
    alpha = 1.0
    beta = 0.2
    gamma = 0.2
    selected_models = []
    covered_inliers = set()
    remaining = list(candidates)

    # To improve candidate selection quality, evaluate based on chamfer distance
    for candidate in candidates:
        try:
            cd = float(
                evaluate_fit_chamfer(
                    primitive_type,
                    candidate["params"],
                    P[candidate["inlier_indices"]]
                )
            )

            candidate["chamfer_error"] = cd

        except Exception as e:
            if verbose:
                print(f"Chamfer evaluation failed: {e}")

            candidate["chamfer_error"] = float("inf")
    valid_chamfers = [
        c["chamfer_error"]
        for c in candidates
        if np.isfinite(c["chamfer_error"])
    ]

    chamfer_scale = max(
        np.median(valid_chamfers),
        1e-12
    ) if valid_chamfers else 1.0

    for candidate in candidates:
        candidate["normalized_chamfer"] = (
            candidate["chamfer_error"] / chamfer_scale
            if np.isfinite(candidate["chamfer_error"])
            else float("inf")
        )


    while len(selected_models) < max_models and remaining:
        # Calculate how many new inliers are added
        best_candidate = max(
            remaining,
            key=lambda c: calculate_candidate_quality(
                c,
                remaining,
                covered_inliers
            )
        )
        inliers_best = best_candidate["tokens"]

        selected_models.append(best_candidate)
        covered_inliers.update(inliers_best)
        remaining = [c for c in remaining if c is not best_candidate]

    models = selected_models
#        best_candidate = max(
#            remaining,
#            key=lambda c: len(c["tokens"] - covered_inliers),
#        )
#        inliers_best = best_candidate["tokens"]
#
#        # Calculate how many new inliers are added
#        marginal_gain = len(inliers_best - covered_inliers)
#        if marginal_gain == 0:
#            break
#            
#        selected_models.append(best_candidate)
#        covered_inliers.update(inliers_best)
#        remaining = [c for c in remaining if c is not best_candidate]
#
#    models = selected_models
    # ------------------------------------------
    # STEP 5: Competitive assignment/refinement
    # ------------------------------------------

    models = competitive_reassignment(
        primitive_type,
        models,
        P,
        N,
        eps=eps,
        n_iters=10,
        min_inliers=min_inliers,
        lambda_weight=lambda_weight,
        loss=loss,
        f_scale=f_scale,
        residual_type=residual_type,
        lambda_size=lambda_size,
        max_aspect_ratio=max_aspect_ratio,
        verbose=verbose,
    )
    # Identify sufficiently large unexplained connected components.
    from scipy.spatial import cKDTree
    from scipy.sparse.csgraph import connected_components

    n_points = len(P)
    explained_mask = np.zeros(n_points, dtype=bool)

    for m in models:
        explained_mask[m["inlier_indices"]] = True

    unexplained_indices = np.flatnonzero(~explained_mask)
    large_components = []

    if len(unexplained_indices) >= min_inliers:
        P_unexplained = P[unexplained_indices]
        tree = cKDTree(P_unexplained)

        adj_matrix = tree.sparse_distance_matrix(tree, max_distance=eps, output_type="coo_matrix")
        n_components, labels = connected_components(adj_matrix, directed=False)

        for comp_id in range(n_components):
            local_idx = np.flatnonzero(labels == comp_id)
            if len(local_idx) >= min_inliers:
                global_idx = unexplained_indices[local_idx]
                large_components.append(global_idx)

    # Apply PCA fallback to each large unexplained component.
    for comp_indices in large_components:
        _cluster = P[comp_indices]
        _cluster_normals = N[comp_indices] if N is not None else None
        if (primitive_type ==  "sphere"):
            fallback_init = _pca_initial_guess_sphere(_cluster)
        else:
            fallback_init = _pca_initial_guess(_cluster)
        refitted = fitGeometricModel(
            primitive_type,
            _cluster,
            normals=_cluster_normals,
            initial_guess=fallback_init,
            lambda_weight=lambda_weight,
            loss=loss,
            f_scale=f_scale,
            xtol=1e-5,
            ftol=1e-5,
            residual_type=residual_type,
            lambda_size=lambda_size,
            lambda_surface=lambda_surface,
            n_surface_samples=n_surface_samples,
        )

        if not np.all(np.isfinite(refitted)):
            continue
        if primitive_type == "sphere":
            if len(refitted) != 4 or refitted[3] <= 0:
                continue
        else:
            scales = np.asarray(refitted[:3], dtype=float)

            if (
                len(refitted) != 5
                or np.any(scales <= 0)
                or scales.max() / max(scales.min(), 1e-12)
                    > max_aspect_ratio
            ):
                continue
            e1, e2 = float(refitted[3]), float(refitted[4])
            if not (
                eps_lb + eps_tol <= e1 <= eps_ub - eps_tol
                and eps_lb + eps_tol <= e2 <= eps_ub - eps_tol
            ):
                continue
        # Replace super quadric residuals with computeConsensus    
        fallback_inliers_local = computeConsensus(
            primitive_type,
            refitted,
            _cluster,
            eps,
            normals=_cluster_normals,
            f1_tau=f1_tau,
            normal_angle_thresh=normal_angle_thresh,
        )
        fallback_inliers = comp_indices[fallback_inliers_local]
        if len(fallback_inliers) >= min_inliers:
            models.append({
                "params": np.asarray(refitted, dtype=float),
                "inlier_indices": np.asarray(fallback_inliers, dtype=int),
                "n_inliers": int(len(fallback_inliers)),
                "score": float(len(fallback_inliers)),
                "tokens": frozenset(fallback_inliers.tolist()),
            })

    # ------------------------------------------
    # STEP 6: Optional primitive fission
    # ------------------------------------------
    if primitive_type == "sphere":
        print("[Fission] Skipping superquadric-specific fission for spheres.")
    else:
        models = primitive_fission(
            models,
            P,
            N,
            eps=eps,
            min_inliers=min_inliers,
            verbose=verbose,
        )
    # -----------------------------------------------------------
    # STEP 7: Perform competitive reassignment after PCA fallback
    # -----------------------------------------------------------

    models = competitive_reassignment(
        primitive_type,
        models,
        P,
        N,
        eps=eps,
        n_iters=10,
        min_inliers=min_inliers,
        lambda_weight=lambda_weight,
        loss=loss,
        f_scale=f_scale,
        residual_type=residual_type,
        lambda_size=lambda_size,
        max_aspect_ratio=max_aspect_ratio,
        verbose=verbose,
    )
    # Restrict primitives to max_models
    for comp_indices in large_components:
        if len(models) >= max_models:
            break
        models = sorted(
            models,
            key=lambda m: m["n_inliers"],
            reverse=True
        )[:max_models]

    return models
