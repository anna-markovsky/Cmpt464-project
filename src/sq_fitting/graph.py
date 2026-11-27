import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from collections import deque
from .visualization import plot_patches, plot_MSS

# ------------------------------------------------------------------------------------------
def initializeGraph(data, m=30, r_factor=0.05, normals=None,
                    normal_coherency_thresh=0.0,
                    coherency_consistency_thresh=None):
    """
    Build graph G from the input point cloud.

    For each input point x_i, the graph identifies a set of neighbour points N_i.
    The graph is constructed by finding, for each point x_i, the first m neighbouring
    points contained in a sphere of radius r, where r is set as a function of the
    spatial extension of the cloud (bounding-box diagonal).

    Coherency policy (when ``normals`` is provided and ``normal_coherency_thresh > 0``):

    * **Strict** (``coherency_consistency_thresh=None``, legacy):
      every low-coherency edge is dropped. Good at separating touching
      primitives, but breaks single primitives at sharp corners (cube/brick).

    * **Adaptive** (``coherency_consistency_thresh`` set, e.g. 0.85):
      a low-coherency edge i↔j is only dropped when **both** endpoints sit
      in *smooth* regions (mean ``|n·n_neighbour|`` ≥ this threshold).
      At a single-primitive corner, at least one endpoint's neighbourhood
      contains points from both faces → low local consistency → the edge is
      preserved. At an inter-primitive junction, both sides see only their
      own primitive in their neighbourhood → high consistency → the edge
      is cut. This recovers cubes and bricks while still separating
      touching primitives.

    Input:
    data : (N,3) array_like
        3D point cloud.
    m : int
        Max number of neighbours to keep for each point (graph degree cap).
    r_factor : float
        Radius factor: r = r_factor * diag, where diag is the bounding box diagonal.
    normals : (N,3) array_like or None
        Per-point unit normals. Required for coherency-aware edge filtering.
    normal_coherency_thresh : float
        Minimum |n_i · n_j| required for an edge to be kept (or to bypass
        the adaptive smoothness check). 0.0 disables coherency filtering
        entirely. Typical: 0.5 (60° max angle).
    coherency_consistency_thresh : float or None
        If given, enables adaptive mode. Both endpoints of a low-coherency
        edge must have local-mean ``|dot|`` ≥ this value for the edge to
        be cut. Typical: 0.85 (smooth surface). Set None for legacy strict
        cutting.

    Output:
    G : list[list[int]]
        Graph neighbourhoods. G[i] is a list of indices of neighbours of point i (<= m).
    r : float
        Radius used for the sphere neighbourhood search.
    """
    P = np.asarray(data, dtype=float)
    N = P.shape[0]

    use_coherency = normals is not None and normal_coherency_thresh > 0.0
    if use_coherency:
        Nm = np.asarray(normals, dtype=float)
        norms = np.linalg.norm(Nm, axis=1, keepdims=True)
        Nm = Nm / np.maximum(norms, 1e-12)
    use_adaptive = use_coherency and coherency_consistency_thresh is not None

    # Set radius r from cloud spatial extension
    mins = P.min(axis=0)
    maxs = P.max(axis=0)
    diag = float(np.linalg.norm(maxs - mins))
    r = r_factor * diag

    # Build KD-tree for fast neighbour queries
    tree = cKDTree(P)

    # Pass 1: build raw radius-graph + (in adaptive mode) compute per-point
    # local normal consistency = mean |n_i · n_k| over radius-neighbours k.
    # Sharp corners get LOW consistency (a point's neighbours include a mix
    # of face-A and face-B normals); smooth surface regions get HIGH
    # consistency. Also keep the SIGNED dot product per edge so we can
    # later distinguish thin-shell antiparallel pairs (n_i pointing away
    # from p_j, dot_dir < 0) from joint contact-face pairs (n_i pointing
    # toward p_j, dot_dir ≥ 0).
    raw_idxs = []
    raw_signed_dots = [] if use_coherency else None
    raw_dot_dirs = [] if use_coherency else None
    consistency = np.ones(N, dtype=float) if use_adaptive else None
    for i in range(N):
        nbrs = tree.query_ball_point(P[i], r)
        if i in nbrs:
            nbrs.remove(i)
        raw_idxs.append(nbrs)
        if use_coherency:
            if len(nbrs) > 0:
                signed_dots = Nm[nbrs] @ Nm[i]
                # delta_p · n_i — projection of (p_j - p_i) onto n_i.
                # >0 means p_j sits on the "outward" side of i's surface
                # (the side the normal points to).
                delta = P[nbrs] - P[i]
                dot_dirs = delta @ Nm[i]
            else:
                signed_dots = np.zeros(0, dtype=float)
                dot_dirs = np.zeros(0, dtype=float)
            raw_signed_dots.append(signed_dots)
            raw_dot_dirs.append(dot_dirs)
            if use_adaptive and len(signed_dots) > 0:
                consistency[i] = float(np.abs(signed_dots).mean())

    # Pass 2: filter edges (strict or adaptive) and build G.
    G = []
    for i in range(N):
        nbrs = raw_idxs[i]
        if use_coherency and len(nbrs) > 0:
            signed_dots = raw_signed_dots[i]
            dots = np.abs(signed_dots)
            dot_dirs = raw_dot_dirs[i]
            # CONTACT-FACE FILTER: an antiparallel edge whose neighbour sits
            # on the outward side of i's normal indicates a joint between
            # two distinct primitives (e.g. cube atop sphere). A thin
            # shell's antiparallel partner sits on the *opposite* side
            # (dot_dir < 0). Cut antiparallel + outward-side edges.
            contact_face = (signed_dots < -normal_coherency_thresh) & (dot_dirs >= 0.0)
            if use_adaptive:
                # Keep edge if either: (a) coherent enough on its own, or
                # (b) at least one endpoint is in a high-variation region
                # (low consistency → likely a sharp single-primitive feature
                # rather than an inter-primitive junction).
                ct = coherency_consistency_thresh
                keep_mask = (
                    (dots > normal_coherency_thresh)
                    | (consistency[i] < ct)
                    | (consistency[np.asarray(nbrs)] < ct)
                ) & ~contact_face
            else:
                keep_mask = (dots > normal_coherency_thresh) & ~contact_face
            nbrs = [j for j, k in zip(nbrs, keep_mask) if k]

        if len(nbrs) == 0:
            # Fallback: if radius+coherency contains nobody (sparse cloud or
            # isolated junction point), use kNN. The fallback ignores the
            # coherency check because we still need *some* graph connectivity.
            k = min(N, m + 1)
            _, nn = tree.query(P[i], k=k)
            nn = list(nn[1:]) if np.ndim(nn) > 0 else []
            nbrs = nn
        else:
            # Sort by distance and keep the closest m
            nbrs = sorted(nbrs, key=lambda j: np.sum((P[j] - P[i]) ** 2))
            nbrs = nbrs[:m]

        G.append(nbrs)

    return G, r


#------------------------------------------------------------------------------------------
def define_patches(graph, data, min_patch_size=20, seed=42, show_plot=True):
    '''
    Build local patches (buckets) by region-growing on the neighbor graph G.

    This is designed to feed estimateMSS(patches, data):
      - patches is a list of lists of point indices
      - each patch is local (graph-connected)

    Input:
    graph : list[list[int]]
        Neighbor graph from initializeGraph(). graph[i] gives neighbor indices of point i.
    data : (N,3) ndarray
        3D point cloud.
    min_patch_size : int
        Patches smaller than this are discarded.
    seed : int
        Seed to randomize starting points (helps avoid deterministic patching).
    show_plot : bool
        If True, show an interactive 3D plot of the patches.

    Output:
    patches : list[list[int]]
        List of patches; each patch is a list of point indices.
    point_to_patch : (N,) ndarray
        Patch id for each point, -1 if the point ended up in a discarded small patch.
    '''

    N = len(graph)                      # number of data points
    patch_size = max(int(np.ceil(N / 30)), min_patch_size)  # target about 30 patches
    rng = np.random.default_rng(seed)

    visited = np.zeros(N, dtype=bool)
    point_to_patch = -np.ones(N, dtype=int)
    patches = []

    # Randomize seed order so patches are not always identical run-to-run
    order = np.arange(N)
    rng.shuffle(order)

    for start in order:
        if visited[start]:
            continue

        # BFS region-growing from 'start'
        q = deque([start])
        visited[start] = True
        patch = [start]

        while q and len(patch) < patch_size:
            i = q.popleft()

            for j in graph[i]:
                if visited[j]:
                    continue

                visited[j] = True
                q.append(j)
                patch.append(j)

                if len(patch) >= patch_size:
                    break

        # Keep only sufficiently large patches
        if len(patch) >= min_patch_size:
            pid = len(patches)
            for idx in patch:
                point_to_patch[idx] = pid
            patches.append(patch)
        # else: discard it (point_to_patch remains -1)

    if show_plot==True:
        plot_patches(patches,data)

    return patches, point_to_patch


#------------------------------------------------------------------------------------------
def estimateMSS(
    patches,
    data,
    show_plot=True,
    seed=None,
    n_patches=10,
    max_trials=10,
    min_extent_ratio=0.2,
    local_k_patches=None,
    mss_size=None,
):
    """
    Improved MSS sampling with geometric validation.

    - Picks a random seed patch, then samples from it and its ``local_k_patches − 1``
      nearest neighbours by centroid distance. Concentrates the MSS within
      a single primitive when patches respect primitive boundaries
      (e.g. with normal-coherent graph). Set ``local_k_patches=None`` to
      revert to the original "globally spread" strategy.
    - Avoids degenerate (flat / planar) MSS via SVD coplanarity check.
    """

    rng = np.random.default_rng(seed)
    P = np.asarray(data)

    # Keep only patches with >=2 points
    valid_patches = [p for p in patches if len(p) >= 2]

    n_required = local_k_patches if local_k_patches is not None else n_patches
    if len(valid_patches) < n_required:
        raise ValueError(
            f"Not enough valid patches to build MSS (need at least {n_required})."
        )

    # Per-patch sample count: targets ``mss_size`` total when given,
    # otherwise keeps the legacy 2-per-patch behaviour.
    target_total = mss_size if mss_size is not None else 2 * n_patches
    if local_k_patches is not None:
        centroids = np.array([P[p].mean(axis=0) for p in valid_patches])
        per_patch = max(2, target_total // local_k_patches)
    else:
        per_patch = max(2, target_total // n_patches)

    for _ in range(max_trials):

        # --- 1. Sample patches ---
        if local_k_patches is not None:
            seed_pid = int(rng.integers(0, len(valid_patches)))
            dists = np.linalg.norm(centroids - centroids[seed_pid], axis=1)
            selected_patch_ids = np.argsort(dists)[:local_k_patches]
        else:
            selected_patch_ids = rng.choice(len(valid_patches), size=n_patches, replace=False)

        mss_indices = []

        for pid in selected_patch_ids:
            patch = valid_patches[pid]
            k = min(per_patch, len(patch))
            chosen = rng.choice(patch, size=k, replace=False)
            mss_indices.extend(chosen.tolist())

        mss_indices = np.array(mss_indices, dtype=int)

        # --- 2. Geometric validation ---
        pts = P[mss_indices]

        max_extent = np.max(pts.max(axis=0) - pts.min(axis=0))
        if max_extent < 1e-6:
            continue  # degenerate

        # SVD-based coplanarity check: reject if the 3rd singular value is small
        # relative to the largest — means all points lie near a common plane.
        centered = pts - pts.mean(axis=0)
        sv = np.linalg.svd(centered, compute_uv=False)
        if sv[2] / max(sv[0], 1e-12) < min_extent_ratio:
            continue

        # --- 3. Accept ---
        if show_plot:
            plot_MSS(mss_indices, data)

        return mss_indices

    # --- fallback (last sample even if bad) ---
    if show_plot:
        plot_MSS(mss_indices, data)

    return mss_indices