import numpy as np
from collections import deque


#--------------------------------------------------------------------------
def estimate_normals_from_graph(
    data,
    G,
    min_neighbors=3,
    weighted=False,
    r=None,
    sigma=None,
    weight_kind="gaussian",
):
    P = np.asarray(data, dtype=float)
    N = P.shape[0]
    normals = np.zeros((N, 3), dtype=float)

    if weighted:
        if sigma is None:
            if r is None:
                raise ValueError("When weighted=True and sigma is None, you must provide r.")
            sigma = max(r * 0.5, 1e-8)
        eps = 1e-8

    for i in range(N):
        idxs = G[i]
        if len(idxs) < min_neighbors:
            continue

        neigh = P[idxs]

        if not weighted:
            mean = neigh.mean(axis=0)
            X = neigh - mean
            C = X.T @ X / max(len(idxs), 1)
        else:
            d = np.linalg.norm(neigh - P[i], axis=1)
            if weight_kind == "inverse":
                w = 1.0 / (d + eps)
            else:
                w = np.exp(-(d**2) / (2.0 * sigma**2))

            w_sum = w.sum()
            if w_sum < 1e-12:
                continue

            mean_w = np.average(neigh, axis=0, weights=w)
            X = neigh - mean_w
            C = (X.T * w) @ X / w_sum

        vals, vecs = np.linalg.eigh(C)
        n = vecs[:, 0]
        n_norm = np.linalg.norm(n)
        if n_norm > 1e-12:
            n = n / n_norm
        normals[i] = n

    return normals



#--------------------------------------------------------------------------
def estimate_normals_from_graph_weighted(
    data,
    G,
    r,
    min_neighbors=3,
    sigma=None,
    weight_kind="gaussian",
):
    return estimate_normals_from_graph(
        data,
        G,
        min_neighbors=min_neighbors,
        weighted=True,
        r=r,
        sigma=sigma,
        weight_kind=weight_kind,
    )



#--------------------------------------------------------------------------
def orient_normals_propagation(data, normals, G, seed_index=0):

    P = np.asarray(data, dtype=float)
    V = np.asarray(normals, dtype=float)
    N = P.shape[0]
    nnorm = np.linalg.norm(V, axis=1)
    valid = nnorm > 1e-8
    if not np.any(valid):
        return V

    centroid = P[valid].mean(axis=0)
    visited = np.zeros(N, dtype=bool)

    def orient_seed(i):
        if np.sum((P[i] - centroid) * V[i]) < 0:
            V[i] = -V[i]

    def bfs(start):
        q = deque([start])
        visited[start] = True
        orient_seed(start)
        while q:
            i = q.popleft()
            for j in G[i]:
                if not valid[j] or visited[j]:
                    continue
                visited[j] = True
                if np.dot(V[i], V[j]) < 0:
                    V[j] = -V[j]
                q.append(j)

    bfs(seed_index)
    for start in range(N):
        if valid[start] and not visited[start]:
            bfs(start)

    return V

