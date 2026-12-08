"""
Generate synthetic sphere point clouds as ASCII .ply files for testing primitive_type="sphere".

    python make_sphere_ply.py            # writes ./sphere_tests/*.ply
    python make_sphere_ply.py out_dir    # or to a folder of your choice

Then copy ONE of them to src/data/ply_files/surface_points.ply (or point STL_FILE at it)
and run src/runnable/run_sequential_ply.py with primitive_type="sphere".

Ground truth (before the runner normalises the cloud by its longest bounding-box side):
    sphere_clean.ply      1 sphere,  centre (0, 0, 0),  r = 0.50, noise sigma 0.002
    sphere_outliers.ply   1 sphere,  centre (0, 0, 0),  r = 0.50, noise sigma 0.004, +15% uniform outliers
    two_spheres.ply       2 spheres, (-0.45,-0.2,0) r=0.30  and  (0.45,0.25,0.1) r=0.40, noise 0.002
    hemisphere.ply        half of a sphere (single-view scan). EXPECTED TO BE REJECTED by the default
                          coverage check (it needs roughly 2/3 of the surface), i.e. a negative control.
"""
import sys
from pathlib import Path
import numpy as np


def sphere_points(center, r, n, noise, rng, cap_cos=None):
    """Uniform points on a sphere; cap_cos=None -> full sphere, else keep z >= cap_cos (a polar cap)."""
    pts = []
    while sum(len(p) for p in pts) < n:
        u = rng.normal(size=(2 * n, 3))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        if cap_cos is not None:
            u = u[u[:, 2] >= cap_cos]
        pts.append(u)
    u = np.vstack(pts)[:n]
    return np.asarray(center) + r * u + rng.normal(scale=noise, size=u.shape)


def write_ply(path, pts):
    pts = np.asarray(pts, dtype=float)
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(pts)}\n")
        f.write("property float x\nproperty float y\nproperty float z\nend_header\n")
        np.savetxt(f, pts, fmt="%.6f")


def main(out_dir="sphere_tests", seed=0):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    clean = sphere_points((0, 0, 0), 0.5, 3000, 0.002, rng)
    write_ply(out / "sphere_clean.ply", clean)

    noisy = sphere_points((0, 0, 0), 0.5, 3000, 0.004, rng)
    k = int(0.15 * len(noisy))
    outliers = rng.uniform(noisy.min(0), noisy.max(0), size=(k, 3))
    write_ply(out / "sphere_outliers.ply", np.vstack([noisy, outliers]))

    two = np.vstack([
        sphere_points((-0.45, -0.20, 0.0), 0.30, 2000, 0.002, rng),
        sphere_points((0.45, 0.25, 0.10), 0.40, 2500, 0.002, rng),
    ])
    write_ply(out / "two_spheres.ply", two)

    hemi = sphere_points((0, 0, 0), 0.5, 2500, 0.002, rng, cap_cos=0.0)
    write_ply(out / "hemisphere.ply", hemi)

    for p in sorted(out.glob("*.ply")):
        n = int(p.read_text().split("element vertex ")[1].split()[0])
        print(f"wrote {p}  ({n} points)")


if __name__ == "__main__":
    main(*sys.argv[1:2])