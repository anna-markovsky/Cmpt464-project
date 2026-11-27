import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
from sq_fitting.io import load_stl_as_point_cloud

for fname, n in [("3D_cases/131969.stl", 1000), ("3D_cases/87043.stl", 2000)]:
    pts, nrm = load_stl_as_point_cloud(fname, n_points=n, seed=0)

    fig = plt.figure(figsize=(12, 5))
    fig.suptitle(Path(fname).name)

    # three orthographic views
    views = [("XY", 90, -90), ("XZ", 0, -90), ("YZ", 0, 0)]
    for k, (label, elev, azim) in enumerate(views):
        ax = fig.add_subplot(1, 3, k + 1, projection="3d")
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2],
                   c=pts[:, 2], cmap="viridis", s=1, alpha=0.6)
        ax.set_title(label)
        ax.view_init(elev=elev, azim=azim)
        ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")

    plt.tight_layout()

plt.show()
