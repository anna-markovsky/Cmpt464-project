"""
Synthetic verification: fit a superquadric to known-shape point clouds.

Generates point clouds from superquadrics with known parameters,
runs fitGeometricModel, and reports recovery error.
If the core fitting is working, recovered params should be close to true ones.
"""

import sys
import numpy as np
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC_DIR))

from sq_fitting.optimization import fitGeometricModel
from sq_fitting.sampling import sample_superquadric_surface


PARAM_NAMES = ["a1", "a2", "a3", "e1", "e2", "rx", "ry", "rz", "tx", "ty", "tz"]

CASES = {
    "Sphere (e1=e2=1, equal scales)": np.array(
        [0.25, 0.25, 0.25, 1.0, 1.0, 0.0, 0.0, 0.0, 0.1, 0.2, 0.05]
    ),
    "Ellipsoid (e1=e2=1, unequal scales)": np.array(
        [0.30, 0.20, 0.12, 1.0, 1.0, 0.4, -0.3, 0.2, 0.05, -0.1, 0.15]
    ),
    "Box-ish (e1=e2=0.4)": np.array(
        [0.25, 0.20, 0.15, 0.4, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    ),
    "Cylinder-ish (e1=1, e2=0.5)": np.array(
        [0.20, 0.20, 0.30, 1.0, 0.5, 0.3, 0.1, -0.2, -0.05, 0.1, 0.0]
    ),
}

N_POINTS   = 200   # surface points per test
LAMBDA_W   = 0.3
N_SURFACE  = 500   # surface samples for Chamfer check

print(f"{'Case':<40}  {'param':<4}  {'true':>8}  {'fit':>8}  {'err':>8}")
print("-" * 75)

for name, true_params in CASES.items():
    pts = sample_superquadric_surface(true_params, n_points=N_POINTS)

    recovered = fitGeometricModel(pts, normals=None, lambda_weight=LAMBDA_W)

    e1_ok = 0.25 < recovered[3] < 1.75
    e2_ok = 0.25 < recovered[4] < 1.75
    status = "OK" if (e1_ok and e2_ok) else "DEGENERATE"

    print(f"\n{name}  [{status}]")
    for pname, tv, rv in zip(PARAM_NAMES, true_params, recovered):
        flag = " <--" if abs(tv - rv) > 0.1 else ""
        print(f"  {pname:<4}  true={tv:+.4f}  fit={rv:+.4f}  err={abs(tv-rv):.4f}{flag}")
