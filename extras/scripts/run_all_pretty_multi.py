"""Run all multi-model pretty plots in one go.

Loops the 5 scenes (spheres, random_disjoint, random_joint, bird, cat)
through the 3 variants (clean, no_outliers, with_outliers) and shells
out to ``make_pretty_multi.py`` for each combination.

Usage (from the project root, no args needed):

    python extras/scripts/run_all_pretty_multi.py
"""
from __future__ import annotations
import subprocess
import sys
import time
from pathlib import Path

THIS = Path(__file__).resolve()
PROJECT = THIS.parents[2]
SCRIPT = THIS.parent / "make_pretty_multi.py"

SCENES = ["spheres", "random_disjoint", "random_joint", "bird", "cat"]
VARIANTS = ["clean", "no_outliers", "with_outliers"]


def main() -> int:
    if not SCRIPT.exists():
        print(f"ERROR: cannot find {SCRIPT}", file=sys.stderr)
        return 2

    out_dir = PROJECT / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    t_start = time.time()
    for scene in SCENES:
        for variant in VARIANTS:
            t0 = time.time()
            print(f"\n=== {scene} / {variant} " + "=" * 40)
            cmd = [sys.executable, str(SCRIPT),
                   "--scene", scene, "--variant", variant]
            rc = subprocess.call(cmd, cwd=str(PROJECT))
            dt = time.time() - t0
            results.append((scene, variant, rc, dt))
            status = "ok" if rc == 0 else f"FAILED (rc={rc})"
            print(f"--- {scene}/{variant}: {status} in {dt:.1f}s")

    total = time.time() - t_start
    print("\n" + "=" * 60)
    print(f"All combinations finished in {total:.1f}s")
    failed = [(s, v, rc) for s, v, rc, _ in results if rc != 0]
    if failed:
        print(f"  {len(failed)} failed:")
        for s, v, rc in failed:
            print(f"    {s}/{v}  rc={rc}")
        return 1
    print(f"  {len(results)}/{len(results)} succeeded")
    print(f"  output: {out_dir / 'pretty_multi_*.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
