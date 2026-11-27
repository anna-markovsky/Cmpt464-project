"""run_all_stl_pretty.py

Sweep `run_sequential_stl_pretty.py` across every STL in the cases folder.

How it works
------------
`run_sequential_stl_pretty.py` is invoked as a subprocess for each STL
file discovered, passing the filename as an argument (e.g., `--37384`).

Usage
-----
Just run:

    python src/runnable/run_all_stl_pretty.py

By default it auto-discovers every `*.stl` under `3D_cases/`. Override
manually by editing the STL_FILES list below.

Outputs land in `experiments/figure_results/pretty/pretty_stl__<stem>.png`.
"""
from __future__ import annotations
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "run_sequential_stl_pretty.py"
SRC_DIR = HERE.parent
CASES_DIR = SRC_DIR / "data" / "stl_files"

# --- Which STLs to render -------------------------------------------------
# Set to a list of bare filenames (e.g. ["131969.stl", "37384.stl"]) to
# restrict the sweep. Leave as None to auto-discover every *.stl in
# CASES_DIR.
STL_FILES = None


def discover_stl_files():
    if STL_FILES is not None:
        return [CASES_DIR / name for name in STL_FILES]
    return sorted(CASES_DIR.glob("*.stl"))


def main() -> int:
    if not TEMPLATE.exists():
        print(f"ERROR: {TEMPLATE} not found", file=sys.stderr)
        return 1

    stl_paths = discover_stl_files()
    if not stl_paths:
        print(f"ERROR: no STL files found in {CASES_DIR}", file=sys.stderr)
        return 1

    failures = []
    for stl_path in stl_paths:
        if not stl_path.exists():
            print(f"  SKIP {stl_path.name}: not found at {stl_path}")
            continue
        print(f"\n========== {stl_path.name} ==========")
        try:
            rc = subprocess.call([sys.executable, str(TEMPLATE), f"--{stl_path.stem}"])
            if rc != 0:
                print(f"  FAILED (exit {rc}) on {stl_path.name}")
                failures.append((stl_path.name, f"exit {rc}"))
        except Exception as e:
            print(f"  FAILED (error {e}) on {stl_path.name}")
            failures.append((stl_path.name, str(e)))

    print("\n========== done ==========")
    if failures:
        print(f"{len(failures)} failure(s):")
        for name, why in failures:
            print(f"  - {name}: {why}")
        return 2
    print("All STLs rendered.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
