"""run_all_pretty.py

Sweep `run_sequential_synthetic_pretty.py` across a list of
(`scene`, `variant`) combos. Patches both `DATASET = "..."` and
`CASE_NOISE = "..."` logic is handled dynamically by passing the
dataset name as a CLI argument.

By default it auto-discovers every `*.txt` under `src/data/superquadrics_multi/`.
Override manually by passing arguments (e.g. `--bird_clean`).
"""
from __future__ import annotations
import subprocess
import sys
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "run_sequential_synthetic_pretty.py"
SRC_DIR = HERE.parent
DATA_ROOT = SRC_DIR / "data" / "superquadrics_multi"


def discover_datasets():
    datasets = []
    for arg in sys.argv[1:]:
        if arg.startswith("--"):
            ds = arg[2:]
            if not ds.endswith(".txt"):
                ds += ".txt"
            datasets.append(ds)
    
    if datasets:
        return datasets

    if DATA_ROOT.exists():
        for path in DATA_ROOT.rglob("*.txt"):
            datasets.append(path.name)
            
    return sorted(list(set(datasets)))


def main() -> int:
    if not TEMPLATE.exists():
        print(f"ERROR: {TEMPLATE} not found", file=sys.stderr)
        return 1

    datasets = discover_datasets()
    if not datasets:
        print(f"ERROR: no datasets found in {DATA_ROOT}", file=sys.stderr)
        return 1

    failures = []
    for ds_name in datasets:
        # Infer the base folder name
        base = re.sub(r"_(clean|noise_\d+\.\d+|with_outliers|no_outliers)\.txt$", "", ds_name)
        
        path_in_subfolder = DATA_ROOT / base / ds_name
        path_in_root = DATA_ROOT / ds_name
        
        print(f"\n========== {ds_name} ==========")
        
        if not path_in_subfolder.exists() and not path_in_root.exists():
            print(f"  SKIP {ds_name}: .txt data file not found (folder might only contain a .json file)")
            continue

        try:
            rc = subprocess.call([sys.executable, str(TEMPLATE), f"--{ds_name}"])
            if rc != 0:
                print(f"  FAILED (exit {rc}) on {ds_name}")
                failures.append((ds_name, f"exit {rc}"))
        except Exception as e:
            print(f"  FAILED (error {e}) on {ds_name}")
            failures.append((ds_name, str(e)))

    print("\n========== done ==========")
    if failures:
        print(f"{len(failures)} failure(s):")
        for ds, why in failures:
            print(f"  - {ds}: {why}")
        return 2
    print("All requested combinations rendered.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
