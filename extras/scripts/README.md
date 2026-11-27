# Figure-generation scripts

Standalone scripts used to render every figure in `extras/report/` and
`extras/presentation/`. Each one writes its output into the
locations the report and the deck expect, so a single run refreshes
all the consumers.

| Script | What it produces | Output paths |
|---|---|---|
| `render_all_stls.py` | Per-mesh `<id>__comparison.png` panels in the *Figure 27* style (inliers blue, outliers red, SQ surface samples in light). One panel per fitted primitive with title `Inliers: N \| Err: M`. | `figures/`, `extras/report/Images/`, `extras/presentation/figs/` |
| `render_all_stls_budget.py` | Same as above but with a `--quick` / `--full` switch (full uses `m=300`, `n_points=2000`, ~30–90 s/mesh; quick uses `m=40`, `n_points=700`, ~10 s/mesh). Use the full preset on a developer laptop to make the figure match Table 6 exactly. | same |
| `make_stage_waterfall.py` | `Images/Sequential/A2_stage_waterfall.png` — the bar+running-min plot of the staged grid search progression used in §8 of the report. | `extras/report/Images/Sequential/` |
| `make_ablation.py` | Per-shape error bar chart of the top-5 optimizer configurations (Sphere, Cushion, Sharp Cube, Octahedron, Cylinder). | `outputs/deck_images/eval_ablation_clean.png` (deck) |
| `make_noise_ablation.py` | F1 / algebraic-error vs σ_noise line plots used in the deck. | same |
| `make_visuals.py` | The four `concept_*.png` schematics and the dataset grids used in §5 of the report and the deck. | `outputs/deck_images/` |

## Prerequisites

```bash
pip install -e .          # installs the sq_fitting package
pip install matplotlib numpy scipy joblib PyMaxflow numpy-stl
```

## Typical workflow

```bash
cd extras/scripts

# Concept schematics for the deck (cheap, no fitting)
python make_visuals.py

# Stage-progress plot for the report
python make_stage_waterfall.py

# 10-mesh figure for §9.3 in the report (reduced budget, ~10 s/mesh)
python render_all_stls.py

# Same figure but at full budget so the visuals match Table 6 (~30-90 s/mesh)
python render_all_stls_budget.py             # all 10 meshes, full budget
python render_all_stls_budget.py --quick     # reduced budget
python render_all_stls_budget.py 488050      # single mesh, full budget
```

All scripts assume they are run from anywhere inside the project — they
locate the repo root from their own absolute path. The Python search
path is set to include `src/`, so `from sq_fitting import …` works
without an editable install if the working directory is sane.
