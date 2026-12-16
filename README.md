> Project Note: this was cloned from [the original repo.](https://github.com/JasminSpinetto/IACV_Geometric_Primitive_Fitting_3D)

To run the code enter the following command: python src/runnable/run_sequential_ply.py
The project directory containing our added code is under sq_fitting and src/runnable/run_sequential_ply.py. Point clouds are located in src/data/ply_files. To test the code, rename the point cloud to "surface_points.ply". 

<div align="center">

# Geometric-Aware Inlier Refinement for Robust 3D Primitive Fitting
**Turning noisy point clouds into clean, editable geometric solids — even when the data is sharp-edged, overlapping, or 30% outliers.**

Extensions to **GAIR-RANSAC** (STAG 2025) for robust superquadric decomposition of real 3D data.

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?logo=scipy&logoColor=white)](https://scipy.org/)
[![Graph-Cut](https://img.shields.io/badge/Solver-PyMaxflow-0F766E)](https://github.com/pmneila/PyMaxflow)
[![Venue](https://img.shields.io/badge/Based%20on-STAG%202025-1B2A4E)](https://diglib.eg.org/handle/10.2312/stag20251422)

Politecnico di Milano — Image Analysis and Computer Vision
</div>

<table>
<tr>
<td width="50%"><img src="readme_images/pretty_multi__random_disjoint_clean.png" alt="Multi-model synthetic recovery"/></td>
<td width="50%"><img src="readme_images/pretty_stl_131969.png" alt="Real STL mesh decomposition"/></td>
</tr>
<tr>
<td align="center"><sub>Four free-form primitives recovered from a synthetic scene</sub></td>
<td align="center"><sub>A real Thingi10K mesh decomposed into superquadrics</sub></td>
</tr>
</table>

---

## 🎯 What this project does

A **superquadric** is a single implicit equation with 11 parameters that morphs between spheres, ellipsoids, cubes, octahedra, cylinders and bipyramids. That makes it a compact, expressive vocabulary for describing the *parts* of an object — ideal for robotics, reverse engineering and scene understanding, where you want **"three boxes and a cylinder,"** not a million raw points.

The hard part is robustness. Real `RealSense` and `Thingi10K` data carry noise, outliers and overlapping structures, and plain least-squares fitting collapses. We build on **GAIR-RANSAC**, which casts inlier selection as a globally-optimal **graph-cut** problem, and extend it with six targeted changes that push it into the difficult regime of sharp shapes, touching objects and heavy noise — holding a **single parameter set from clean data all the way to 30% outliers**.

> **Try it live and rotate the actual fitted point clouds in your browser →** [**juanmigutierrez.github.io/superquadric-fitting.html**](https://juanmigutierrez.github.io/superquadric-fitting.html)

---

## 🧩 The pipeline

<div align="center">
<img src="readme_images/concept_pipeline.png" width="90%" alt="Pipeline overview"/>
<br><sub><b>Orange</b> = new graph-side ingredients · <b>Green</b> = post-extraction global refinement</sub>
</div>

The data is turned into a neighbourhood graph with estimated normals; minimal sample sets seed superquadric fits; a graph-cut selects a globally-optimal inlier set; and a global refinement stage reassigns points and corrects drift before the next primitive is extracted.

---

## 🚀 Six improvements over the paper

Each change targets a specific failure mode observed on real data.

| # | Improvement | What it fixes |
|---|-------------|---------------|
| **1** | **Radial (Solina) residual** | The paper's algebraic residual blows up for sharp shapes (eps < 0.3). Ours cancels the blow-up, widening the admissible range from **[0.3, 1.3] -> [0.1, 1.9]** — cubes, bricks and octahedra become fittable. |
| **2** | **Adaptive normal-coherency cut** | The paper shatters cubes at their corners. We cut an edge only where both sides are *locally smooth* and flag contact-face edges — keeping solids intact while still separating touching objects. |
| **3** | **Local-K MSS + PCA pose** | Sample minimal sets from a *local* patch neighbourhood, reject coplanar samples via an SVD check, and seed the pose from PCA. Fits converge in **2–3x fewer iterations**. |
| **4** | **Hardened pairwise term** | A coherency floor and an inlier gate on the implicit error close an exploit where a stretched superquadric fakes a low residual while missing the surface. |
| **5** | **Competitive Chamfer reassignment** | After extraction, every point is reassigned to its nearest primitive surface and the fits are refreshed — correcting sequential-RANSAC drift. A **fission** step splits a primitive that wrongly merged two objects. |
| **6** | **Density-based outlier pre-filter** | Removes sparse "bridge" points that let consensus walk between objects, so one eps setting holds **from clean data up to 30% noise**. |

### Why the radial residual matters

<div align="center">
<img src="readme_images/concept_radial_vs_algebraic.png" width="68%" alt="Radial vs algebraic residual"/>
<br><sub>The algebraic residual diverges below eps = 0.3, hiding sharp shapes from the fitter. The radial residual stays well-conditioned across the full range.</sub>
</div>

---

## 📊 Results

The pipeline runs with **one parameter set** across every scene below.

<table>
<tr>
<td width="50%"><img src="readme_images/single_Sphere_noise_0.30_fit.png" alt="Sphere under 30% noise"/><br><sub><b>Single model, 30% outliers</b> — radius recovered within ~1% of ground truth.</sub></td>
<td width="50%"><img src="readme_images/eval_noise_clean.png" alt="F1 vs noise"/><br><sub><b>Robustness sweep</b> — F1 degrades gracefully up to sigma = 0.30 across five shapes.</sub></td>
</tr>
</table>

### Real meshes (Thingi10K)

<table>
<tr>
<td width="50%"><img src="readme_images/pretty_stl_1344040.png" alt="STL 1344040"/><br><sub>Mushroom-like mesh — cap, neck and body, no per-mesh tuning.</sub></td>
<td width="50%"><img src="readme_images/pretty_stl_37384.png" alt="STL 37384"/><br><sub>Articulated CAD part — fits respect the high-curvature boundaries.</sub></td>
</tr>
</table>

A full gallery of synthetic scenes, noise sweeps and all 10 real meshes lives in [`src/experiments/figure_results/`](src/experiments/figure_results/) and the [presentation deck](extras/presentation/presentation.pdf).

---

## 💼 Where robust primitive fitting pays off

- **Robotic grasping** — a gripper plans far better against *"a cylinder here, a box there"* than against a raw cloud. Superquadrics give collision-friendly, graspable volumes.
- **Reverse engineering / CAD** — turn a 3D scan of a part into a small set of *editable parametric solids*, the first step from scan to manufacturable model.
- **Scene understanding** — compact, part-level abstractions are cheap to store, match and reason over for AR, mapping and simulation.
- **Sensor-grade robustness** — holding one parameter set from clean data to 30% noise means it survives real `RealSense` captures, not just synthetic benchmarks.

---

## ⚡ Quick start

> Project Note: Open3D is used to import the .ply file. Open3D isn't available on Python 3.15 (the latest version). A workaround is to use pyenv (or pyenv-win on Windows) to download and switch to an older version of Python (3.14).

```bash
git clone https://github.com/anna-markovsky/Cmpt464-project
cd IACV_Geometric_Primitive_Fitting_3D
pip install -r requirements.txt        # numpy, scipy, matplotlib, plotly
pip install PyMaxflow                  # graph-cut solver
pip install -e .                       # installs the sq_fitting package (Project Note: also Open3D)
```

Generate data, then run the sequential multi-model fitter:

```bash
python src/runnable/generate_multi_model.py        # synthesize multi-shape scenes
python src/runnable/run_sequential_synthetic.py    # fit synthetic scenes
python src/runnable/run_sequential_stl.py          # fit real Thingi10K meshes
```

Pretty, publication-quality renders:

```bash
python src/runnable/run_all_synthetic_pretty.py
python src/runnable/run_all_stl_pretty.py
```

---

## 📁 Repository layout

| Path | Contents |
|------|----------|
| [`src/sq_fitting/`](src/sq_fitting/) | Core library — geometry, graph, sampling, optimization, solvers, visualization |
| [`src/runnable/`](src/runnable/) | Entry points for generating data and running single / multi-model / STL fitting |
| [`src/data/`](src/data/) | Synthetic superquadric scenes + 10 real Thingi10K STL meshes |
| [`src/experiments/`](src/experiments/) | Grid searches, ablations and rendered result figures |
| [`test_functions/`](test_functions/) | Evaluation, grid-search and plotting scripts |
| [`extras/`](extras/) | Reference papers, presentation deck, report, and the interactive blog page |

---

## 📚 References & credits

- **GAIR-RANSAC** — Ferraris, Leveni, Baieri, Maggioli, Melzi & Magri, *Smalltalk on Graphics (STAG) 2025*. The framework this work extends.
- **Superquadric recovery** — Solina & Bajcsy, *IEEE TPAMI*, 1990. Origin of the radial residual and volume penalty.
- **Graph-Cut RANSAC** — Barath & Matas, *CVPR 2018*. Graph-cut local optimization for robust model fitting.

Original papers are included under [`extras/paper/`](extras/paper/).

**Authors:** Miguel Gutierrez · Matteo Paoli · Jasmin Spinetto
**Advisors:** Prof. Luca Magri · Prof. Vincenzo Caglioti
Politecnico di Milano — Image Analysis and Computer Vision, 2026
