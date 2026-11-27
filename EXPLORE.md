# Step-by-step: How to explore and run the project

This guide walks you through the project so you can run each part and see what it does.

---

## 1. Setup (once)

From the project root:

```bash
cd c:\Users\Recup\Documents\Polimi\Computer_Vision\IACV_Geometric_Primitive_Fitting_3D
pip install -r requirements.txt
```

---

## 2. Run the pipeline step by step

Use the exploration script to run each stage with prints and optional plots:

```bash
python explore_step_by_step.py
```

It will:

1. **Load data** – Read a superquadric point cloud from `superquadrics/` and show its shape.
2. **Build the graph** – Call `initializeGraph(data)` and show neighbourhood stats (degree, radius).
3. **Build patches** – Run `define_patches(G)` and show how many patches and their sizes.
4. **Estimate MSS** – Call `estimateMSS(G, data)` and show the indices that would be used to fit a model.
5. **Optional plot** – If you uncomment the last line, it plots the point cloud and the MSS points in 3D.

You can add `input()` or breakpoints between steps to inspect variables in the debugger.

---

## 3. Generate synthetic data (optional)

To (re)generate the superquadric point clouds with noise and outliers:

```bash
python dataset.py
```

This creates/overwrites files in `superquadrics/` (e.g. `Sphere_clean.txt`, `Elongated_Cylinder_withnoise_0.10.txt`).  
Comment out `plot_point_cloud(...)` and `plt.show()` in `dataset.py` if you don’t want plots.

---

## 4. Run the main script

```bash
python main.py
```

This will:

- Load `superquadrics/Elongated_Cylinder_withnoise_0.10.txt`
- Plot the point cloud (close the window to continue)
- Call `singlemodel_RANSAC(data)` (currently a stub: runs graph + MSS only, no fit yet)

The full RANSAC fit (superquadric fitting + consensus) is still to be implemented in `solvers/singlemodel_GAIN_RANSAC.py`.

---

## 5. Change which file is used

- In **main.py**: set `path = "superquadrics/Sphere_clean.txt"` (or any other file in `superquadrics/`).
- In **explore_step_by_step.py**: set `path = "superquadrics/Sphere_clean.txt"` (or the same path you use in main).

---

## 6. Suggested order to get familiar

1. Run `explore_step_by_step.py` and read the printed output for each step.
2. Open `explore_step_by_step.py` and read the code for each step; optionally add more `print()` or plots.
3. Run `main.py` and see how it loads data and calls the solver.
4. Look at `helper_functions/initialize_graph.py` and `helper_functions/estimateMSS.py` to see how the graph and MSS are built.
5. When ready, implement `fitGeometricModel` and `computeConsensus` in `solvers/singlemodel_GAIN_RANSAC.py` and plug them into `basic_RANSAC` / `singlemodel_RANSAC`.
