## Geometric driven primitive fitting 3D

This project focuses on improving an existing method for robust primitive fitting (GAIR-RANSAC) by adding stronger geometric rules and testing them on 3D point cloud data. We enhanced the RANSAC-based fitting approach by improving how inliers are refined using new constraints (such as radial residuals, adaptive coherency graphs, density pre-filtering, and competitive reassignment) to prevent shapes from being geometrically incorrect or over-extending.

---

## Project structure

The code provided for evaluation is organized inside this folder, structured as follows:

- **`sq_fitting/`**: The core Python package implementing the extended GAIR-RANSAC pipeline.
  - `solvers.py`: Contains the main RANSAC algorithms (`singlemodel_RANSAC`, `sequential_RANSAC`) and post-extraction refinement steps (`competitive_reassignment`, `primitive_fission`).
  - `optimization.py`: Superquadric formulations, residuals (algebraic and radial), and the `fitGeometricModel` Levenberg-Marquardt optimizer.
  - `graph.py`: Neighbourhood graph initialization, normal estimation, and MSS patch creation.
  - `visualization.py` / `sampling.py` / `math.py`: Helpers for rendering, sampling surfaces, and metrics.

- **`runnable/`**: Executable scripts to test the pipeline on the provided datasets.
  - `run_single_synthetic.py`: Fits a single superquadric to synthetic single-shape point clouds, producing comparison and surface figures.
  - `run_sequential_synthetic.py`: Runs the complete sequential RANSAC pipeline on synthetic multi-primitive datasets.
  - `run_sequential_synthetic_pretty.py`: Similar to above, but generates a side-by-side comparative 3D render of the extracted primitives versus the ground truth.
  
- **`data/`**: Contains the point clouds, annotations, and generated real-world/synthetic data used for testing.

- **`utility_scripts/`**: Contains standalone utility and auxiliary scripts that have been used for evaluating the quality of the algorithm truought the development of the project. *Notice*, all synthetic dataset needs to be restored before running on any of the scripts in this folder.


---

## How to run

1. **Setup the environment**:
   Install the required dependencies.
   ```bash
   pip install -r requirements.txt
   ```

2. **Run on Synthetic Data**:
   Since the pre-generated synthetic datasets are mostly not included in the delivery, you must first generate them. Navigate to the `runnable/` folder and execute the generator scripts:
   ```bash
   cd runnable
   python generate_single_model.py
   ```
   The project also includes pre-configured presets for synthetic multi-models. To load the existing synthetic multi-model presets, launch the GUI by running
   a. Launch the generator script:
   ```bash
   python generate_multi_model.py
   ```
   Inside the graphical interface, type the name of the preset, click LOAD JSON, and then press SAVE DATASET. Presets are: bird, cat, random_joint, spheres. Files for random_disjoint are already included pre-generated.

   Once the data is generated, you can run the extraction pipeline:
    For single-model datasets:
   ```bash
   python run_single_synthetic.py --shape Sphere
   # OR run a noise sweep for a specific shape
   python run_single_synthetic.py --shape Sphere --noise-sweep
   # OR run all shapes and noise levels
   python run_single_synthetic.py --all
   ```

   For multi-model datasets:
   ```bash
   Usage: python run_sequential_synthetic_pretty.py --<dataset_name> --<variant>
   # OR run the sweep over all multi-model datasets
   python run_all_synthetic_pretty.py
   ```
   If no dataset_name is specify it will run the default random_disjoint data that already comes in the data/superquadrics_multi folder.
   Data variants are:
    - clean (default)
    - no_outliers (has 10% noise applied to the data points)
    - with_outliers

3. **Run on Real Models (STL)**:
   For testing real models, load your target `.stl` files into the `data/stl_files/` directory. Then, from the `runnable/` folder, execute the provided STL scripts 
   ```bash
   python run_sequential_stl_pretty.py --<stl_name>
   # OR run the sweep over all stl datasets
   python run_all_stl_pretty.py
   ```
   Model 37384 (squirrel) is already loaded in the data/stl_files folder.