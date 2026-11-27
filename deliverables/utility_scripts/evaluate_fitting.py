import numpy as np
import sys
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.spatial.transform import Rotation

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sq_fitting.optimization import fitGeometricModel, superquadric_residual

DATASET_DIR = PROJECT_ROOT / "data"


def signed_power(val, p):
    """Helper function for parametric superquadric generation to preserve signs."""
    return np.sign(val) * (np.abs(val) ** p)

def plot_superquadric_on_ax(ax, points, params, title="Fitted Superquadric", inliers=None):
    """
    Plots the original 3D point cloud and the estimated superquadric surface 
    on a specific matplotlib axis.
    """
    a1, a2, a3, e1, e2, rx, ry, rz, px, py, pz = params
    
    # 1. Generate a grid of angles
    eta, omega = np.mgrid[-np.pi/2:np.pi/2:50j, -np.pi:np.pi:50j]
    
    # 2. Parametric equations for the canonical superquadric
    xc = a1 * signed_power(np.cos(eta), e1) * signed_power(np.cos(omega), e2)
    yc = a2 * signed_power(np.cos(eta), e1) * signed_power(np.sin(omega), e2)
    zc = a3 * signed_power(np.sin(eta), e1)
    
    canonical_points = np.vstack((xc.flatten(), yc.flatten(), zc.flatten()))
    
    # 3. Apply the estimated rotation and translation
    R = Rotation.from_rotvec([rx, ry, rz]).as_matrix()
    
    world_points = R @ canonical_points + np.array([[px], [py], [pz]])
    
    X = world_points[0, :].reshape(xc.shape)
    Y = world_points[1, :].reshape(yc.shape)
    Z = world_points[2, :].reshape(zc.shape)
    
    # 4. Plotting on the provided axis
    if inliers is not None:
        outliers = np.setdiff1d(np.arange(len(points)), inliers)
        ax.scatter(points[inliers, 0], points[inliers, 1], points[inliers, 2], color='red', s=2, alpha=0.5, label='Inliers')
        if len(outliers) > 0:
            ax.scatter(points[outliers, 0], points[outliers, 1], points[outliers, 2], color='gray', s=2, alpha=0.5, label='Outliers')
        ax.legend(markerscale=3, fontsize=8)
    else:
        ax.scatter(points[:, 0], points[:, 1], points[:, 2], color='red', s=2, alpha=0.5)
        
    ax.plot_wireframe(X, Y, Z, color='blue', alpha=0.3)
    
    ax.set_title(title, fontsize=10)
    
    # Equal scaling
    max_range = np.array([X.max()-X.min(), Y.max()-Y.min(), Z.max()-Z.min()]).max() / 2.0
    mid_x = (X.max()+X.min()) * 0.5
    mid_y = (Y.max()+Y.min()) * 0.5
    mid_z = (Z.max()+Z.min()) * 0.5
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    # Hide axis labels for a cleaner grid view
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_zticklabels([])

def parse_superquadric_file(file_path):
    file_path = Path(file_path)
    if not file_path.is_absolute():
        file_path = DATASET_DIR / file_path

    gt_params = {}
    data_points = []
    normals = []
    
    with open(file_path, 'r') as f:
        for line in f:
            raw_line = line.strip()
            if not raw_line: continue
            
            clean_line = raw_line.replace('#', '').strip()
            if "a1 a2 a3" in clean_line:
                parts = clean_line.split('=')[1].strip().split()
                gt_params['a'] = [float(p) for p in parts]
            elif "eps1 eps2" in clean_line:
                parts = clean_line.split('=')[1].strip().split()
                gt_params['e'] = [float(p) for p in parts]
            elif "t_x t_y t_z" in clean_line:
                parts = clean_line.split('=')[1].strip().split()
                gt_params['t'] = [float(p) for p in parts]
            elif "rot_euler_xyz(deg)" in clean_line:
                parts = clean_line.split('=')[1].strip().split()
                gt_params['rot'] = [np.radians(float(p)) for p in parts]
            elif "outliers_percentage" in clean_line or "Superquadric" in clean_line or "x y z" in clean_line:
                continue 
            else:
                try:
                    coords = [float(c) for c in raw_line.split()]
                    # Check for 6 elements (x, y, z, nx, ny, nz)
                    if len(coords) == 6: 
                        data_points.append(coords[:3]) # First 3 are points
                        normals.append(coords[3:])     # Last 3 are normals
                    # Fallback just in case you test older files with 3 elements
                    elif len(coords) == 3: 
                        data_points.append(coords)
                except ValueError: pass

    if all(k in gt_params for k in ['a', 'e', 't', 'rot']):
        # Convert GT Euler to RotVec so we are comparing apples to apples
        gt_rotvec = Rotation.from_euler('xyz', gt_params['rot']).as_rotvec()
        
        # Pack array as: Size(3) + Shape(2) + RotVec(3) + Trans(3)
        gt_array = np.array(gt_params['a'] + gt_params['e'] + gt_rotvec.tolist() + gt_params['t'])
    else:
        gt_array = None
        
    return np.array(data_points), np.array(normals), gt_array

def main():
    paths = ["superquadrics/Sphere/run_00/Sphere_clean.txt", 
             "superquadrics/Smooth_Cushion/run_00/Smooth_Cushion_clean.txt",  
             "superquadrics/Sharp_Cube/run_00/Sharp_Cube_clean.txt",
             "superquadrics/Octahedron/run_00/Octahedron_clean.txt", 
             "superquadrics/Elongated_Cylinder/run_00/Elongated_Cylinder_clean.txt"]
    
    # Create a single figure to hold all subplots (2 rows, 3 columns)
    fig = plt.figure(figsize=(15, 8))
    
    for i, path in enumerate(paths):
        print(f"Loading data from: {path}")
        points, normals, gt_params = parse_superquadric_file(path)
        
        if len(points) == 0:
            print("Error: No points loaded. Check the file path.")
            continue

        print(f"Loaded {points.shape[0]} points.")
        print("Starting optimization...")
        estimated_params = fitGeometricModel(
                                points, 
                                normals, 
                                residual_type="radial", 
                                lambda_size=0.05
                            )

        residuals = superquadric_residual(estimated_params, points)
        mean_error = np.mean(np.abs(residuals))

        # --- RE-ADDED TERMINAL OUTPUT BLOCK ---
        labels = [
            "a1 (Size X)", "a2 (Size Y)", "a3 (Size Z)", 
            "e1 (Shape Z)", "e2 (Shape XY)", 
            "rx (Rotvec X)", "ry (Rotvec Y)", "rz (Rotvec Z)",
            "px (Trans X)", "py (Trans Y)", "pz (Trans Z)"
        ]

        print("\n--- Optimization vs Ground Truth ---")
        if gt_params is not None:
            print(f"{'Parameter':<20} | {'Estimated':<10} | {'True':<10} | {'Abs Error':<10}")
            print("-" * 58)
            for j in range(11):
                est = estimated_params[j]
                true_val = gt_params[j]
                err = abs(est - true_val)
                print(f"{labels[j]:<20} | {est:<10.4f} | {true_val:<10.4f} | {err:<10.4f}")
        else:
            for j in range(11):
                print(f"{labels[j]:<20} : {estimated_params[j]:.4f}")

        print("-" * 58)
        print(f"Mean Algebraic Error on Points: {mean_error:.6f}")
        print("_" * 58)
        print("\n\n")
        # --------------------------------------

        # Add a 3D subplot for this specific shape
        ax = fig.add_subplot(2, 3, i + 1, projection="3d")
        
        # Clean up the filename for the plot title
        file_name = path.split('/')[-1].replace('_clean.txt', '')
        
        plot_superquadric_on_ax(ax, points, estimated_params, title=f"{file_name}\nError: {mean_error:.4f}")

    # Adjust layout so subplots don't overlap, then show them all at once
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()