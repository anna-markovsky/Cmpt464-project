import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import json
from matplotlib.widgets import Slider, Button, RadioButtons, TextBox
from scipy.spatial.transform import Rotation
from pathlib import Path

# Make the sq_fitting package importable when running this script directly
# (e.g. `python generate_multi_model.py` from the runnable/ folder).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sq_fitting.sampling import sample_superquadric_point_cloud_with_normals, add_noise_and_outliers

def apply_specific_pose(points, normals, t, euler):
    """Applies a specific rotation and translation to points and normals."""
    rot = Rotation.from_euler('xyz', euler, degrees=True)
    R = rot.as_matrix()
    
    transformed_points = points @ R.T + np.array(t)
    transformed_normals = normals @ R.T if normals is not None else None
    
    return transformed_points, transformed_normals

def save_multi_points(filename, points, normals, labels, outlier_perc=0.0):
    """Saves the composite point cloud to a text file."""
    if points.size == 0:
        print("Warning: Attempted to save an empty scene.")
        return

    points = np.asarray(points, dtype=float)
    normals = np.asarray(normals, dtype=float)
    labels = np.asarray(labels, dtype=int)
    
    data_to_save = np.hstack([points, normals, labels])
    
    header = (
        f"# Multi-Shape Superquadric Scene\n"
        f"# total_points = {data_to_save.shape[0]}\n"
        f"# outliers_percentage = {outlier_perc:.6f}\n"
        f"# x y z nx ny nz instance_id"
    )
    
    np.savetxt(
        filename, data_to_save,
        fmt=["%.6f", "%.6f", "%.6f", "%.6f", "%.6f", "%.6f", "%d"],
        header=header, comments=""
    )
    print(f"\n[SUCCESS] Multi-shape scene saved to '{filename}'")

def signed_power(val, power):
    """Helper for superquadric parametric equations."""
    return np.sign(val) * (np.abs(val) ** power)

def get_superquadric_surface(a1, a2, a3, eps1, eps2, resolution=40):
    """Generates X, Y, Z parametric grids for plotting a solid surface."""
    # Create a grid of angles
    eta = np.linspace(-np.pi / 2, np.pi / 2, resolution)
    omega = np.linspace(-np.pi, np.pi, resolution)
    eta, omega = np.meshgrid(eta, omega)

    # Parametric equations
    cos_eta, sin_eta = np.cos(eta), np.sin(eta)
    cos_omega, sin_omega = np.cos(omega), np.sin(omega)

    X = a1 * signed_power(cos_eta, eps1) * signed_power(cos_omega, eps2)
    Y = a2 * signed_power(cos_eta, eps1) * signed_power(sin_omega, eps2)
    Z = a3 * signed_power(sin_eta, eps1)

    return X, Y, Z

def transform_surface(X, Y, Z, scale, t, euler):
    """Applies scale, rotation, and translation to X, Y, Z coordinate grids."""
    # 1. Scale
    X, Y, Z = X * scale, Y * scale, Z * scale

    # 2. Flatten the grids to a list of 3D points
    shape = X.shape
    points = np.vstack([X.flatten(), Y.flatten(), Z.flatten()]).T

    # 3. Rotate and Translate
    rot = Rotation.from_euler('xyz', euler, degrees=True)
    R = rot.as_matrix()
    transformed = points @ R.T + np.array(t)

    # 4. Reshape back into 2D grids for plot_surface
    X_new = transformed[:, 0].reshape(shape)
    Y_new = transformed[:, 1].reshape(shape)
    Z_new = transformed[:, 2].reshape(shape)

    return X_new, Y_new, Z_new
    

class SuperquadricEditor:
    def __init__(self, scene_composition, output_dir):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        self.library = scene_composition
        self.instances = []
        self.active_idx = None
        
        self.btns = []
        self.counter_texts = []
        
        print("Pre-calculating canonical shapes (Caching)...")
        for config in self.library:
            pts, norms = sample_superquadric_point_cloud_with_normals(
                config["a1"], config["a2"], config["a3"], 
                config["eps1"], config["eps2"], n_points=2000
            )
            config["base_pts"] = pts
            config["base_norms"] = norms
            config["count"] = 0 
            
        self.setup_ui()
        self.full_redraw()

    def setup_ui(self):
        self.fig = plt.figure(figsize=(20, 10))
        self.fig.canvas.manager.set_window_title('Dynamic Superquadric Dataset Editor')
        
        # 3D Plot Area
        self.ax = self.fig.add_axes([0.35, 0.25, 0.6, 0.7], projection='3d')
        
        # --- UI: Shape Counters (Two-Column Layout) ---
        self.fig.text(0.02, 0.90, "Shape Inventory:", fontsize=12, fontweight='bold')
        for i, config in enumerate(self.library):
            # Split the 13 shapes into two columns (7 items per column)
            col = i // 7
            row = i % 7
            
            x_base = 0.02 if col == 0 else 0.20
            y_pos = 0.85 - (row * 0.045)
            
            ax_minus = plt.axes([x_base, y_pos, 0.02, 0.035])
            btn_minus = Button(ax_minus, '-')
            btn_minus.on_clicked(lambda event, idx=i: self.remove_instance(idx))
            self.btns.append(btn_minus)
            
            # Truncate very long names slightly so they fit cleanly
            display_name = config['name'][:14] + '.' if len(config['name']) > 14 else config['name']
            txt = self.fig.text(x_base + 0.025, y_pos + 0.01, f"{display_name}: {config['count']}", fontsize=9)
            self.counter_texts.append(txt)
            
            ax_plus = plt.axes([x_base + 0.14, y_pos, 0.02, 0.035])
            btn_plus = Button(ax_plus, '+')
            btn_plus.on_clicked(lambda event, idx=i: self.add_instance(idx))
            self.btns.append(btn_plus)

        # --- UI: Instance Selector (Compact Prev/Next) ---
        self.fig.text(0.02, 0.40, "Active Instance:", fontsize=11, fontweight='bold')
        self.txt_active_inst = self.fig.text(0.12, 0.36, "(Empty Scene)", fontsize=10, ha='center')
        
        ax_prev = plt.axes([0.02, 0.34, 0.04, 0.04])
        self.btn_prev = Button(ax_prev, '<')
        self.btn_prev.on_clicked(self.select_prev)
        
        ax_next = plt.axes([0.18, 0.34, 0.04, 0.04])
        self.btn_next = Button(ax_next, '>')
        self.btn_next.on_clicked(self.select_next)

        # =========================================================
        # --- UI: Sliders & TextBoxes ---
        # =========================================================
        
        # TRANSLATION
        ax_tx = plt.axes([0.4, 0.15, 0.4, 0.02])   # Shrunk width from 0.5 to 0.4
        ax_txt_tx = plt.axes([0.82, 0.15, 0.05, 0.03]) # New Text Box next to it
        self.sl_tx = Slider(ax_tx, 'Trans X', -6.0, 6.0, valinit=0.0)
        self.txt_tx = TextBox(ax_txt_tx, '', initial='0.0')

        ax_ty = plt.axes([0.4, 0.11, 0.4, 0.02])
        ax_txt_ty = plt.axes([0.82, 0.11, 0.05, 0.03])
        self.sl_ty = Slider(ax_ty, 'Trans Y', -6.0, 6.0, valinit=0.0)
        self.txt_ty = TextBox(ax_txt_ty, '', initial='0.0')

        ax_tz = plt.axes([0.4, 0.07, 0.4, 0.02])
        ax_txt_tz = plt.axes([0.82, 0.07, 0.05, 0.03])
        self.sl_tz = Slider(ax_tz, 'Trans Z', -6.0, 6.0, valinit=0.0)
        self.txt_tz = TextBox(ax_txt_tz, '', initial='0.0')
        
        # ROTATION
        ax_rx = plt.axes([0.08, 0.25, 0.12, 0.02]) # Shrunk width from 0.15 to 0.12
        ax_txt_rx = plt.axes([0.22, 0.25, 0.05, 0.03]) 
        self.sl_rx = Slider(ax_rx, 'Rot X', -180.0, 180.0, valinit=0.0)
        self.txt_rx = TextBox(ax_txt_rx, '', initial='0.0')

        ax_ry = plt.axes([0.08, 0.20, 0.12, 0.02])
        ax_txt_ry = plt.axes([0.22, 0.20, 0.05, 0.03])
        self.sl_ry = Slider(ax_ry, 'Rot Y', -180.0, 180.0, valinit=0.0)
        self.txt_ry = TextBox(ax_txt_ry, '', initial='0.0')

        ax_rz = plt.axes([0.08, 0.15, 0.12, 0.02])
        ax_txt_rz = plt.axes([0.22, 0.15, 0.05, 0.03])
        self.sl_rz = Slider(ax_rz, 'Rot Z', -180.0, 180.0, valinit=0.0)
        self.txt_rz = TextBox(ax_txt_rz, '', initial='0.0')

        # SCALE
        ax_scale = plt.axes([0.08, 0.10, 0.12, 0.02])
        ax_txt_scale = plt.axes([0.22, 0.10, 0.05, 0.03])
        self.sl_scale = Slider(ax_scale, 'Scale', 0.1, 3.0, valinit=1.0)
        self.txt_scale = TextBox(ax_txt_scale, '', initial='1.0')

        # Map Sliders to their respective TextBoxes for easy updating
        self.slider_text_pairs = [
            (self.sl_tx, self.txt_tx), (self.sl_ty, self.txt_ty), (self.sl_tz, self.txt_tz),
            (self.sl_rx, self.txt_rx), (self.sl_ry, self.txt_ry), (self.sl_rz, self.txt_rz),
            (self.sl_scale, self.txt_scale)
        ]

        # Register Slider Events
        for sl, txt_box in self.slider_text_pairs:
            sl.on_changed(self.on_slider_change)
            # Register Text Box 'Enter' key press to update the slider
            txt_box.on_submit(lambda text, s=sl: self.on_text_submit(text, s))

        # =========================================================

        # --- UI: Camera View Buttons (Top of the plot) ---
        ax_view_x = plt.axes([0.45, 0.92, 0.08, 0.04])
        self.btn_view_x = Button(ax_view_x, 'View X')
        self.btn_view_x.on_clicked(self.set_view_x)

        ax_view_y = plt.axes([0.55, 0.92, 0.08, 0.04])
        self.btn_view_y = Button(ax_view_y, 'View Y')
        self.btn_view_y.on_clicked(self.set_view_y)

        ax_view_z = plt.axes([0.65, 0.92, 0.08, 0.04])
        self.btn_view_z = Button(ax_view_z, 'View Z')
        self.btn_view_z.on_clicked(self.set_view_z)

        # --- UI: Save Name Text Box ---
        ax_box = plt.axes([0.25, 0.02, 0.15, 0.05])
        self.text_box = TextBox(ax_box, 'Name: ', initial='my_scene')

        # --- UI: Save Button ---
        ax_save = plt.axes([0.02, 0.02, 0.15, 0.05])
        self.btn_save = Button(ax_save, 'Save Dataset', color='lightgreen')
        self.btn_save.on_clicked(self.save_dataset)

        # --- UI: Load Button (NEW) ---
        ax_load = plt.axes([0.45, 0.02, 0.10, 0.05])
        self.btn_load = Button(ax_load, 'Load JSON', color='lightblue')
        self.btn_load.on_clicked(self.load_scene)

    def add_instance(self, shape_idx):
        config = self.library[shape_idx]
        config["count"] += 1
        
        inst_name = f"{config['name']}_{config['count']}"
        self.instances.append({
            "name": inst_name,
            "type_idx": shape_idx,
            "t": [0.0, 0.0, 0.0],
            "euler": [0.0, 0.0, 0.0],
            "scale": 1.0  # Valore di scala di default per le nuove forme
        })
        
        self.counter_texts[shape_idx].set_text(f"{config['name']}: {config['count']}")
        self.active_idx = len(self.instances) - 1
        
        self.update_active_label()
        self.sync_sliders_to_active()
        self.full_redraw()

    def remove_instance(self, shape_idx):
        config = self.library[shape_idx]
        if config["count"] <= 0: return
            
        for i in range(len(self.instances) - 1, -1, -1):
            if self.instances[i]["type_idx"] == shape_idx:
                del self.instances[i]
                break
                
        config["count"] -= 1
        self.counter_texts[shape_idx].set_text(f"{config['name']}: {config['count']}")
        self.active_idx = len(self.instances) - 1 if self.instances else None
            
        self.update_active_label()
        self.sync_sliders_to_active()
        self.full_redraw()

    def update_active_label(self):
        """Updates the text showing which instance is currently selected."""
        if not self.instances:
            self.txt_active_inst.set_text("(Empty Scene)")
        else:
            inst_name = self.instances[self.active_idx]["name"]
            self.txt_active_inst.set_text(f"{inst_name} ({self.active_idx + 1}/{len(self.instances)})")
        self.fig.canvas.draw_idle()

    def select_prev(self, event):
        if not self.instances: return
        self.active_idx = (self.active_idx - 1) % len(self.instances)
        self.update_active_label()
        self.sync_sliders_to_active()
        self.full_redraw() # Or self.update_plot()

    def select_next(self, event):
        if not self.instances: return
        self.active_idx = (self.active_idx + 1) % len(self.instances)
        self.update_active_label()
        self.sync_sliders_to_active()
        self.full_redraw() # Or self.update_plot()

    def sync_sliders_to_active(self):
        sliders = [self.sl_tx, self.sl_ty, self.sl_tz, self.sl_rx, self.sl_ry, self.sl_rz, self.sl_scale]
        for sl in sliders:
            sl.eventson = False
            
        if self.active_idx is not None and self.instances:
            inst = self.instances[self.active_idx]
            self.sl_tx.set_val(inst["t"][0])
            self.sl_ty.set_val(inst["t"][1])
            self.sl_tz.set_val(inst["t"][2])
            self.sl_rx.set_val(inst["euler"][0])
            self.sl_ry.set_val(inst["euler"][1])
            self.sl_rz.set_val(inst["euler"][2])
            self.sl_scale.set_val(inst["scale"])
        else:
            for sl in sliders[:-1]: sl.set_val(0.0)
            self.sl_scale.set_val(1.0) # La scala di default è 1

        for sl in sliders:
            sl.eventson = True

    def on_slider_change(self, val):
        if self.active_idx is None or not self.instances: return
            
        inst = self.instances[self.active_idx]
        
        # Track if rotation or scale actually changed
        old_scale = inst.get("scale", 1.0)
        old_euler = inst.get("euler", [0.0, 0.0, 0.0])
        
        inst["t"] = [self.sl_tx.val, self.sl_ty.val, self.sl_tz.val]
        inst["euler"] = [self.sl_rx.val, self.sl_ry.val, self.sl_rz.val]
        inst["scale"] = self.sl_scale.val
        
        # Flag if we need to do the heavy matrix math, or just simple translation
        if old_scale != inst["scale"] or old_euler != inst["euler"]:
            inst["needs_recompute"] = True
            
        self.fast_update()
    
    def on_text_submit(self, text, slider):
        """Called when you hit 'Enter' inside a number text box."""
        try:
            val = float(text)
            # Clip the value to the slider's minimum and maximum bounds
            val = max(min(val, slider.valmax), slider.valmin)
            slider.set_val(val) # This automatically triggers on_slider_change!
        except ValueError:
            # If the user typed gibberish (like "abc"), just reset the text box to the slider's current value
            for sl, txt_box in self.slider_text_pairs:
                if sl == slider:
                    txt_box.set_val(f"{sl.val:.2f}")

    def full_redraw(self):
        """Rebuilds the entire scene using a low-res display proxy."""
        self.ax.clear()
        self.ax.set_title("Scene Editor (Use [+] to add shapes)")
        self.ax.set_xlim(-6, 6)
        self.ax.set_ylim(-6, 6)
        self.ax.set_zlim(-6, 6)
        self.ax.set_xlabel('X')
        self.ax.set_ylabel('Y')
        self.ax.set_zlabel('Z')

        self.plot_objects = [] 
        
        if not self.instances:
            self.fig.canvas.draw_idle()
            return

        colors = ['blue', 'orange', 'green', 'red', 'purple', 'brown', 'cyan', 'magenta']

        for i, inst in enumerate(self.instances):
            config = self.library[inst["type_idx"]]
            scaled_pts = config["base_pts"] * inst["scale"]
            pts, _ = apply_specific_pose(scaled_pts, config["base_norms"], inst["t"], inst["euler"])
            
            # --- OPTIMIZATION: Viewport Decimation ---
            # Calculate the step size needed to reduce the array to roughly 300 points
            step_size = max(1, len(pts) // 300)
            disp_pts = pts[::step_size] 
            
            alpha_val = 1.0 if i == self.active_idx else 0.2
            color = colors[inst["type_idx"] % len(colors)]
            
            line, = self.ax.plot(disp_pts[:, 0], disp_pts[:, 1], disp_pts[:, 2], 
                                 marker='.', markersize=2, linestyle='None', 
                                 color=color, alpha=alpha_val)
            self.plot_objects.append(line)

        self.fig.canvas.draw_idle()

    def fast_update(self):
        """Updates ONLY the coordinates of the currently active shape (Ultra-fast)."""
        if self.active_idx is None or not self.instances: 
            return
            
        inst = self.instances[self.active_idx]
        config = self.library[inst["type_idx"]]
        
        # 1. OPTIMIZATION: Only do math on the proxy points!
        step_size = max(1, len(config["base_pts"]) // 300)
        
        # 2. OPTIMIZATION: Translation Caching
        # Only re-multiply the rotation matrix if scale or rotation changed
        if inst.get("needs_recompute", True) or "cached_base" not in inst:
            proxy_pts = config["base_pts"][::step_size]
            scaled_pts = proxy_pts * inst["scale"]
            
            rot = Rotation.from_euler('xyz', inst["euler"], degrees=True)
            R = rot.as_matrix()
            
            # Cache the centered, rotated, scaled shape
            inst["cached_base"] = scaled_pts @ R.T 
            inst["needs_recompute"] = False

        # 3. Lightning-fast vector addition for translation
        disp_pts = inst["cached_base"] + np.array(inst["t"])
        
        active_line = self.plot_objects[self.active_idx]
        active_line.set_data(disp_pts[:, 0], disp_pts[:, 1]) 
        active_line.set_3d_properties(disp_pts[:, 2])   
        
        self.fig.canvas.draw_idle()

    def set_view_x(self, event):
        """Allinea la telecamera per guardare lungo l'asse X (Piano Y-Z)"""
        self.ax.view_init(elev=0, azim=0)
        self.fig.canvas.draw_idle()

    def set_view_y(self, event):
        """Allinea la telecamera per guardare lungo l'asse Y (Piano X-Z)"""
        self.ax.view_init(elev=0, azim=90)
        self.fig.canvas.draw_idle()

    def set_view_z(self, event):
        """Allinea la telecamera per guardare dall'alto verso il basso (Piano X-Y)"""
        # azim=-90 mantiene l'asse X orizzontale e l'asse Y verticale
        self.ax.view_init(elev=90, azim=-90)
        self.fig.canvas.draw_idle()

    def save_dataset(self, event):
        if not self.instances:
            print("\n[ERROR] Cannot save an empty scene! Increase a counter first.")
            return

        # Read the name from the text box and remove any accidental spaces
        scene_name = self.text_box.text.strip()
        if not scene_name:
            scene_name = "default_scene" # Fallback if left blank
            
        current_out_dir = os.path.join(self.output_dir, scene_name)
        os.makedirs(current_out_dir, exist_ok=True)
            
        print(f"\nGenerating dataset: {scene_name}...")
        all_pts, all_norms, all_labels = [], [], []
        scene_metadata = [] 
        
        for i, inst in enumerate(self.instances):
            config = self.library[inst["type_idx"]]
            
            scaled_pts = config["base_pts"] * inst["scale"]
            pts, norms = apply_specific_pose(scaled_pts, config["base_norms"], inst["t"], inst["euler"])
            
            all_pts.append(pts)
            all_norms.append(norms)
            all_labels.append(np.full((pts.shape[0], 1), i))
            
            eff_a1 = config["a1"] * inst["scale"]
            eff_a2 = config["a2"] * inst["scale"]
            eff_a3 = config["a3"] * inst["scale"]
            
            scene_metadata.append({
                "instance_id": i,
                "name": inst["name"],
                "shape_class": config["name"],
                "parameters": {
                    "a1": round(eff_a1, 4), "a2": round(eff_a2, 4), "a3": round(eff_a3, 4),
                    "eps1": config["eps1"], "eps2": config["eps2"]
                },
                "pose": {
                    "translation_xyz": [round(val, 4) for val in inst["t"]],
                    "rotation_euler_xyz": [round(val, 4) for val in inst["euler"]],
                    "scale_factor": round(inst["scale"], 4)
                }
            })
            
        comp_points = np.vstack(all_pts)
        comp_normals = np.vstack(all_norms)
        comp_labels = np.vstack(all_labels)

        comp_points = np.vstack(all_pts)
        comp_normals = np.vstack(all_norms)
        comp_labels = np.vstack(all_labels)

        # 1. Save Clean File using the Custom Name
        clean_file = os.path.join(current_out_dir, f"{scene_name}_clean.txt")
        save_multi_points(clean_file, comp_points, comp_normals, comp_labels)

        # 2. Add Noise and Generate Multiple Noisy Versions
        outliers_percentages = [0.0, 0.1]
        
        # Pass 'comp_normals' into the function and set 'sigma_normal'
        noisy_versions = add_noise_and_outliers(
            comp_points, 
            comp_normals,
            sigma=0.2, 
            sigma_normal=0.1,
            outliers_perc=outliers_percentages
        )
        
        n_clean = comp_normals.shape[0]

        # Loop through each outlier percentage and save a separate file
        for p in outliers_percentages:
            # Unpack the tuple returned by the updated function
            corrupted_points, corrupted_normals = noisy_versions[p]
            
            # Reconstruct labels: reuse labels for inliers, -1 for background/outliers
            corrupted_labels = np.full((corrupted_points.shape[0], 1), -1, dtype=int)
            corrupted_labels[:n_clean, :] = comp_labels
            
            # Save the noisy file (passing the already-corrupted normals)
            if p == 0.0:
                noisy_file = os.path.join(current_out_dir, f"{scene_name}_no_outliers.txt")
            else:
                noisy_file = os.path.join(current_out_dir, f"{scene_name}_with_outliers.txt")
            save_multi_points(noisy_file, corrupted_points, corrupted_normals, corrupted_labels, outlier_perc=p)

        # 3. Save JSON Metadata using the Custom Name
        metadata_file = os.path.join(current_out_dir, f"{scene_name}_labels.json")
        with open(metadata_file, "w") as f:
            json.dump(scene_metadata, f, indent=4)
        print(f"[SUCCESS] Ground truth parameters saved to '{metadata_file}'")

    def load_scene(self, event):
        # 1. Get the filename from the text box
        scene_name = self.text_box.text.strip()
        if not scene_name:
            print("\n[ERROR] Please enter a scene name to load.")
            return
            
        # Format the filename correctly
        if scene_name.endswith("_labels.json"):
            filename = scene_name
            folder_name = scene_name.replace("_labels.json", "")
        elif scene_name.endswith(".json"):
            filename = scene_name
            folder_name = scene_name.replace(".json", "")
        else:
            filename = f"{scene_name}_labels.json"
            folder_name = scene_name
            
        current_out_dir = os.path.join(self.output_dir, folder_name)
            
        # Look in the output directory first, then current directory
        filepath = os.path.join(current_out_dir, filename)
        if not os.path.exists(filepath):
            filepath = filename
            if not os.path.exists(filepath):
                print(f"\n[ERROR] Could not find '{filename}' in '{current_out_dir}' or the current folder.")
                return
                
        # 2. Load the JSON data
        try:
            with open(filepath, 'r') as f:
                scene_data = json.load(f)
        except Exception as e:
            print(f"\n[ERROR] Failed to read JSON file: {e}")
            return
            
        # 3. Clear the current scene and reset counters
        self.instances = []
        for config in self.library:
            config["count"] = 0
            
        # 4. Rebuild the scene from JSON
        for item in scene_data:
            shape_class = item.get("shape_class")
            
            # Find the index of this shape in the library
            type_idx = next((i for i, c in enumerate(self.library) if c["name"] == shape_class), None)
            if type_idx is None:
                print(f"[Warning] Unknown shape class '{shape_class}' found in JSON. Skipping.")
                continue
                
            config = self.library[type_idx]
            config["count"] += 1
            
            pose = item.get("pose", {})
            t = pose.get("translation_xyz", [0.0, 0.0, 0.0])
            euler = pose.get("rotation_euler_xyz", [0.0, 0.0, 0.0])
            scale = pose.get("scale_factor", 1.0)
            
            # Add the instance to the scene
            self.instances.append({
                "name": item.get("name", f"{shape_class}_{config['count']}"),
                "type_idx": type_idx,
                "t": t,
                "euler": euler,
                "scale": scale,
                "needs_recompute": True
            })
            
        # 5. Update the UI to reflect the loaded scene
        for i, config in enumerate(self.library):
            display_name = config['name'][:14] + '.' if len(config['name']) > 14 else config['name']
            self.counter_texts[i].set_text(f"{display_name}: {config['count']}")
            
        if self.instances:
            self.active_idx = 0
        else:
            self.active_idx = None
            
        self.update_active_label()
        self.sync_sliders_to_active()
        self.full_redraw()
        
        print(f"\n[SUCCESS] Loaded {len(self.instances)} shapes from '{filepath}'")


def main():
    scene_composition = [
        {"name": "Sphere", "a1": 1.0, "a2": 1.0, "a3": 1.0, "eps1": 1.0, "eps2": 1.0},
        {"name": "Sharp_Cube", "a1": 1.0, "a2": 1.0, "a3": 1.0, "eps1": 0.1, "eps2": 0.1},
        {"name": "Elongated_Cylinder", "a1": 0.5, "a2": 0.5, "a3": 1.5, "eps1": 0.1, "eps2": 1.0},
        {"name": "Rugby_Oval", "a1": 1.5, "a2": 0.8, "a3": 0.8, "eps1": 1.0, "eps2": 1.0},
        {"name": "Smooth_Cushion", "a1": 1.2, "a2": 0.8, "a3": 0.5, "eps1": 0.5, "eps2": 0.5},
        {"name": "Double_Cone", "a1": 1.0, "a2": 1.0, "a3": 1.5, "eps1": 2.0, "eps2": 1.0},
        {"name": "Octahedron", "a1": 1.0, "a2": 1.0, "a3": 1.0, "eps1": 2.0, "eps2": 2.0},
        {"name": "Square_Bipyramid", "a1": 1.0, "a2": 1.0, "a3": 1.5, "eps1": 2.0, "eps2": 0.1},
        {"name": "Standard_Brick", "a1": 2.0, "a2": 1.0, "a3": 0.5, "eps1": 0.1, "eps2": 0.1},
        {"name": "Flat_Coin", "a1": 1.0, "a2": 1.0, "a3": 0.1, "eps1": 0.1, "eps2": 1.0},
        {"name": "Rounded_Dice", "a1": 1.0, "a2": 1.0, "a3": 1.0, "eps1": 0.3, "eps2": 0.3},
        {"name": "Spindle", "a1": 1.0, "a2": 1.0, "a3": 2.0, "eps1": 1.5, "eps2": 1.0},
        {"name": "Pinched_Star_Prism", "a1": 1.0, "a2": 1.0, "a3": 1.0, "eps1": 0.1, "eps2": 3.0}
    ]
    
    SRC_DIR = Path(__file__).resolve().parent.parent
    output_dir = SRC_DIR / "data" / "superquadrics_multi"
    output_dir = str(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    editor = SuperquadricEditor(scene_composition, output_dir)
    plt.show()

if __name__ == "__main__":
    main()