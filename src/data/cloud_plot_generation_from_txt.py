# this file is to generate 3D point cloud from datasets' .txt files to see inside them
# simply change directory in the MAIN()
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def plot_point_cloud(points, title):
    """
    Plots the point cloud in a 3D scatter plot.
    """
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(points[:,0], points[:,1], points[:,2], s=10)

    ax.set_xlabel("x-axis")
    ax.set_ylabel("y-axis")
    ax.set_zlabel("z-axis")
    ax.set_title(title)

    def zoom(ax, scale=0.8):
        xlim = ax.get_xlim3d()
        ylim = ax.get_ylim3d()
        zlim = ax.get_zlim3d()

        xmid = np.mean(xlim)
        ymid = np.mean(ylim)
        zmid = np.mean(zlim)

        x_range = (xlim[1] - xlim[0]) * scale / 2
        y_range = (ylim[1] - ylim[0]) * scale / 2
        z_range = (zlim[1] - zlim[0]) * scale / 2

        ax.set_xlim(xmid - x_range, xmid + x_range)
        ax.set_ylim(ymid - y_range, ymid + y_range)
        ax.set_zlim(zmid - z_range, zmid + z_range)

        plt.draw()
    
    def pan(ax, dx=0, dy=0, dz=0):
        xlim = ax.get_xlim3d()
        ylim = ax.get_ylim3d()
        zlim = ax.get_zlim3d()

        ax.set_xlim(xlim[0] + dx, xlim[1] + dx)
        ax.set_ylim(ylim[0] + dy, ylim[1] + dy)
        ax.set_zlim(zlim[0] + dz, zlim[1] + dz)

        plt.draw()

    def on_key(event):
        step = 0.1 * (ax.get_xlim3d()[1] - ax.get_xlim3d()[0])

        if event.key == '+':
            zoom(ax, 0.8)   # zoom in
        elif event.key == '-':
            zoom(ax, 1.2)   # zoom out

        elif event.key == 'left':
            pan(ax, dx=-step)
        elif event.key == 'right':
            pan(ax, dx=step)
        elif event.key == 'up':
            pan(ax, dy=step)
        elif event.key == 'down':
            pan(ax, dy=-step)

        elif event.key == 'pageup':
            pan(ax, dz=step)
        elif event.key == 'pagedown':
            pan(ax, dz=-step)

    fig.canvas.mpl_connect('key_press_event', on_key)
    
    # --- Compute dynamic limits ---
    mins = points.min(axis=0)
    maxs = points.max(axis=0)

    # Optional: add small margin
    margin = 0.05 * (maxs - mins)
    mins -= margin
    maxs += margin

    ax.set_xlim(mins[0], maxs[0])
    ax.set_ylim(mins[1], maxs[1])
    ax.set_zlim(mins[2], maxs[2])

    # --- Keep equal aspect ratio (IMPORTANT for geometry) ---
    max_range = (maxs - mins).max() / 2.0
    mid = (maxs + mins) / 2.0

    ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
    ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
    ax.set_zlim(mid[2] - max_range, mid[2] + max_range)

    ax.set_box_aspect([1, 1, 1])

    plt.tight_layout()
    plt.show(block=True)  #so we it doesn't stop at this plot

def load_points_and_normals(path):
    """
    Load a point cloud (and optionally normals) saved with save_points().

    Returns:
        points  : (N,3) array of coordinates
        normals : (N,3) array of normals, or None if not present in the file.
    """
    data = np.genfromtxt(
        path,
        comments="#",
        skip_header=1  # skips the "x y z" or "x y z nx ny nz" header line
    )

    # Handle the case of a single point and clean NaN rows (e.g. trailing blank line)
    data = np.atleast_2d(data)
    data = data[~np.isnan(data).any(axis=1)]

    if data.shape[1] < 3:
        raise ValueError(f"Expected at least 3 columns in {path}, got shape {data.shape}")

    points = data[:, :3]
    normals = None
    if data.shape[1] >= 6:
        normals = data[:, 3:6]

    return points, normals

def main():
    path = "superquadrics/Elongated_Cylinder_withnoise_0.10.txt"
    data, _ = load_points_and_normals(path)
    plot_point_cloud(data, title="Elongated Cylinder with 10% outliers and noise")


if __name__ == "__main__":
    main()
