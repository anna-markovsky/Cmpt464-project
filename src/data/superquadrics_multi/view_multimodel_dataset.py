import numpy as np
import matplotlib.pyplot as plt
import os

FILE_PATH = "bird_noise_0.10.txt"


def visualize_dataset(filepath):
    if not os.path.isabs(filepath):
        filepath = os.path.join(os.path.dirname(__file__), filepath)

    print(f"Loading data from: {filepath}")
    
    try:
        # Safely read the file, ignoring comments AND the column name row
        with open(filepath, 'r') as f:
            clean_lines = [line for line in f if not line.startswith('#') and not line.startswith('x')]
        data = np.loadtxt(clean_lines)
    except Exception as e:
        print(f"Error loading file: {e}")
        print("Make sure the file path is correct!")
        return

    if data.size == 0:
        print("File is empty.")
        return

    # Extract columns based on our format: x y z nx ny nz instance_id
    points = data[:, 0:3]
    normals = data[:, 3:6]
    labels = data[:, 6].astype(int)

    # Setup the 3D plot
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    unique_labels = np.unique(labels)
    cmap = plt.get_cmap("tab10") # A color map with distinct colors
    
    for label in unique_labels:
        mask = (labels == label)
        pts = points[mask]
        
        if label == -1:
            # Plot noise/outliers as small, semi-transparent grey dots
            ax.scatter(pts[:,0], pts[:,1], pts[:,2], c='grey', s=2, alpha=0.8, label="Outliers (-1)")
        else:
            # Plot actual shapes with distinct, solid colors
            color = cmap(label % 10)
            ax.scatter(pts[:,0], pts[:,1], pts[:,2], c=[color], s=10, alpha=0.9, label=f"Instance {label}")

    # UI details
    filename_only = filepath.replace('\\', '/').split('/')[-1]
    ax.set_title(f"Dataset Visualization: {filename_only}")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.legend(loc='upper right')
    
    # Force the axes to have an equal 1:1:1 aspect ratio so shapes aren't distorted
    max_range = np.array([
        points[:,0].max() - points[:,0].min(), 
        points[:,1].max() - points[:,1].min(), 
        points[:,2].max() - points[:,2].min()
    ]).max() / 2.0
    
    mid_x = (points[:,0].max() + points[:,0].min()) * 0.5
    mid_y = (points[:,1].max() + points[:,1].min()) * 0.5
    mid_z = (points[:,2].max() + points[:,2].min()) * 0.5
    
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)
    ax.set_box_aspect([1, 1, 1])
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    visualize_dataset(FILE_PATH)