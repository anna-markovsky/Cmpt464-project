"""Generate fast, GPU-free deck visualisations.

We render:
  * concept_radial_vs_algebraic.png   — residual blow-up at small ε
  * concept_pairwise_E2.png           — paper E2 vs our extended E2
  * concept_adaptive_coherency.png    — schematic, junction vs corner
  * concept_pipeline.png              — block diagram of our pipeline
  * dataset_<scene>.png               — point cloud (gt-coloured) for each scene
  * dataset_<shape>.png               — single-primitive point clouds
  * dataset_stl_<id>.png              — STL surface samples
"""
from __future__ import annotations
import sys, json, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

PROJECT = Path(__file__).resolve().parents[2]
OUT = PROJECT / "extras" / "report" / "Images"
OUT.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Concept 1: Algebraic vs radial residual along ε
# ---------------------------------------------------------------------------

def fig_radial_vs_algebraic():
    """For a unit sphere, plot the magnitude of the algebraic residual
    (F-1)/||grad F|| vs the radial Solina residual at a fixed surface point
    as ε sweeps from 0.1 to 1.5."""
    eps_range = np.linspace(0.1, 1.5, 200)
    # Sample a point at distance 1.2 along x-axis from a unit superquadric
    x, y, z = 1.2, 0.0, 0.0
    a1 = a2 = a3 = 1.0
    alg = []
    rad = []
    for eps in eps_range:
        e1 = e2 = eps
        F = (np.abs(x)/a1)**(2/e2) + (np.abs(y)/a2)**(2/e2)
        F = F**(e2/e1) + (np.abs(z)/a3)**(2/e1)
        # crude grad magnitude
        gx = (2/e2)*(np.abs(x)/a1)**(2/e2 - 1) * np.sign(x)/a1
        grad_norm = max(abs(gx), 1e-8)
        alg.append((F - 1)/grad_norm)
        # radial
        scale = (a1*a2*a3)**(1/3)
        rad.append(scale*(F**(e1/2) - 1))

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogy(eps_range, np.abs(alg), label=r"$|d_\mathrm{alg}|=|F-1|/\|\nabla F\|$",
                color="#c0392b", lw=2)
    ax.semilogy(eps_range, np.abs(rad), label=r"$|d_\mathrm{rad}|=(a_1a_2a_3)^{1/3}\,|F^{\varepsilon/2}-1|$",
                color="#27ae60", lw=2)
    ax.axvspan(0.1, 0.3, color="grey", alpha=0.15,
               label=r"sharp regime $\varepsilon<0.3$")
    ax.set_xlabel(r"shape parameter $\varepsilon$")
    ax.set_ylabel("residual magnitude (log)")
    ax.set_title("Algebraic vs radial residual for a unit superquadric")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, ls=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(OUT / "concept_radial_vs_algebraic.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Concept 2: pairwise term shape
# ---------------------------------------------------------------------------

def fig_pairwise_E2():
    """Plot the pairwise penalty shape:
       paper:  E2(0,0) = C * (1 - (d_p+d_q)/2)   with d normalized to (3/2)^2 eps
       ours :  same, but with normal coherency floor + contact-face heuristic.
    """
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    grid = np.linspace(0, 1, 200)
    DP, DQ = np.meshgrid(grid, grid)
    # Paper version, C=1
    E_paper = 1.0 * (1.0 - 0.5*(DP + DQ))
    im0 = axs[0].imshow(E_paper, origin="lower", extent=[0, 1, 0, 1],
                        cmap="viridis", vmin=0, vmax=1)
    axs[0].set_title(r"Paper $E_2(0,0)=C\,(1-(d_p+d_q)/2)$")
    axs[0].set_xlabel(r"normalized distance $d_q$")
    axs[0].set_ylabel(r"normalized distance $d_p$")
    plt.colorbar(im0, ax=axs[0], shrink=0.8)

    # Our version: floor coherency, kill contact-face edges (cliff at C=0)
    Cs = np.linspace(0, 1, 200)
    Cgrid = np.broadcast_to(Cs[None, :], (200, 200))
    # E2 cost when both labels = 0, summed over edge: scaled by C, gated
    cost = Cgrid * (1.0 - 0.5*(DP + DQ))
    floor_mask = Cgrid < 0.05  # coherency floor
    cost = np.where(floor_mask, 0.0, cost)  # edge dropped
    im1 = axs[1].imshow(cost.T, origin="lower", extent=[0, 1, 0, 1],
                        cmap="viridis", vmin=0, vmax=1)
    axs[1].set_title(r"Ours: $E_2 \cdot \mathbb{1}[C(n_p,n_q)>\tau_C]$  (coherency floor)")
    axs[1].set_xlabel(r"$C(n_p,n_q)=\frac{1+n_p\cdot n_q}{2}$")
    axs[1].set_ylabel(r"normalized distance $d_p=d_q$")
    plt.colorbar(im1, ax=axs[1], shrink=0.8)

    fig.suptitle("Pairwise smoothness energy $E_2$", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "concept_pairwise_E2.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Concept 3: adaptive coherency schematic
# ---------------------------------------------------------------------------

def fig_adaptive_coherency():
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))

    # ---- (a) Sharp corner of a cube — coherency drops, but adaptive keeps edge
    ax = axs[0]
    rng = np.random.default_rng(0)
    # face A: top horizontal
    nA = 30
    xA = rng.uniform(-1, 0, nA); yA = rng.uniform(0.95, 1.0, nA)
    nxA = np.zeros(nA); nyA = np.ones(nA)
    # face B: vertical right
    nB = 30
    xB = rng.uniform(-0.05, 0.0, nB); yB = rng.uniform(-1, 1, nB)
    nxB = -np.ones(nB); nyB = np.zeros(nB)
    ax.scatter(xA, yA, c="#3498db", s=18); ax.scatter(xB, yB, c="#3498db", s=18)
    ax.quiver(xA, yA, nxA, nyA, color="#3498db", scale=22, width=0.005)
    ax.quiver(xB, yB, nxB, nyB, color="#3498db", scale=22, width=0.005)
    ax.plot([0.05, -0.05, -0.05], [-1.05, -1.05, 1.05], "k-", lw=1)
    ax.plot([-0.05, -1.05], [1.05, 1.05], "k-", lw=1)
    ax.set_xlim(-1.2, 0.4); ax.set_ylim(-1.2, 1.4)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("(a) Cube corner: same primitive\n"
                 "low |n·n| but local consistency low → keep edge",
                 fontsize=10)

    # ---- (b) two touching primitives — coherency drops AND consistency high → cut
    ax = axs[1]
    th = np.linspace(0, np.pi, 40)
    x1 = np.cos(th); y1 = np.sin(th) + 1.0
    nx1 = np.cos(th); ny1 = np.sin(th)
    th2 = np.linspace(np.pi, 2*np.pi, 40)
    x2 = np.cos(th2); y2 = np.sin(th2) - 1.0
    nx2 = np.cos(th2); ny2 = np.sin(th2)
    ax.scatter(x1, y1, c="#e67e22", s=15)
    ax.scatter(x2, y2, c="#9b59b6", s=15)
    ax.quiver(x1, y1, nx1, ny1, color="#e67e22", scale=18, width=0.005)
    ax.quiver(x2, y2, nx2, ny2, color="#9b59b6", scale=18, width=0.005)
    ax.plot([-0.6, 0.6], [0.0, 0.0], "r--", lw=2, label="contact face → edge cut")
    ax.set_xlim(-1.5, 1.5); ax.set_ylim(-2.2, 2.2)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("(b) Joint (sphere on sphere): different primitives\n"
                 "low |n·n| AND high local consistency → cut edge",
                 fontsize=10)

    fig.suptitle("Adaptive normal-coherency edge filter", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "concept_adaptive_coherency.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Concept 4: pipeline diagram
# ---------------------------------------------------------------------------

def fig_pipeline():
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.set_xlim(0, 14); ax.set_ylim(0, 6)
    ax.axis("off")

    boxes = [
        ("Point cloud +\nnormals", 0.5, 2.5, "#dde8f5"),
        ("Density filter\n(noise pre-pass)", 2.6, 2.5, "#fce8d4"),
        ("Adaptive\ncoherency graph", 4.7, 2.5, "#fce8d4"),
        ("MSS sampling\n(local-K patches)", 7.0, 2.5, "#fce8d4"),
        ("Radial fit\n+ Solina volume", 9.4, 4.0, "#fce8d4"),
        ("GAIR-graphcut\n(E1 + E2)", 9.4, 1.0, "#fce8d4"),
        ("Competitive\nreassignment", 11.7, 4.0, "#d9efd9"),
        ("Primitive\nfission", 11.7, 1.0, "#d9efd9"),
        ("Decomposition", 13.4, 2.5, "#dde8f5"),
    ]
    box_w, box_h = 1.6, 1.0
    centers = {}
    for txt, cx, cy, col in boxes:
        b = FancyBboxPatch((cx - box_w/2, cy - box_h/2), box_w, box_h,
                           boxstyle="round,pad=0.05",
                           fc=col, ec="#34495e", lw=1.2)
        ax.add_patch(b)
        ax.text(cx, cy, txt, ha="center", va="center", fontsize=9.0, weight="bold")
        centers[txt] = (cx, cy)

    arrows = [
        ("Point cloud +\nnormals", "Density filter\n(noise pre-pass)"),
        ("Density filter\n(noise pre-pass)", "Adaptive\ncoherency graph"),
        ("Adaptive\ncoherency graph", "MSS sampling\n(local-K patches)"),
        ("MSS sampling\n(local-K patches)", "Radial fit\n+ Solina volume"),
        ("MSS sampling\n(local-K patches)", "GAIR-graphcut\n(E1 + E2)"),
        ("Radial fit\n+ Solina volume", "Competitive\nreassignment"),
        ("GAIR-graphcut\n(E1 + E2)", "Primitive\nfission"),
        ("Competitive\nreassignment", "Decomposition"),
        ("Primitive\nfission", "Decomposition"),
    ]
    for a, b in arrows:
        x0, y0 = centers[a]; x1, y1 = centers[b]
        # offset endpoint to box edge
        dx, dy = x1 - x0, y1 - y0
        L = math.hypot(dx, dy) + 1e-6
        ax.annotate("",
                    xy=(x1 - 0.05*dx/L*box_w, y1 - 0.05*dy/L*box_h),
                    xytext=(x0 + 0.05*dx/L*box_w, y0 + 0.05*dy/L*box_h),
                    arrowprops=dict(arrowstyle="->", color="#34495e", lw=1.0))

    # Annotation banner along the top
    ax.text(7, 5.5, "GAIR-RANSAC pipeline with our extensions (orange = new graph terms, green = post-extraction refinement)",
            ha="center", fontsize=10, style="italic", color="#34495e")
    fig.tight_layout()
    fig.savefig(OUT / "concept_pipeline.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Dataset visualisations
# ---------------------------------------------------------------------------

def render_cloud(pts, labels=None, title="", fname="dataset.png", elev=22, azim=35):
    fig = plt.figure(figsize=(6.5, 5.5))
    ax = fig.add_subplot(111, projection="3d")
    cmap = plt.cm.tab10
    if labels is not None:
        for lbl in np.unique(labels):
            mask = labels == lbl
            color = "lightgrey" if lbl == -1 else cmap(int(lbl) % 10)
            ax.scatter(pts[mask, 0], pts[mask, 1], pts[mask, 2],
                       s=4, c=[color], alpha=0.85,
                       label=f"{int(lbl)}" if lbl != -1 else "outlier")
    else:
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=4, c="#3498db", alpha=0.85)
    ax.set_title(title, fontsize=11)
    ax.view_init(elev=elev, azim=azim)
    ax.set_box_aspect([1, 1, 1])
    plt.tight_layout()
    plt.savefig(OUT / fname, dpi=140, bbox_inches="tight")
    plt.close(fig)


def render_synthetic_dataset_grid():
    """Make a single combined image of multiple multi-model scenes."""
    base = PROJECT / "src" / "data" / "superquadrics_multi"
    scenes = [("basic_spheres", "clean"), ("random_disjoint", "clean"),
              ("bird", "clean"), ("cat", "clean")]
    fig = plt.figure(figsize=(13, 4.5))
    cmap = plt.cm.tab10
    for i, (scene, noise) in enumerate(scenes, start=1):
        fname = f"{scene}_clean.txt"
        f = base / fname
        if not f.exists():
            continue
        rows = [ln for ln in f.open()
                if not ln.startswith("#") and not ln.startswith("x")]
        data = np.loadtxt(rows)
        pts = data[:, :3]; lab = data[:, 6].astype(int) if data.shape[1] >= 7 else None
        if len(pts) > 1500:
            sel = np.random.default_rng(0).choice(len(pts), 1500, replace=False)
            pts = pts[sel]; lab = lab[sel] if lab is not None else None
        bbox = pts.max(axis=0) - pts.min(axis=0)
        pts = (pts - pts.min(axis=0))/float(bbox.max())
        ax = fig.add_subplot(1, 4, i, projection="3d")
        if lab is not None:
            for lb in np.unique(lab):
                mask = lab == lb
                col = "lightgrey" if lb == -1 else cmap(int(lb) % 10)
                ax.scatter(pts[mask, 0], pts[mask, 1], pts[mask, 2],
                           s=3, c=[col], alpha=0.85)
        else:
            ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=3, c="#3498db", alpha=0.85)
        ax.set_title(scene, fontsize=10)
        ax.view_init(elev=22, azim=35)
        ax.set_box_aspect([1, 1, 1])
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    fig.suptitle("Synthetic multi-primitive scenes (SqSoup-style)", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "dataset_synthetic_grid.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def render_single_dataset_grid():
    base = PROJECT / "src" / "data" / "superquadrics"
    shapes = ["Sphere", "Sharp_Cube", "Octahedron", "Smooth_Cushion"]
    fig = plt.figure(figsize=(13, 4.5))
    for i, shape in enumerate(shapes, start=1):
        f = base / shape / "run_00" / f"{shape}_clean.txt"
        if not f.exists():
            continue
        rows = [ln for ln in f.open()
                if not ln.startswith("#") and not ln.startswith("x")]
        data = np.loadtxt(rows)
        pts = data[:, :3]
        if len(pts) > 1200:
            sel = np.random.default_rng(0).choice(len(pts), 1200, replace=False)
            pts = pts[sel]
        bbox = pts.max(axis=0) - pts.min(axis=0)
        pts = (pts - pts.min(axis=0))/float(bbox.max())
        ax = fig.add_subplot(1, 4, i, projection="3d")
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=4, c="#2980b9", alpha=0.85)
        ax.set_title(shape.replace("_", " "), fontsize=10)
        ax.view_init(elev=22, azim=35)
        ax.set_box_aspect([1, 1, 1])
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    fig.suptitle("Single-primitive synthetic datasets", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "dataset_single_grid.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def render_stl_grid():
    try:
        from stl import mesh as stl_mesh
    except ImportError:
        import subprocess
        subprocess.run(["pip", "install", "numpy-stl", "--break-system-packages",
                        "--quiet"], check=True)
        from stl import mesh as stl_mesh
    fig = plt.figure(figsize=(13, 4.5))
    stl_dir = PROJECT / "3D_Cases"
    for i, stl_path in enumerate(sorted(stl_dir.glob("*.stl"))[:3], start=1):
        m = stl_mesh.Mesh.from_file(str(stl_path))
        tris = m.vectors
        pts = tris.mean(axis=1)
        if len(pts) > 4000:
            sel = np.random.default_rng(0).choice(len(pts), 4000, replace=False)
            pts = pts[sel]
        bbox = pts.max(axis=0) - pts.min(axis=0)
        pts = (pts - pts.min(axis=0))/float(bbox.max())
        ax = fig.add_subplot(1, 3, i, projection="3d")
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=2, c="#16a085", alpha=0.6)
        ax.set_title(f"STL #{stl_path.stem}", fontsize=10)
        ax.view_init(elev=22, azim=35)
        ax.set_box_aspect([1, 1, 1])
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    fig.suptitle("Real STL meshes (Thingi10K subset)", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "dataset_stl_grid.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Run all
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Generating concept figures…")
    fig_radial_vs_algebraic()
    fig_pairwise_E2()
    fig_adaptive_coherency()
    fig_pipeline()
    print("Generating dataset figures…")
    render_synthetic_dataset_grid()
    render_single_dataset_grid()
    render_stl_grid()
    print("Done. Files in", OUT)
    for p in sorted(OUT.glob("*.png")):
        print(" ", p.name, p.stat().st_size, "bytes")
