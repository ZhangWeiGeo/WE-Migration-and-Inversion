#!/usr/bin/env python3

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


eigen_path = Path(
    "../../../Data/Chapter11-data/mar/"
    "hessian_eigen-45-45-2-2.npz"
)
output_dir = Path("./eigvec")
output_dir.mkdir(parents=True, exist_ok=True)

nx = 341
nz = 128
dx = 25.0
dz = 25.0

data = np.load(eigen_path)
U = data["U"]
w = data["w"]

eig_indices = [0, 100, 1000, 5000, 10000, 15000, 20000]
eig_indices = [idx for idx in eig_indices if idx < U.shape[1]]

extent = [0.0, nx * dx * 0.001, nz * dz * 0.001, 0.0]

plt.rcParams.update(
    {
        "font.size": 14,
        "axes.labelsize": 16,
        "axes.titlesize": 16,
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "legend.fontsize": 13,
        "figure.dpi": 300,
    }
)


def plot_eigenvector(eigvec, output_name, title=None, colorbar_bool=True):
    abs_max = float(np.max(np.abs(eigvec)))

    plt.figure(figsize=(6.4, 3.8))
    image = plt.imshow(
        eigvec,
        cmap="seismic",
        interpolation="none",
        aspect="auto",
        extent=extent,
        vmin=-abs_max,
        vmax=abs_max,
    )
    ax = plt.gca()
    ax.set_xlabel("Distance (km)")
    ax.set_ylabel("Depth (km)")
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", which="both", bottom=False, top=True)
    if title is not None:
        ax.set_title(title)
    if colorbar_bool:
        plt.colorbar(image, label="Eigenvector amplitude")
    plt.tight_layout()
    plt.savefig(output_name, dpi=300, bbox_inches="tight")
    plt.close()


w_positive = np.maximum(w, np.finfo(np.float32).tiny)
eig_index_axis = np.arange(1, w.size + 1)
selected_index_axis = np.asarray(eig_indices, dtype=np.int64) + 1

plt.figure(figsize=(6.0, 4.5))
plt.semilogy(eig_index_axis, w_positive, linewidth=2)
plt.scatter(
    selected_index_axis,
    w_positive[eig_indices],
    s=35,
    color="red",
    zorder=3,
)
plt.xlabel("Eigenvalue index")
plt.ylabel("Eigenvalue")
plt.title("Hessian eigenvalue decay")
plt.grid(True, which="both", linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig(output_dir / "hessian_eigenvalue_decay.pdf", dpi=300, bbox_inches="tight")
plt.close()


for idx in eig_indices:
    eigvec = U[: nx * nz, idx].reshape(nz, nx)
    plot_eigenvector(
        eigvec,
        output_dir / f"hessian_eigenvector_{idx + 1:04d}.pdf",
        title=f"Index {idx + 1}, $\\lambda$={w[idx]:.3g}",
    )

fig, axes = plt.subplots(2, 4, figsize=(12.8, 6.8), constrained_layout=True)
axes = axes.ravel()

for ax, idx in zip(axes, eig_indices):
    eigvec = U[: nx * nz, idx].reshape(nz, nx)
    abs_max = float(np.max(np.abs(eigvec)))
    image = ax.imshow(
        eigvec,
        cmap="seismic",
        interpolation="none",
        aspect="auto",
        extent=extent,
        vmin=-abs_max,
        vmax=abs_max,
    )
    ax.set_title(f"Index {idx + 1}, $\\lambda$={w[idx]:.3g}")
    ax.set_xlabel("Distance (km)")
    ax.set_ylabel("Depth (km)")
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", which="both", bottom=False, top=True)
    fig.colorbar(image, ax=ax, shrink=0.85)

for ax in axes[len(eig_indices) :]:
    ax.axis("off")

fig.savefig(output_dir / "hessian_eigenvectors_selected.pdf", dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"eigen_path = {eigen_path}")
print(f"U shape    = {U.shape}, dtype={U.dtype}")
print(f"w shape    = {w.shape}, dtype={w.dtype}")
print(f"indices    = {[idx + 1 for idx in eig_indices]}")
print(f"output_dir = {output_dir}")
print("plot hessian eigenvectors is done")
