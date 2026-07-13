#!/usr/bin/env python3
"""Plot selected float32 binary wavefield files."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# ===== Parameters to edit. =====
output_path = Path("./wavefield-2")
selected_files = [
    "angle-1-iw-20-real",
    "angle-2-iw-20-real",
    "angle-3-iw-20-real",
    "angle-4-iw-20-real",
    
    "angle-61-iw-20-real",
    "angle-62-iw-20-real",
    "angle-63-iw-20-real",
    "angle-64-iw-20-real",
]

nx = 512
nz = 256
dx = 10.0
dz = 10.0

save_dir = Path("./angle-plots")
show_figures = False
cmap = "seismic"


# ===== Read selected files into lists. =====
names = []
arrays = []
for file in selected_files:
    filename = output_path / file
    data = np.fromfile(filename, dtype=np.float32)
    expected_size = nx * nz
    if data.size != expected_size:
        raise ValueError(
            f"{filename} has {data.size} float32 values, expected nx*nz={expected_size}."
        )

    names.append(file)
    arrays.append(data.reshape(nz, nx))


# ===== Use the same amplitude scale for all plots. =====
vmax = 2.2 * max(float(np.max(np.abs(array))) for array in arrays)
if vmax == 0.0:
    vmax = 1.0


# ===== Plot. =====
save_dir.mkdir(parents=True, exist_ok=True)
extent = [0.0, (nx - 1) * dx / 1000.0, (nz - 1) * dz / 1000.0, 0.0]


plt.rcParams.update({
    "font.size": 15,
    "axes.labelsize": 15,
    "axes.titlesize": 15,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 15,
})


for name, array in zip(names, arrays):
    fig, ax = plt.subplots(figsize=(8, 5))
    image = ax.imshow(
        array,
        cmap=cmap,
        aspect="auto",
        extent=extent,
        vmin=-vmax,
        vmax=vmax,
    )

    # ax.set_title(name)
    ax.set_xlabel("Distance (km)")
    ax.set_ylabel("Depth (km)")
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    fig.colorbar(image, ax=ax, label="Amplitude")
    fig.tight_layout()
    fig.savefig(save_dir / f"{name}.pdf", dpi=200)
    fig.savefig(save_dir / f"{name}.png", dpi=200)

    if show_figures:
        plt.show()
    else:
        plt.close(fig)
