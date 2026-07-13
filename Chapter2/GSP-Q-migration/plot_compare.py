"""
Compare acoustic migration results using a common color scale.

(a) GSP-3 migration using data without attenuation
(b) GSP-3 migration using attenuated data
(c) Q-compensated GSP-3 migration using attenuated data

by Wei Zhang 2026-06-22
"""

import os
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from gsp_func import fread_file_1d


# -------------------------------------------------------------------------
# Geometry
# -------------------------------------------------------------------------

nx, nz = 400, 300

dx = 10.0
dz = 10.0

extent = [
    0,
    nx * dx / 1000.0,
    nz * dz / 1000.0,
    0
]


# -------------------------------------------------------------------------
# Data sets
# -------------------------------------------------------------------------

methods = [
    ("gsp3-a-a", "Acoustic GSP-3"),
    ("gsp3-q-a", "Acoustic GSP-3"),
    ("gsp3-q-q", "Q-compensated GSP-3"),
]

os.makedirs("pdf", exist_ok=True)


# -------------------------------------------------------------------------
# Read all images first
# -------------------------------------------------------------------------

images = []

for tag, title in methods:

    fname = os.path.join(
        f"./result-{tag}",
        "mig-result1.bin"
    )

    img = fread_file_1d(fname, nx, nz)

    images.append((tag, title, img))


# -------------------------------------------------------------------------
# Global clipping value
# -------------------------------------------------------------------------

all_amp = np.concatenate(
    [np.abs(img).ravel() for _, _, img in images]
)

clip = np.percentile(all_amp, 98)

print("Global clip =", clip)


# -------------------------------------------------------------------------
# Plot
# -------------------------------------------------------------------------

plt.rcParams.update({
    "font.size": 15,
    "axes.labelsize": 15,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 15,
})

for tag, title, img in images:

    fig, ax = plt.subplots(figsize=(6, 4.3))

    im = ax.imshow(
        img,
        cmap="gray",
        aspect="auto",
        extent=extent,
        vmin=-clip,
        vmax=clip,
    )

    ax.xaxis.set_ticks_position("top")
    ax.xaxis.set_label_position("top")

    ax.set_xlabel("Distance (km)")
    ax.set_ylabel("Depth (km)")

    # cbar = fig.colorbar(
    #     im,
    #     ax=ax,
    #     shrink=0.85
    # )

    # cbar.set_label("Amplitude")

    fig.tight_layout()

    outfile = (
        f"pdf/compare_acoustic_migration_{tag}.pdf"
    )

    fig.savefig(
        outfile,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("saved", outfile)