import os
from pathlib import Path

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "./.matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


NX = 251
NZ = 101
DX = 20.0
DZ = 20.0
GRADIENT_DIR = Path("../../Data/Chapter7-data/gradient")
OUTPUT_DIR = Path("plots_gradient_relative")


def read_gradient(filename):
    data = np.fromfile(filename, dtype=np.float32)
    expected_size = NX * NZ
    if data.size != expected_size:
        raise ValueError(f"{filename}: expected {expected_size} values, got {data.size}")
    return data.reshape(NX, NZ).T


def relative_amplitude(data):
    scale = np.nanmax(np.abs(data))
    if not np.isfinite(scale) or scale == 0:
        return data
    return data / scale


def plot_gradient(data, output_file):
    extent = [0.0, (NX - 1) * DX / 1000.0, (NZ - 1) * DZ / 1000.0, 0.0]
    data = relative_amplitude(data)

    fig, ax = plt.subplots(figsize=(4, 2.4))
    fig.subplots_adjust(left=0.15, right=0.90, top=0.88, bottom=0.16)
    image = ax.imshow(
        data,
        cmap="gray",
        aspect="auto",
        extent=extent,
        vmin=-1.0,
        vmax=1.0,
    )
    ax.set_xlabel("Distance (km)")
    ax.set_ylabel("Depth (km)")
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", labeltop=True, labelbottom=False, top=True, bottom=False)
    cbar = fig.colorbar(image, ax=ax, shrink=0.92, fraction=0.046, pad=0.025)
    cbar.set_label("Relative amplitude")

    fig.savefig(output_file, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"write {output_file}")


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    for filename in sorted(GRADIENT_DIR.glob("*.bin")):
        data = read_gradient(filename)
        output_file = OUTPUT_DIR / f"{filename.stem}.pdf"
        plot_gradient(data, output_file)


if __name__ == "__main__":
    main()
