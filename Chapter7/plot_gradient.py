import os
from pathlib import Path

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "./.matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker


NX = 251
NZ = 101
DX = 20.0
DZ = 20.0
GRADIENT_DIR = Path("../../Data/Chapter7-data/gradient")
OUTPUT_DIR = Path("plot_gradient")


def read_gradient(filename):
    data = np.fromfile(filename, dtype=np.float32)
    expected_size = NX * NZ
    if data.size != expected_size:
        raise ValueError(f"{filename}: expected {expected_size} values, got {data.size}")
    return data.reshape(NX, NZ).T


def plot_gradient(data, output_file):
    extent = [0.0, (NX - 1) * DX / 1000.0, (NZ - 1) * DZ / 1000.0, 0.0]
    vmax = np.nanpercentile(np.abs(data), 99.8)
    if not np.isfinite(vmax) or vmax == 0:
        vmin = None
        vmax = None
    else:
        vmin = -vmax

    fig, ax = plt.subplots(figsize=(4, 2.4))
    fig.subplots_adjust(left=0.15, right=0.90, top=0.88, bottom=0.16)
    image = ax.imshow(
        data,
        cmap="gray",
        aspect="auto",
        extent=extent,
        vmin=vmin,
        vmax=vmax,
    )
    ax.set_xlabel("Distance (km)")
    ax.set_ylabel("Depth (km)")
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", labeltop=True, labelbottom=False, top=True, bottom=False)
    cbar = fig.colorbar(image, ax=ax, shrink=0.92, fraction=0.046, pad=0.025)
    cbar.set_label("Relative amplitude")
    formatter = mticker.ScalarFormatter(useMathText=True)
    formatter.set_powerlimits((-2, 2))
    cbar.formatter = formatter
    cbar.update_ticks()
    cbar.ax.tick_params(labelsize=7)
    offset_text = cbar.ax.yaxis.get_offset_text()
    offset_text.set_size(7)
    offset_text.set_ha("left")
    offset_text.set_x(1.15)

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
