import os
from pathlib import Path

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "./.matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


NZ = 101
NX = 251
DX = 20.0
DZ = 20.0


def read_bin(filename):
    data = np.fromfile(filename, dtype=np.float32)
    expected_size = NZ * NX
    if data.size != expected_size:
        raise ValueError(f"{filename}: expected {expected_size} values, got {data.size}")
    return data.reshape(NX, NZ).T


def plot_array(data, output_file, unit, cmap="gray", symmetric=False):
    extent = [0.0, (NX - 1) * DX / 1000.0, (NZ - 1) * DZ / 1000.0, 0.0]

    if symmetric:
        vmax = np.nanpercentile(np.abs(data), 99.8)
        if not np.isfinite(vmax) or vmax == 0:
            vmin = None
            vmax = None
        else:
            vmin = -vmax
    else:
        vmin = np.nanpercentile(data, 0.2)
        vmax = np.nanpercentile(data, 99.8)

    fig, ax = plt.subplots(figsize=(4, 2.2))
    fig.subplots_adjust(left=0.15, right=0.90, top=0.88, bottom=0.16)
    image = ax.imshow(
        data,
        cmap=cmap,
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
    cbar.set_label(unit)

    fig.savefig(output_file, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"write {output_file}")


def main():
    model_files = {
        "vp": Path("../../Data/Chapter7-data/model/vp.bin"),
        "vs": Path("../../Data/Chapter7-data/model/vs.bin"),
        "rou": Path("../../Data/Chapter7-data/model/den.bin"),
    }
    initial_files = {
        "vp": Path("../../Data/Chapter7-data/initial-value/ini-inv-0-101-251.bin"),
        "vs": Path("../../Data/Chapter7-data/initial-value/ini-inv-1-101-251.bin"),
        "rou": Path("../../Data/Chapter7-data/initial-value/ini-inv-2-101-251.bin"),
    }
    units = {
        "vp": "m/s",
        "vs": "m/s",
        "rou": "kg^3/m",
    }

    Path("plots_model").mkdir(exist_ok=True)
    Path("plots_initial").mkdir(exist_ok=True)

    for name, filename in model_files.items():
        data = read_bin(filename)
        plot_array(data, Path("plots_model") / f"model_{name}.png", units[name], cmap="seismic", symmetric=False)

    for name, filename in initial_files.items():
        data = read_bin(filename)
        plot_array(data, Path("plots_initial") / f"initial_{name}.pdf", units[name], cmap="gray", symmetric=True)


if __name__ == "__main__":
    main()
