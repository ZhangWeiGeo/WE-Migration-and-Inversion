import os
from pathlib import Path

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "./.matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker


DATA_FILE = Path("../../Data/Chapter7-data/born-data/wavefield_recordings.npz")
OUTPUT_DIR = Path("plots_born_data")
SHOT_INDEX = 0
DT = 0.002
DX = 20.0
PERCENTILE = 98.5

PLOT_KEYS = [
    "full_wavefield_recording",
    "back_wavefield_recording",
    "full_scattering_recording",
    "born1_wavefield_recording",
    "born2_wavefield_recording",
    "born3_wavefield_recording",
    "born_sum_wavefield_recording",
]

SCALE_KEYS = [
    "full_scattering_recording",
    "born1_wavefield_recording",
    "born2_wavefield_recording",
    "born3_wavefield_recording",
    "born_sum_wavefield_recording",
]

COMPONENTS = {
    "ux": 0,
    "uz": 1,
}


def short_name(key):
    return key.replace("_wavefield_recording", "").replace("full_scattering", "scattering")


def split_component(data, component_index):
    nt = data.shape[0]
    if nt % 2 != 0:
        raise ValueError(f"expected ux/uz concatenated time axis with even nt, got {nt}")
    half_nt = nt // 2
    start = component_index * half_nt
    return data[start : start + half_nt, :]


def select_shot(data, shot_index):
    if data.ndim == 3:
        if shot_index >= data.shape[2]:
            raise ValueError(f"shot_index={shot_index} out of range for shape {data.shape}")
        return data[:, :, shot_index]
    if data.ndim == 2:
        return data
    raise ValueError(f"expected 2D or 3D recording, got shape {data.shape}")


def plot_gather(data, output_file, vmin, vmax):
    nt, nr = data.shape
    extent = [0.0, (nr - 1) * DX / 1000.0, (nt - 1) * DT, 0.0]

    fig, ax = plt.subplots(figsize=(3.0, 4.0))
    fig.subplots_adjust(left=0.15, right=0.90, top=0.88, bottom=0.14)
    image = ax.imshow(
        data,
        cmap="gray",
        aspect="auto",
        extent=extent,
        vmin=vmin,
        vmax=vmax,
    )
    ax.set_xlabel("Distance (km)")
    ax.set_ylabel("Time (s)")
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
    with np.load(DATA_FILE) as npz:
        arrays = {key: np.asarray(npz[key], dtype=np.float32) for key in npz.files}

    arrays["born_sum_wavefield_recording"] = (
        arrays["born1_wavefield_recording"]
        + arrays["born2_wavefield_recording"]
        + arrays["born3_wavefield_recording"]
    )

    plot_items = []
    for key in PLOT_KEYS:
        shot = select_shot(arrays[key], SHOT_INDEX)
        for component_name, component_index in COMPONENTS.items():
            plot_items.append((key, component_name, split_component(shot, component_index)))

    scale_data = []
    for key in SCALE_KEYS:
        shot = select_shot(arrays[key], SHOT_INDEX)
        for component_index in COMPONENTS.values():
            scale_data.append(split_component(shot, component_index))

    scale = max(float(np.nanpercentile(np.abs(data), PERCENTILE)) for data in scale_data)
    if not np.isfinite(scale) or scale == 0:
        vmin = None
        vmax = None
    else:
        vmin = -scale
        vmax = scale
    print(f"common scale: {vmin} {vmax}")

    for key, component_name, data in plot_items:
        output_file = OUTPUT_DIR / f"{short_name(key)}_{component_name}_shot{SHOT_INDEX:03d}.pdf"
        plot_gather(data, output_file, vmin, vmax)


if __name__ == "__main__":
    main()
