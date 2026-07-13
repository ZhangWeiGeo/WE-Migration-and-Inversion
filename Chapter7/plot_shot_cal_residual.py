import os
import pickle
from pathlib import Path

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "./.matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker


DATA_ROOT = Path("../../Data/Chapter7-data")
SOLVER_FILES = {
    "born": DATA_ROOT / "1order-born/solver_dict.pkl",
    "lbfgs": DATA_ROOT / "2order-lbfgs/solver_dict.pkl",
}
OBS_FILE = DATA_ROOT / "obs_shot_all.npz"
OUTPUT_DIR = Path("plots_shot")
SHOT_INDEX = 8
DT = 0.002
DX = 20.0
COMPONENTS = {
    "ux": 0,
    "uz": 1,
}


class FakeCupyArray:
    def __new__(cls, *args, **kwargs):
        obj = object.__new__(cls)
        obj.args = args
        obj.kwargs = kwargs
        return obj

    def __setstate__(self, state):
        self.state = state


class SolverUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("cupy"):
            return FakeCupyArray
        return super().find_class(module, name)


def read_solver_dict(filename):
    try:
        with open(filename, "rb") as f:
            return SolverUnpickler(f).load()
    except Exception as exc:
        print(f"skip {filename}: {exc}")
        return None


def to_numpy(array):
    return np.asarray(array, dtype=np.float32)


def read_obs(filename):
    with np.load(filename) as data:
        if "obs_shot_all" in data:
            return np.asarray(data["obs_shot_all"], dtype=np.float32)
        if len(data.files) != 1:
            raise KeyError(f"{filename}: expected obs_shot_all or one array, got {data.files}")
        return np.asarray(data[data.files[0]], dtype=np.float32)


def select_last_array(values):
    if isinstance(values, (list, tuple)):
        if len(values) == 0:
            return None
        return values[-1]
    return values


def select_shot(array, shot_index):
    array = to_numpy(array)
    if array.ndim == 3:
        if shot_index >= array.shape[2]:
            raise ValueError(f"shot_index={shot_index} out of range for shape {array.shape}")
        return array[:, :, shot_index]
    if array.ndim == 2:
        return array
    raise ValueError(f"expected 2D or 3D shot gather, got shape {array.shape}")


def split_component(data, component_index):
    nt = data.shape[0]
    if nt % 2 != 0:
        raise ValueError(f"expected ux/uz concatenated time axis with even nt, got {nt}")
    half_nt = nt // 2
    start = component_index * half_nt
    return data[start : start + half_nt, :]


def plot_shot_gather(data, output_file, vmin, vmax):
    nt, nr = data.shape
    extent = [0.0, (nr - 1) * DX / 1000.0, (nt - 1) * DT, 0.0]

    fig, ax = plt.subplots(figsize=(3, 4.0))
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
    obs_all = read_obs(OBS_FILE)
    obs_shot = select_shot(obs_all, SHOT_INDEX)
    plot_items = [("obs", "obs", obs_shot)]

    for solver_name, filename in SOLVER_FILES.items():
        solver_dict = read_solver_dict(filename)
        if solver_dict is None:
            continue

        residual_array = select_last_array(solver_dict.get("residual", []))
        if residual_array is None:
            print(f"skip {solver_name} residual: empty")
            continue

        residual_shot = select_shot(residual_array, SHOT_INDEX)
        cal_shot = residual_shot + obs_shot
        plot_items.append((solver_name, "cal", cal_shot))
        plot_items.append((solver_name, "residual", residual_shot))

    component_plot_items = []
    for solver_name, key, shot in plot_items:
        for component_name, component_index in COMPONENTS.items():
            component_plot_items.append(
                (solver_name, key, component_name, split_component(shot, component_index))
            )

    scale = max(float(np.nanpercentile(np.abs(data), 98.5)) for _, _, _, data in component_plot_items)
    if not np.isfinite(scale) or scale == 0:
        vmin = None
        vmax = None
    else:
        vmin = -scale
        vmax = scale

    for solver_name, key, component_name, shot in component_plot_items:
        output_file = OUTPUT_DIR / f"{solver_name}_{key}_{component_name}_shot{SHOT_INDEX:03d}.pdf"
        plot_shot_gather(shot, output_file, vmin, vmax)


if __name__ == "__main__":
    main()
