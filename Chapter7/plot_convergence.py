import os
import pickle
from pathlib import Path

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "./.matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


SOLVER_FILES = {
    "1order-Born-CGLS": Path("../../Data/Chapter7-data/1order-born/solver_dict.pkl"),
    # "2order-Born-cg": Path("../../Data/Chapter7-data/2order-cg/solver_dict.pkl"),
    "2order-Born-LBFGS": Path("../../Data/Chapter7-data/2order-lbfgs/solver_dict.pkl"),
}


def read_solver_dict(filename):
    try:
        with open(filename, "rb") as f:
            return pickle.load(f)
    except Exception as exc:
        print(f"skip {filename}: {exc}")
        return None


def as_float_array(values):
    return np.asarray(values, dtype=np.float64)


def plot_metric(solver_dicts, key, ylabel, output_file, logy=True):
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    fig.subplots_adjust(left=0.16, right=0.96, top=0.92, bottom=0.16)

    for name, solver_dict in solver_dicts.items():
        if key not in solver_dict:
            continue
        values = as_float_array(solver_dict[key])
        iterations = np.arange(1, values.size + 1)
        ax.plot(iterations, values, linewidth=1.6, label=name)

    ax.set_xlabel("Iteration")
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.45)
    ax.legend(frameon=False)
    if logy:
        ax.set_yscale("log")

    fig.savefig(output_file, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"write {output_file}")


def main():
    output_dir = Path("plots_convergence")
    output_dir.mkdir(exist_ok=True)

    solver_dicts = {}
    for name, filename in SOLVER_FILES.items():
        solver_dict = read_solver_dict(filename)
        if solver_dict is not None:
            solver_dicts[name] = solver_dict

    plot_metric(solver_dicts, "residual_l2", "Residual L2", output_dir / "residual_l2.pdf")


if __name__ == "__main__":
    main()
