#!/usr/bin/env python3
"""Replot saved rank-acquisition experiments without recomputing Hessians."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np


ROOT = Path(__file__).resolve().parent
EXPERIMENT_DIRS = [
    ROOT / "rank_acquisition_experiment1",
    ROOT / "rank_acquisition_experiment2",
    ROOT / "rank_acquisition_experiment3",
]
OUTPUT_DIR = ROOT / "rank_acquisition_replot"
OUTPUT_PATH = OUTPUT_DIR / "rank_vs_source_receiver_pairs_all_freq"


def read_rank_table(input_path: Path) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    with input_path.open("r", encoding="utf-8") as f:
        header = f.readline().strip().split("\t")
        for line in f:
            values = line.strip().split("\t")
            if not values or values == [""]:
                continue
            if len(values) != len(header):
                raise ValueError(f"malformed row in {input_path}: {line.rstrip()}")
            item = dict(zip(header, values))
            rows.append(
                {
                    "frequency_hz": float(item["frequency_hz"]),
                    "case": int(item["case"]),
                    "ns": int(item["ns"]),
                    "nr": int(item["nr"]),
                    "rank": int(item["rank"]),
                }
            )
    return rows


def load_saved_rows(experiment_dirs: list[Path]) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for experiment_dir in experiment_dirs:
        table_path = experiment_dir / "hessian_rank_acquisition.txt"
        if not table_path.exists():
            print(f"skip missing table: {table_path}", flush=True)
            continue
        rows.extend(read_rank_table(table_path))
    if not rows:
        raise RuntimeError("no saved rank rows were found")
    return rows


def plot_rank_vs_source_receiver_pairs(rows: list[dict[str, float]], output_path: Path) -> None:
    colors = {
        10.0: "#0072B2",
        20.0: "#009E73",
        30.0: "#D55E00",
        40.0: "#CC79A7",
    }
    markers = {
        10.0: "o",
        20.0: "s",
        30.0: "^",
        40.0: "D",
    }

    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    for frequency_hz in sorted({float(row["frequency_hz"]) for row in rows}):
        freq_rows = [row for row in rows if float(row["frequency_hz"]) == frequency_hz]
        products = np.array([row["ns"] * row["nr"] for row in freq_rows], dtype=np.float64)
        ranks = np.array([row["rank"] for row in freq_rows], dtype=np.float64)

        order = np.argsort(products)
        products = products[order]
        ranks = ranks[order]

        ax.plot(
            products,
            ranks,
            "-",
            marker=markers.get(frequency_hz, "o"),
            color=colors.get(frequency_hz, "black"),
            linewidth=1.45,
            markersize=4.8,
            label=f"{frequency_hz:g} Hz",
        )

    ax.set_xlabel(r"Number of source-receiver pairs $N_s N_r$")
    ax.set_ylabel(r"Numerical rank ${\rm rank}_{10^{-7}}(\mathbf{H})$")
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
    ax.grid(True, which="both", linewidth=0.4, alpha=0.42)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path.with_suffix(".pdf"), dpi=300, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    rows = load_saved_rows(EXPERIMENT_DIRS)
    plot_rank_vs_source_receiver_pairs(rows, OUTPUT_PATH)
    print(f"saved replot to {OUTPUT_PATH.with_suffix('.pdf')} and {OUTPUT_PATH.with_suffix('.png')}", flush=True)


if __name__ == "__main__":
    main()
