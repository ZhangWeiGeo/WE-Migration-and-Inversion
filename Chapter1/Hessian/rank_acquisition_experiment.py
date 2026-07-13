#!/usr/bin/env python3
"""Rank experiment for different source-receiver distributions.

The setup matches the table in the text.  The expensive calculation is guarded by
--run so the script documents the experiment without launching it accidentally.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from hessian_common import (
    HessianModel,
    build_exact_hessian_from_autocorrelation,
    numerical_rank_from_hessian,
    surface_receivers,
    surface_sources,
)

OUTPUT_DIR = Path(__file__).resolve().parent / "rank_acquisition_experiment"
RANK_TABLE_PATH = OUTPUT_DIR / "hessian_rank_acquisition.txt"
PLOT_DATA_PATH = OUTPUT_DIR / "hessian_rank_plot_data.txt"
RANK_NPZ_PATH = OUTPUT_DIR / "hessian_rank_acquisition.npz"


CASES = [
    (1, 1, 4),
    (2, 1, 16),
    (3, 1, 64),
    (4, 2, 128),
    (5, 8, 128),
    (6, 32, 128),
]
FREQUENCIES_HZ = (40, 30, 20, 10)
PLOT_STYLE = {
    "line_color": "lightskyblue",
    "line_style": "o-",
    "line_width": 1.3,
    "marker_size": 4.5,
    "figure_size": (4.8, 3.0),
    "grid_alpha": 0.45,
}


def rank_row_from_hessian(
    H: np.ndarray,
    model: HessianModel,
    frequency_hz: float,
    case_id: int,
    ns: int,
    nr: int,
    eps: float,
) -> dict[str, float]:
    rank, eigvals = numerical_rank_from_hessian(H, eps=eps)
    lam_max = float(eigvals[-1]) if eigvals.size else 0.0
    positive = eigvals[eigvals > lam_max * eps] if lam_max > 0.0 else np.array([])
    lam_min_kept = float(positive[0]) if positive.size else 0.0
    row = {
        "frequency_hz": frequency_hz,
        "case": case_id,
        "ns": ns,
        "nr": nr,
        "rank": rank,
        "nm": model.nm,
        "nd": ns * nr * model.nt,
        "lambda_max": lam_max,
        "lambda_min_kept": lam_min_kept,
    }
    return row


def write_text_table(rows: list[dict[str, float]], output_path: Path) -> None:
    lines = [
        "frequency_hz\tcase\tns\tnr\tns_nr\trank\tnm\tnd\tlambda_max\tlambda_min_kept",
    ]
    for row in rows:
        lines.append(
            f"{row['frequency_hz']:.8g}\t"
            f"{int(row['case'])}\t"
            f"{int(row['ns'])}\t"
            f"{int(row['nr'])}\t"
            f"{int(row['ns'] * row['nr'])}\t"
            f"{int(row['rank'])}\t"
            f"{int(row['nm'])}\t"
            f"{int(row['nd'])}\t"
            f"{row['lambda_max']:.16e}\t"
            f"{row['lambda_min_kept']:.16e}"
        )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def read_text_table(input_path: Path) -> list[dict[str, float]]:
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
                    "nm": int(item["nm"]),
                    "nd": int(item["nd"]),
                    "lambda_max": float(item["lambda_max"]),
                    "lambda_min_kept": float(item["lambda_min_kept"]),
                }
            )
    return rows


def write_plot_data(rows: list[dict[str, float]], output_path: Path) -> None:
    lines = ["frequency_hz\tns_nr\trank\tcase"]
    for row in rows:
        lines.append(
            f"{row['frequency_hz']:.8g}\t"
            f"{int(row['ns'] * row['nr'])}\t"
            f"{int(row['rank'])}\t"
            f"{int(row['case'])}"
        )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def write_npz_table(rows: list[dict[str, float]], output_path: Path) -> None:
    columns = (
        "frequency_hz",
        "case",
        "ns",
        "nr",
        "rank",
        "nm",
        "nd",
        "lambda_max",
        "lambda_min_kept",
    )
    arrays = {
        column: np.array([row[column] for row in rows], dtype=np.float64)
        for column in columns
    }
    np.savez(output_path, **arrays)


def plot_rank_vs_acquisition(
    rows: list[dict[str, float]],
    output_path: Path,
    *,
    line_color: str = "black",
    line_style: str = "o-",
    line_width: float = 1.3,
    marker_size: float = 4.5,
    figure_size: tuple[float, float] = (4.8, 3.0),
    grid_alpha: float = 0.45,
) -> None:
    for frequency_hz in sorted({float(row["frequency_hz"]) for row in rows}):
        freq_rows = [row for row in rows if float(row["frequency_hz"]) == frequency_hz]
        products = np.array([row["ns"] * row["nr"] for row in freq_rows], dtype=np.float64)
        ranks = np.array([row["rank"] for row in freq_rows], dtype=np.float64)
        cases = [int(row["case"]) for row in freq_rows]

        order = np.argsort(products)
        products = products[order]
        ranks = ranks[order]
        cases = [cases[i] for i in order]

        fig, ax = plt.subplots(figsize=figure_size)
        ax.plot(products, ranks, line_style, color=line_color, linewidth=line_width, markersize=marker_size)
        for product, rank, case_id in zip(products, ranks, cases):
            ax.annotate(
                str(case_id),
                (product, rank),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                fontsize=7,
            )
        ax.set_xlabel(r"Number of source-receiver pairs $N_s N_r$")
        ax.set_ylabel(r"Numerical rank ${\rm rank}_{10^{-7}}(\mathbf{H})$")
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
        ax.grid(True, which="both", linewidth=0.4, alpha=grid_alpha)
        fig.tight_layout()
        freq_name = f"{frequency_hz:g}".replace(".", "p")
        freq_path = output_path.with_name(f"{output_path.name}_{freq_name}hz")
        fig.savefig(freq_path.with_suffix(".pdf"), dpi=300, bbox_inches="tight")
        fig.savefig(freq_path.with_suffix(".png"), dpi=300, bbox_inches="tight")
        plt.close(fig)


def plot_rank_vs_acquisition_from_saved_tables(
    experiment_dirs: list[Path] | tuple[Path, ...],
    output_path: Path,
    *,
    table_name: str = "hessian_rank_acquisition.txt",
    figure_size: tuple[float, float] = (4.8, 3.0),
    line_width: float = 1.4,
    marker_size: float = 4.8,
    grid_alpha: float = 0.45,
) -> None:
    """Replot rank curves from saved rank tables without recomputing Hessians."""
    rows: list[dict[str, float]] = []
    for experiment_dir in experiment_dirs:
        table_path = experiment_dir / table_name
        if not table_path.exists():
            print(f"skip missing rank table: {table_path}", flush=True)
            continue
        rows.extend(read_text_table(table_path))

    if not rows:
        raise ValueError("no rank rows found in saved experiment tables")

    colors = [
        "#0072B2",  # blue
        "#009E73",  # green
        "#D55E00",  # vermillion
        "#CC79A7",  # reddish purple
        "#E69F00",  # orange
        "#56B4E9",  # sky blue
    ]
    markers = ["o", "s", "^", "D", "v", "P"]

    fig, ax = plt.subplots(figsize=figure_size)
    for i, frequency_hz in enumerate(sorted({float(row["frequency_hz"]) for row in rows})):
        freq_rows = [row for row in rows if float(row["frequency_hz"]) == frequency_hz]
        products = np.array([row["ns"] * row["nr"] for row in freq_rows], dtype=np.float64)
        ranks = np.array([row["rank"] for row in freq_rows], dtype=np.float64)

        order = np.argsort(products)
        products = products[order]
        ranks = ranks[order]

        ax.plot(
            products,
            ranks,
            marker=markers[i % len(markers)],
            linestyle="-",
            color=colors[i % len(colors)],
            linewidth=line_width,
            markersize=marker_size,
            label=f"{frequency_hz:g} Hz",
        )

    ax.set_xlabel(r"Number of source-receiver pairs $N_s N_r$")
    ax.set_ylabel(r"Numerical rank ${\rm rank}_{10^{-7}}(\mathbf{H})$")
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
    ax.grid(True, which="both", linewidth=0.4, alpha=grid_alpha)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path.with_suffix(".pdf"), dpi=300, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_outputs(rows: list[dict[str, float]]) -> None:
    write_text_table(rows, RANK_TABLE_PATH)
    write_plot_data(rows, PLOT_DATA_PATH)
    write_npz_table(rows, RANK_NPZ_PATH)
    print(f"updated rank outputs with {len(rows)} completed case(s)", flush=True)





parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--run", type=int, default=1, help="actually build Hessian matrices and compute ranks")
parser.add_argument("--eps", type=float, default=1e-7, help="relative eigenvalue threshold")
parser.add_argument("--frequencies", type=float, nargs="+", default=list(FREQUENCIES_HZ), help="frequencies in Hz")
parser.add_argument("--nx", type=int, default=128, help="model x grid for the expensive rank experiment")
parser.add_argument("--nz", type=int, default=64, help="model z grid for the expensive rank experiment")
parser.add_argument("--dx", type=float, default=10.0)
parser.add_argument("--dz", type=float, default=10.0)
parser.add_argument("--nt", type=int, default=1200)
parser.add_argument(
    "--plot-only",
    action="store_true",
    help="read saved rank results and regenerate plots without recomputing Hessians",
)
parser.add_argument(
    "--rank-table",
    type=Path,
    default=RANK_TABLE_PATH,
    help="saved rank table used by --plot-only",
)
args = parser.parse_args()


if args.plot_only:
    rows = read_text_table(args.rank_table)
    if not rows:
        raise SystemExit(f"no rank rows found in {args.rank_table}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_plot_data(rows, PLOT_DATA_PATH)
    write_npz_table(rows, RANK_NPZ_PATH)
    plot_rank_vs_acquisition(
        rows,
        OUTPUT_DIR / "hessian_rank_vs_source_receiver_pairs",
        **PLOT_STYLE,
    )
    print(f"replotted {len(rows)} saved rank row(s) from {args.rank_table}", flush=True)
    raise SystemExit(0)





print("Rank cases to compute:", flush=True)
for case_id, ns, nr in CASES:
    print(f"  case {case_id}: Ns={ns}, Nr={nr}", flush=True)
print(f"frequencies={', '.join(f'{freq:g} Hz' for freq in args.frequencies)}", flush=True)
print(f"model nm={args.nx * args.nz}, nt={args.nt}, eps={args.eps:g}", flush=True)

if not args.run:
    print("Dry run only. Add --run to compute the ranks; this can be expensive.", flush=True)
    raise SystemExit(0)




OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
rows = []



for frequency_hz in args.frequencies:
    model = HessianModel(
        nx=args.nx,
        nz=args.nz,
        dx=args.dx,
        dz=args.dz,
        v0=2000.0,
        fm=frequency_hz,
        dt=0.001,
        nt=args.nt,
    )
    print(f"Starting frequency {frequency_hz:g} Hz", flush=True)

    for case_id, ns, nr in CASES:
        sources = surface_sources(model.nx, model.dx, ns)
        receivers = surface_receivers(model.nx, model.dx, nr)
        print(
            f"freq={frequency_hz:g} Hz, case {case_id}: "
            f"generating H for Ns={ns}, Nr={nr}, Ns*Nr={ns * nr} ...",
            flush=True,
        )
        H = build_exact_hessian_from_autocorrelation(model, sources, receivers)
        print(
            f"freq={frequency_hz:g} Hz, case {case_id}: "
            f"H generated with shape={H.shape}, computing numerical rank ...",
            flush=True,
        )

        row = rank_row_from_hessian(H, model, frequency_hz, case_id, ns, nr, args.eps)
        rows.append(row)
        print(
            f"freq={frequency_hz:g} Hz, case {case_id}: rank={int(row['rank'])}/{model.nm}, "
            f"nd={int(row['nd'])}, lambda_max={row['lambda_max']:.6e}, "
            f"lambda_min_kept={row['lambda_min_kept']:.6e}",
            flush=True,
        )
        write_outputs(rows)



# Plot section: adjust colors, line styles, marker sizes, and figure size in PLOT_STYLE.
plot_rank_vs_acquisition(
    rows,
    OUTPUT_DIR / "hessian_rank_vs_source_receiver_pairs",
    **PLOT_STYLE,
)

print(f"rank results saved to {OUTPUT_DIR}", flush=True)
