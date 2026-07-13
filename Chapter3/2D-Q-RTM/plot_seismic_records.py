#!/usr/bin/env python3
"""
Plot seismic records as separate figures.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import constant_q_func as F

plt.rcParams.update({
    "font.size": 15,
    "axes.labelsize": 15,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 15,
})

base_dir = Path('data-mig1')
out_dir = Path('./plot-record/')
out_dir.mkdir(parents=True, exist_ok=True)

receiver_num = 400
lt = 5000
dx = 10.0
dt = 0.001
sx = 200
sz = 0

shotgather_dirs = ('shotgather1', 'shotgather2', 'shotgather4')
record_prefix = 'obs_shot_z'
record_name = f'{record_prefix}_sx_{sx}_sz_{sz}'

records = []
for shotgather_dir in shotgather_dirs:
    input_file = base_dir / shotgather_dir / record_name
    if not input_file.is_file():
        continue

    record = F.fread_file_1d(str(input_file), receiver_num, lt)
    records.append((shotgather_dir, record))

vmax = 0.2 * max(float(np.max(np.abs(img))) for _, img in records)

saved = []
for shotgather_dir, record in records:
    extent = [0.0, receiver_num * dx / 1000.0, lt * dt, 0.0]
    # vmax = max(float(np.percentile(np.abs(record), 99.0)), 1e-12)

    fig, ax = plt.subplots(figsize=(6, 9))
    im = ax.imshow(
        record,
        aspect='auto',
        cmap='gray',
        vmin=-vmax,
        vmax=vmax,
        extent=extent,
        interpolation='bilinear',
    )
    ax.set_xlabel('Receiver distance km')
    ax.xaxis.set_label_position('top')
    ax.xaxis.tick_top()
    ax.tick_params(axis='x', bottom=False, labelbottom=False, top=True, labeltop=True)
    ax.set_ylabel('Time s')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()

    out_file = out_dir / f'{shotgather_dir}_{record_name}.pdf'
    fig.savefig(out_file, dpi=150, bbox_inches='tight')
    plt.close(fig)
    saved.append(out_file)
    print(f'Saved {out_file}')

if not saved:
    raise FileNotFoundError(f'No readable seismic records found under {base_dir}')
