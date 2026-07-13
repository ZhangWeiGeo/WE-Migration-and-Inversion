#!/usr/bin/env python3
"""
Plot velocity and Q models as separate figures.
"""

from pathlib import Path

import matplotlib.pyplot as plt

import constant_q_func as F

plt.rcParams.update({
    "font.size": 15,
    "axes.labelsize": 15,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 15,
})

base_dir = Path('data-mig1')
model_dir = base_dir / 'result1'
out_dir = Path('./plot-result/')
out_dir.mkdir(parents=True, exist_ok=True)

nx = 400
nz = 300
dx = 10.0
dz = 10.0

model_files = (
    ('vel_tmp.bin', 'velocity_model.pdf', 'jet', 'Velocity m/s'),
    ('qp_tmp.bin', 'q_model.pdf', 'jet', 'Q'),
)

models = []
for input_name, output_name, cmap, cbar_label in model_files:
    input_file = model_dir / input_name
    if not input_file.is_file():
        continue

    img = F.fread_file_1d(str(input_file), nx, nz)
    models.append((output_name, cmap, cbar_label, img))

if not models:
    raise FileNotFoundError(f'No readable model files found under {model_dir}')

saved = []
for output_name, cmap, cbar_label, img in models:
    extent = [0.0, nx * dx / 1000.0, nz * dz / 1000.0, 0.0]

    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(
        img,
        aspect='auto',
        cmap=cmap,
        extent=extent,
        interpolation='bilinear',
    )
    ax.set_xlabel('Distance km')
    ax.xaxis.set_label_position('top')
    ax.xaxis.tick_top()
    ax.tick_params(axis='x', bottom=False, labelbottom=False, top=True, labeltop=True)
    ax.set_ylabel('Depth km')
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(cbar_label)
    fig.tight_layout()

    out_file = out_dir / output_name
    fig.savefig(out_file, dpi=150, bbox_inches='tight')
    plt.close(fig)
    saved.append(out_file)
    print(f'Saved {out_file}')
