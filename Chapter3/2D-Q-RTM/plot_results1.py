#!/usr/bin/env python3
"""
Plot migration result images as separate figures.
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
out_dir = Path('./plot-result/')
out_dir.mkdir(parents=True, exist_ok=True)

nx = 400
nz = 300
dx = 10.0
dz = 10.0

result_dirs = ('result1', 'result2', 'result4')
result_labels = {
    'result1': 'a-a',
    'result2': 'q-a',
    'result4': 'q-q',
}
image_files = ('total-result1', )

images = []
for result_dir in result_dirs:
    for image_file in image_files:
        input_file = base_dir / result_dir / image_file
        if not input_file.is_file():
            continue

        img = F.fread_file_1d(str(input_file), nx, nz)
        images.append((result_dir, image_file, img))

if not images:
    raise FileNotFoundError(f'No readable result files found under {base_dir}')

vmaxplot = 0.2 * max(float(np.max(np.abs(img))) for _, _, img in images)
# vmaxplot = max(vmaxplot, 1e-12)

saved = []
for result_dir, image_file, img in images:
    extent = [0.0, nx * dx / 1000.0, nz * dz / 1000.0, 0.0]

    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(
        img,
        aspect='auto',
        cmap='gray',
        vmin=-vmaxplot,
        vmax=vmaxplot,
        extent=extent,
        interpolation='bilinear',
    )
    ax.set_xlabel('Distance km')
    ax.xaxis.set_label_position('top')
    ax.xaxis.tick_top()
    ax.tick_params(axis='x', bottom=False, labelbottom=False, top=True, labeltop=True)
    ax.set_ylabel('Depth km')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()

    result_label = result_labels.get(result_dir, result_dir)
    out_file = out_dir / f'{result_label}_{image_file}.pdf'
    fig.savefig(out_file, dpi=150, bbox_inches='tight')
    plt.close(fig)
    saved.append(out_file)
    print(f'Saved {out_file}')
