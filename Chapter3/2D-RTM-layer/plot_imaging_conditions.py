#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Plot acoustic RTM imaging-condition results from binary files.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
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

base_dir = Path('./acoustic-rtm-output')
result_dir = base_dir / 'result'
shot_dir = base_dir / 'shotgather'
figure_dir = base_dir / 'figure'
figure_dir.mkdir(parents=True, exist_ok=True)

nx = 300
nz = 200
dx = 10.0
dz = 10.0
lt = 2000
dt = 0.001
shot_plot_tmin = 1.0


extent_model = [0.0, nx * dx / 1000.0, nz * dz / 1000.0, 0.0]

model_files = [
    ('true_velocity.bin', 'true_velocity.eps', 'Velocity m/s', 'jet'),
    ('migration_velocity.bin', 'migration_velocity.pdf', 'Migration velocity m/s', 'jet'),
]

models = []
for input_name, output_name, label, cmap in model_files:
    input_file = result_dir / input_name
    if not input_file.is_file():
        continue
    img = F.fread_file_1d(str(input_file), nx, nz)
    models.append((output_name, label, cmap, img))

for output_name, label, cmap, img in models:
    fig, ax = plt.subplots(figsize=(6, 3.8))
    im = ax.imshow(img, aspect='auto', cmap=cmap, extent=extent_model, interpolation='nearest')
    ax.set_xlabel('Distance km')
    ax.xaxis.set_label_position('top')
    ax.xaxis.tick_top()
    ax.tick_params(axis='x', bottom=False, labelbottom=False, top=True, labeltop=True)
    ax.set_ylabel('Depth km')
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(label)
    fig.tight_layout()
    out_file = figure_dir / output_name
    fig.savefig(out_file, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out_file}')





shot_file = shot_dir / 'shot_sx_middle_direct_muted.bin'
if not shot_file.is_file():
    shot_file = shot_dir / 'shot_sx_middle.bin'
if shot_file.is_file():
    shot = F.fread_file_1d(str(shot_file), nx, lt)
    shot_t0 = max(0, min(int(round(shot_plot_tmin / dt)), lt - 1))
    shot_plot = shot[shot_t0:, :]
    extent_shot = [0.0, nx * dx / 1000.0, lt * dt, shot_t0 * dt]
    vmax_shot = float(np.percentile(np.abs(shot_plot), 99.6))

    fig, ax = plt.subplots(figsize=(6, 3.8))
    im = ax.imshow(
        shot_plot,
        aspect='auto',
        cmap='gray',
        vmin=-vmax_shot,
        vmax=vmax_shot,
        extent=extent_shot,
        interpolation='none',
    )
    ax.set_xlabel('Distance km')
    ax.xaxis.set_label_position('top')
    ax.xaxis.tick_top()
    ax.tick_params(axis='x', bottom=False, labelbottom=False, top=True, labeltop=True)
    ax.set_ylabel('Time s')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    out_file = figure_dir / 'shot_gather.pdf'
    fig.savefig(out_file, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out_file}')

image_files = [
    ('cc.bin', 'cc.pdf', 'Cross-correlation'),
    ('cc_normalized.bin', 'cc_normalized.pdf', 'Source-normalized CC'),
    ('angle_weighted.bin', 'angle_weighted.pdf', 'Angle-weighted CC'),
    ('angle_weighted_normalized.bin', 'angle_weighted_normalized.pdf', 'Normalized angle-weighted CC'),
    ('deconvolution.bin', 'deconvolution.pdf', 'Deconvolution'),
    ('excitation_amplitude.bin', 'excitation_amplitude.pdf', 'Excitation amplitude'),
    ('inverse_scattering.bin', 'inverse_scattering.pdf', 'Inverse scattering'),
]

images = []
for input_name, output_name, title in image_files:
    input_file = result_dir / input_name
    if not input_file.is_file():
        continue
    img = F.fread_file_1d(str(input_file), nx, nz)
    images.append((output_name, title, img))

if images:
    # vmax_all = max(float(np.percentile(np.abs(img), 98.0)) for _, _, img in images)

    for output_name, title, img in images:
        
        vmax_all = 0.5 * np.max( np.abs(img) )
        
        fig, ax = plt.subplots(figsize=(6, 3.8))
        im = ax.imshow(
            img,
            aspect='auto',
            cmap='gray',
            vmin=-vmax_all,
            vmax=vmax_all,
            extent=extent_model,
            interpolation='none',
        )
        # ax.set_title(title)
        ax.set_xlabel('Distance km')
        ax.xaxis.set_label_position('top')
        ax.xaxis.tick_top()
        ax.tick_params(axis='x', bottom=False, labelbottom=False, top=True, labeltop=True)
        ax.set_ylabel('Depth km')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        out_file = figure_dir / output_name
        fig.savefig(out_file, dpi=350, bbox_inches='tight')
        plt.close(fig)
        print(f'Saved {out_file}')

if not models and not shot_file.is_file() and not images:
    raise FileNotFoundError(f'No readable binary files found under {base_dir}')
