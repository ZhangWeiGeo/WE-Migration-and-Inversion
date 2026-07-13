#!/usr/bin/env python3
"""
Plot middle-trace comparison between true-velocity reflectivity and results.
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

base_dir = Path('data-mig1')
out_dir = Path('./plot-result/')
out_dir.mkdir(parents=True, exist_ok=True)

nx = 400
nz = 300
dx = 10.0
dz = 10.0
mid = nx // 2
depth = np.arange(nz) * dz / 1000.0

image_file = 'total-result1'
result_dirs = ('result1', 'result2', 'result4')
result_labels = {
    'result1': 'A-A',
    'result2': 'Q-A',
    'result4': 'Q-Q',
}

vel_file = base_dir / 'result1' / 'vel_tmp.bin'
true_vel = F.fread_file_1d(str(vel_file), nx, nz)
v = true_vel[:, mid].astype(float)

refl = np.zeros(nz)
refl[1:] = (v[1:] - v[:-1]) / (v[1:] + v[:-1])

refl_max = np.max(np.abs(refl))
if refl_max > 0:
    refl_n = refl / refl_max
else:
    refl_n = refl

images = []
for result_dir in result_dirs:
    input_file = base_dir / result_dir / image_file
    if not input_file.is_file():
        continue

    img = F.fread_file_1d(str(input_file), nx, nz)
    images.append((result_dir, img))

if not images:
    raise FileNotFoundError(f'No readable result files found under {base_dir}')

saved = []
for result_dir, img in images:
    trace = img[:, mid].astype(float)
    trace_max = np.max(np.abs(trace))
    if trace_max > 0:
        trace = trace / trace_max

    cc = np.nan
    if np.std(trace) > 0 and np.std(refl_n) > 0:
        cc = float(np.corrcoef(trace, refl_n)[0, 1])
        if cc < 0:
            trace = -trace

    result_label = result_labels.get(result_dir, result_dir)

    fig, ax = plt.subplots(figsize=(3, 8))
    ax.plot(refl_n, depth, color='k', lw=1.2, label='True reflectivity')
    ax.plot(trace, depth, color='r', lw=1.0, label=result_label)
    # ax.set_title(f'NCC={abs(cc):.3f}', pad=8)
    ax.set_xlabel('Normalized amplitude')
    ax.set_ylabel('Depth km')
    ax.set_ylim(depth[-1], depth[0])
    ax.axvline(0, color='0.7', lw=0.6)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='lower right', fontsize=7)
    fig.tight_layout()

    out_file = out_dir / f'trace_compare_{result_label}_{image_file}.pdf'
    fig.savefig(out_file, bbox_inches='tight')
    plt.close(fig)
    saved.append(out_file)
    print(f'Saved {out_file}')
