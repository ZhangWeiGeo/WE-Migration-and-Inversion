"""True velocity model and migration (smoothed) velocity model in separate figures.

Saved as PDFs.  by Wei Zhang  2026-06-22
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gsp_func import fread_file_1d

nx, nz = 400, 300
dx, dz = 10, 10                                       # metres
extent = [0, nx * dx / 1000.0, nz * dz / 1000.0, 0]   # km, depth top-down


plt.rcParams.update({
    "font.size": 13,
    "axes.labelsize": 13,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 13,
})


src = './result-gsp3/'                                # velocity files are identical across methods
true_vel = fread_file_1d(os.path.join(src, 'true_vp_cut.bin'), nx, nz)
mig_vel = fread_file_1d(os.path.join(src, 'vp_cut.bin'), nx, nz)

vmin = min(true_vel.min(), mig_vel.min())
vmax = max(true_vel.max(), mig_vel.max())

panels = [
    ('true_velocity', true_vel, 'True velocity model'),
    ('migration_velocity', mig_vel, 'Migration velocity model (smoothed)'),
]

os.makedirs('pdf', exist_ok=True)

for tag, data, title in panels:
    fig, ax = plt.subplots(figsize=(6, 4.3))
    im = ax.imshow(data, aspect='auto', cmap='jet',
                   vmin=vmin, vmax=vmax, extent=extent)
    ax.xaxis.set_ticks_position('top')                # x axis on top
    ax.xaxis.set_label_position('top')
    ax.set_xlabel('Distance (km)')
    ax.set_ylabel('Depth (km)')
    # ax.set_title(title, pad=22)
    cbar = fig.colorbar(im, ax=ax, shrink=0.9, pad=0.02)
    cbar.set_label('Velocity (m/s)')
    fig.tight_layout()
    out = 'pdf/velocity_models_%s.pdf' % tag
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    print('saved', out)
