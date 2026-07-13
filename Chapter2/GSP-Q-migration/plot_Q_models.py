"""True Q model and migration (smoothed) Q model in separate figures.

Saved as PDFs.  by Wei Zhang  2026-06-22
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gsp_func import fread_file_1d

nx, nz = 400, 300
dx, dz = 10, 10                                       # metres
extent = [0, nx * dx / 1000.0, nz * dz / 1000.0, 0]   # km, depth top-down

src = './result-gsp3-q-q/'
true_q = fread_file_1d(os.path.join(src, 'true_qp_cut.bin'), nx, nz)
mig_q = fread_file_1d(os.path.join(src, 'qp_cut.bin'), nx, nz)

vmin = min(true_q.min(), mig_q.min())
vmax = max(true_q.max(), mig_q.max())

panels = [
    ('true_q_model', true_q, 'True Q model'),
    ('migration_q_model', mig_q, 'Migration Q model (smoothed)'),
]

os.makedirs('pdf', exist_ok=True)

for tag, data, title in panels:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    im = ax.imshow(data, aspect='auto', cmap='jet',
                   vmin=vmin, vmax=vmax, extent=extent)
    ax.xaxis.set_ticks_position('top')
    ax.xaxis.set_label_position('top')
    ax.set_xlabel('Distance (km)')
    ax.set_ylabel('Depth (km)')
    # ax.set_title(title, pad=22)
    cbar = fig.colorbar(im, ax=ax, shrink=0.9, pad=0.02)
    cbar.set_label('Q')
    fig.tight_layout()
    out = 'pdf/q_models_%s.pdf' % tag
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    print('saved', out)
