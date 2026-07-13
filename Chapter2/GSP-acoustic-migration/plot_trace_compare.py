"""Single-trace comparison: true-velocity reflectivity vs each migration result.

Only the middle trace (x = nx/2) is compared, and each migration method is
compared against the true reflectivity in a separate figure.  Saved as PDFs.

by Wei Zhang  2026-06-22
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gsp_func import fread_file_1d

nx, nz = 400, 300
dx, dz = 10, 10
mid = nx // 2                                      # middle trace index
depth = np.arange(nz) * dz / 1000.0               # km

# --- reflectivity from the TRUE velocity model ---------------------------
true_vel = fread_file_1d('./result-gsp3/true_vp_cut.bin', nx, nz)
v = true_vel[:, mid].astype(float)
refl = np.zeros(nz)
refl[1:] = (v[1:] - v[:-1]) / (v[1:] + v[:-1])     # r at interface i


def norm(a):
    m = np.max(np.abs(a))
    return a / m if m > 0 else a


refl_n = norm(refl)

methods = [
    ('phase_shift', 'Phase Shift'),
    ('ssf',         'Split-Step Fourier'),
    ('gsp1',        'GSP (order 1)'),
    ('gsp3',        'GSP (order 3)'),
]

os.makedirs('pdf', exist_ok=True)

for tag, title in methods:
    img = fread_file_1d(os.path.join('./result-%s/' % tag, 'mig-result1.bin'), nx, nz)
    trace = norm(img[:, mid].astype(float))
    cc = float(np.corrcoef(trace, refl_n)[0, 1])   # cross-correlation coefficient
    if cc < 0:                                      # align polarity for shape comparison
        trace = -trace
    fig, ax = plt.subplots(figsize=(3, 8))
    ax.plot(refl_n, depth, color='k', lw=1.2, label='True reflectivity')
    ax.plot(trace, depth, color='r', lw=1.0, label=title)
    ax.set_title('%s\n NCC = %.3f' % (title, abs(cc)), pad=8)
    ax.set_xlabel('Normalized amplitude')
    ax.set_ylabel('Depth (km)')
    ax.set_ylim(depth[-1], depth[0])                # depth increasing downward
    ax.axvline(0, color='0.7', lw=0.6)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='lower right', fontsize=7)
    # fig.suptitle('Middle trace, x = %.2f km' % (mid * dx / 1000.0), y=0.98)
    fig.tight_layout()
    out = 'pdf/trace_compare_%s.pdf' % tag
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    print('saved', out)
