"""
Plot saved outputs from test_modeling_CPML2.py.

Usage:
    python plot_modeling_CPML2.py
    python plot_modeling_CPML2.py cpml-modeling2-3
"""

import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))

from params_3d import PML_sochacki, PML_convolution, PML_sponge
from plot_utils import plot_wavelet, plot_pml_attenuation


def plot_name(label):
    return label.replace(" ", "_")


def load_summary(data_dir):
    with open(os.path.join(data_dir, 'simulation_summary.json'), 'r') as f:
        return json.load(f)


def plot_velocity_model_2d(vp, summary, save_path):
    """Plot one x-z velocity slice because the model is laterally 2-D."""
    iy_mid = int(summary['ny']) // 2
    x_axis_km = np.arange(int(summary['nx'])) * float(summary['dx']) / 1000.0
    z_axis_km = np.arange(int(summary['nz'])) * float(summary['dz']) / 1000.0

    fig, ax = plt.subplots(figsize=(4, 3))
    im = ax.imshow(
        vp[:, iy_mid, :],
        aspect='auto',
        cmap='jet',
        origin='upper',
        extent=[x_axis_km[0], x_axis_km[-1], z_axis_km[-1], z_axis_km[0]],
        interpolation='nearest',
    )
    ax.set_xlabel('Distance [km]')
    ax.set_ylabel('Depth [km]')
    ax.xaxis.set_label_position('top')
    ax.xaxis.tick_top()
    ax.tick_params(axis='x', bottom=False, labelbottom=False, top=True, labeltop=True)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Velocity [m/s]')
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  saved: {save_path}')


def plot_recording_slices(recording, geometry, summary, label, save_path,
                          time_seconds=None, perc=99.0, clip_value=None):
    rec_shape = tuple(int(v) for v in geometry['rec_shape'])
    lt = int(summary['lt'])
    dt = float(summary['dt'])
    if time_seconds is None:
        time_seconds = min(0.7 * float(summary['t_total']), (lt - 1) * dt)
    it = max(0, min(int(round(time_seconds / dt)), lt - 1))

    rec_3d = recording.reshape((lt,) + rec_shape)
    gather_xy = rec_3d[it]

    ny_rec, nx_rec = rec_shape
    ix_mid = nx_rec // 2
    iy_mid = ny_rec // 2

    gx_km = geometry['gx_values'] * float(summary['dx']) / 1000.0
    gy_km = geometry['gy_values'] * float(summary['dy']) / 1000.0
    t_axis = np.arange(lt, dtype=np.float32) * dt

    if clip_value is None:
        clip_value = float(np.percentile(np.abs(recording), perc))
    clip_value = max(clip_value, 1e-30)
    image_kw = dict(
        aspect='auto',
        cmap='RdBu_r',
        origin='upper',
        vmin=-clip_value,
        vmax=clip_value,
        interpolation='none',
    )

    fig = plt.figure(figsize=(10, 8))
    grid = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.0], hspace=0.42)
    ax_tx = fig.add_subplot(grid[0, 0:2])
    ax_ty = fig.add_subplot(grid[0, 2:4])
    ax_xy = fig.add_subplot(grid[1, 1:3])

    im = ax_tx.imshow(
        rec_3d[:, iy_mid, :],
        extent=[gx_km[0], gx_km[-1], t_axis[-1], t_axis[0]],
        **image_kw,
    )
    ax_tx.set_title(f't-x slice  y={int(geometry["gy_values"][iy_mid])}')
    ax_tx.set_xlabel('x [km]', labelpad=6)
    ax_tx.set_ylabel('time [s]')
    ax_tx.xaxis.set_label_position('top')
    ax_tx.xaxis.tick_top()
    ax_tx.tick_params(axis='x', bottom=False, labelbottom=False, top=True, labeltop=True)

    ax_ty.imshow(
        rec_3d[:, :, ix_mid],
        extent=[gy_km[0], gy_km[-1], t_axis[-1], t_axis[0]],
        **image_kw,
    )
    ax_ty.set_title(f't-y slice  x={int(geometry["gx_values"][ix_mid])}')
    ax_ty.set_xlabel('y [km]', labelpad=6)
    ax_ty.set_ylabel('')
    ax_ty.tick_params(axis='y', left=False, labelleft=False)
    ax_ty.xaxis.set_label_position('top')
    ax_ty.xaxis.tick_top()
    ax_ty.tick_params(axis='x', bottom=False, labelbottom=False, top=True, labeltop=True)

    ax_xy.imshow(
        gather_xy,
        extent=[gx_km[0], gx_km[-1], gy_km[-1], gy_km[0]],
        **image_kw,
    )
    ax_xy.set_title(f'x-y slice  t={it * dt:.3f} s', pad=10)
    ax_xy.set_xlabel('x [km]', labelpad=6)
    ax_xy.set_ylabel('y [km]')
    ax_xy.xaxis.set_label_position('top')
    ax_xy.xaxis.tick_top()
    ax_xy.tick_params(axis='x', bottom=False, labelbottom=False, top=True, labeltop=True)

    cbar = fig.colorbar(im, ax=[ax_tx, ax_ty, ax_xy], fraction=0.025, pad=0.02)
    cbar.set_label('Amplitude')
    fig.suptitle(f'{label}  horizontal receiver record slices'
                 f'  z={int(geometry["gz_value"])}', fontsize=12)
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  saved: {save_path}')


def plot_centre_trace(recording, geometry, summary, label, save_path, color):
    rec_shape = tuple(int(v) for v in geometry['rec_shape'])
    centre_index = np.ravel_multi_index(
        (rec_shape[0] // 2, rec_shape[1] // 2),
        rec_shape,
    )
    t_axis = np.arange(int(summary['lt']), dtype=np.float32) * float(summary['dt'])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(t_axis, recording[:, centre_index], lw=1.0, color=color)
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Amplitude')
    ax.set_title(f'{label} centre receiver trace')
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  saved: {save_path}')


def plot_params(summary, save_path, colors):
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.set_axis_off()

    param_lines = [
        ('-- Inner grid ------------------------------------------', 'dimgray'),
        (f"  nx = {summary['nx']}   ny = {summary['ny']}   nz = {summary['nz']}",
         'steelblue'),
        (f"  dx = dy = dz = {summary['dx']:.0f} m", 'steelblue'),
        ('-- Time ------------------------------------------------', 'dimgray'),
        (f"  dt = {summary['dt'] * 1e3:.1f} ms", 'firebrick'),
        (f"  lt = {summary['lt']}   t_total = {summary['t_total']:.2f} s",
         'firebrick'),
        ('-- Wavelet / FD ----------------------------------------', 'dimgray'),
        (f"  f0 = {summary['peak_freq']:.0f} Hz   FD_order = {summary['FD_order']}",
         'darkorchid'),
        (f"  lambda = {summary['vp_min'] / summary['peak_freq']:.0f} m"
         f" = {summary['lambda_grid_points']:.1f} grid points", 'darkorchid'),
        ('-- Horizontal receiver grid ----------------------------', 'dimgray'),
        (f"  nr = {summary['receiver']['nr']}   "
         f"shape = {summary['receiver']['rec_shape']}   "
         f"z = {summary['receiver']['gz_value']}   "
         f"stride = {summary['receiver']['receiver_stride']}", 'teal'),
        ('-- PML boundary width / padded grid --------------------', 'dimgray'),
    ]

    for label in summary['labels_sorted']:
        padded = summary['padded_shape'][label]
        padded_mpts = np.prod(padded) / 1e6
        param_lines.append((
            f"  {label:<16s}  PML width = {summary['pml_width'][label]:2d} pts"
            f"   ({padded[0]}x{padded[1]}x{padded[2]}) = {padded_mpts:.1f}M pts",
            colors[label],
        ))

    y = 0.96
    for text_string, text_color in param_lines:
        ax.text(
            0.03, y, text_string,
            transform=ax.transAxes,
            fontsize=9.5, color=text_color,
            va='top', ha='left',
            fontfamily='monospace',
        )
        y -= 0.068

    fig.suptitle('Simulation parameters', fontsize=12, y=0.99)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  saved: {save_path}')


def plot_bar_charts(summary, data_dir, colors):
    labels = summary['labels_sorted']
    x = np.arange(len(labels))
    bar_colors = [colors[label] for label in labels]
    pml_widths = [summary['pml_width'][label] for label in labels]

    elapsed = [summary['forward_elapsed_seconds'][label] for label in labels]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(x, elapsed, color=bar_colors, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f'{label}\nPML width = {pml_width} pts'
         for label, pml_width in zip(labels, pml_widths)],
        fontsize=9,
    )
    ax.set_ylabel('Wall time [s]')
    ax.set_title('Forward time  (ABC-specific PML width)')
    ax.grid(True, alpha=0.3, axis='y')
    for rect, value in zip(bars, elapsed):
        ax.text(rect.get_x() + rect.get_width() / 2,
                rect.get_height() + max(elapsed) * 0.02,
                f'{value:.1f}s', ha='center', va='bottom', fontsize=8)
    fig.tight_layout()
    out = os.path.join(data_dir, 'plot_forward_time.pdf')
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  saved: {out}')

    absorption = [summary['absorption_pct'][label] for label in labels]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(x, absorption, color=bar_colors, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f'{label}\nPML width = {pml_width} pts'
         for label, pml_width in zip(labels, pml_widths)],
        fontsize=9,
    )
    ax.set_ylabel('Late-time energy / total energy [%]')
    ax.set_title('Absorption quality  (lower = better)')
    ax.grid(True, alpha=0.3, axis='y')
    y_pad = max(absorption) * 0.02 if max(absorption) > 0.0 else 0.01
    for rect, value in zip(bars, absorption):
        ax.text(rect.get_x() + rect.get_width() / 2,
                rect.get_height() + y_pad,
                f'{value:.3f}%', ha='center', va='bottom', fontsize=8)
    fig.tight_layout()
    out = os.path.join(data_dir, 'plot_absorption_quality.pdf')
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  saved: {out}')


def build_pml_objects(summary):
    dims = [int(summary['nz']), int(summary['ny']), int(summary['nx'])]
    dz = float(summary['dz'])
    dy = float(summary['dy'])
    dx = float(summary['dx'])
    dt = float(summary['dt'])
    vp_max = float(summary['vp_max'])
    alpha_max_cfs = float(np.pi * summary['peak_freq'])

    return {
        'Sochacki': PML_sochacki(
            dims_list=dims,
            bu=summary['pml_width']['Sochacki'], bd=summary['pml_width']['Sochacki'],
            bb=summary['pml_width']['Sochacki'], bf=summary['pml_width']['Sochacki'],
            bl=summary['pml_width']['Sochacki'], br=summary['pml_width']['Sochacki'],
            attenuation_coeff=200.0,
            attenuation_power=2.0,
            attenuation_type='cos',
        ),
        'Sponge': PML_sponge(
            dims_list=dims,
            bu=summary['pml_width']['Sponge'], bd=summary['pml_width']['Sponge'],
            bb=summary['pml_width']['Sponge'], bf=summary['pml_width']['Sponge'],
            bl=summary['pml_width']['Sponge'], br=summary['pml_width']['Sponge'],
            attenuation_power=2.0,
            attenuation_type='cos',
        ),
        'CPML-classical': PML_convolution(
            dims_list=dims,
            bu=summary['pml_width']['CPML-classical'],
            bd=summary['pml_width']['CPML-classical'],
            bb=summary['pml_width']['CPML-classical'],
            bf=summary['pml_width']['CPML-classical'],
            bl=summary['pml_width']['CPML-classical'],
            br=summary['pml_width']['CPML-classical'],
            dz=dz, dy=dy, dx=dx,
            vmax=vp_max * 1.1,
            dt=dt,
            R=1e-6,
            N=2,
            alpha_max=0.0,
            kappa_max=1.0,
        ),
        'CFS-CPML': PML_convolution(
            dims_list=dims,
            bu=summary['pml_width']['CFS-CPML'],
            bd=summary['pml_width']['CFS-CPML'],
            bb=summary['pml_width']['CFS-CPML'],
            bf=summary['pml_width']['CFS-CPML'],
            bl=summary['pml_width']['CFS-CPML'],
            br=summary['pml_width']['CFS-CPML'],
            dz=dz, dy=dy, dx=dx,
            vmax=vp_max * 1.1,
            dt=dt,
            R=1e-6,
            N=2,
            alpha_max=alpha_max_cfs,
            kappa_max=1.0,
        ),
    }


def main():
    
    
    data_dir = 'cpml-modeling2-1'
    
    data_dir = os.path.abspath(data_dir)
    summary = load_summary(data_dir)
    geometry_npz = np.load(os.path.join(data_dir, 'receiver_geometry.npz'))
    geometry = {key: geometry_npz[key] for key in geometry_npz.files}

    colors = {
        'Sochacki': 'steelblue',
        'Sponge': 'forestgreen',
        'CPML-classical': 'firebrick',
        'CFS-CPML': 'darkorange',
    }

    vp = np.load(os.path.join(data_dir, 'vp.npy'))
    plot_velocity_model_2d(
        vp, summary,
        save_path=os.path.join(data_dir, 'plot_model.eps'),
    )

    wavelet = np.load(os.path.join(data_dir, 'wavelet.npy'))
    plot_wavelet(
        wavelet, summary['dt'], summary['peak_freq'],
        save_path=os.path.join(data_dir, 'plot_wavelet.pdf'),
    )

    recording_clip_percentile = 90.0
    common_recording_clip = 0.0
    for label in summary['labels_sorted']:
        recording = np.load(os.path.join(data_dir, f'recording_{plot_name(label)}.npy'))
        clip_value = float(np.percentile(np.abs(recording), recording_clip_percentile))
        common_recording_clip = max(common_recording_clip, clip_value)
    common_recording_clip = max(common_recording_clip, 1e-30)
    print(f'  common recording slice clip = +/-{common_recording_clip:.4e}')

    for label in summary['labels_sorted']:
        recording = np.load(os.path.join(data_dir, f'recording_{plot_name(label)}.npy'))
        plot_recording_slices(
            recording, geometry, summary, label,
            save_path=os.path.join(data_dir, f'plot_recording_slices_{plot_name(label)}.pdf'),
            perc=recording_clip_percentile,
            clip_value=common_recording_clip,
        )
        plot_centre_trace(
            recording, geometry, summary, label,
            save_path=os.path.join(data_dir, f'plot_trace_{plot_name(label)}.pdf'),
            color=colors[label],
        )

    for label, pml_obj in build_pml_objects(summary).items():
        plot_pml_attenuation(
            pml_obj,
            save_path=os.path.join(data_dir, f'plot_pml_{plot_name(label)}.pdf'),
        )

    plot_params(summary, os.path.join(data_dir, 'plot_params.pdf'), colors)
    plot_bar_charts(summary, data_dir, colors)


if __name__ == '__main__':
    main()
