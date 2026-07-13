import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import segyio

# ============================================================
# Parameters
# ============================================================

VEL_FILE = '../../../../Data/Chapter2-data/MODEL_P-WAVE_VELOCITY_1.25m.segy'


DZ  = 1.25   # m
N_WIN = 4    # number of local windows
IX    = None  # lateral trace to extract; None → nx//2

# ============================================================
# Load SEGY  →  vp[nz, nx]
# ============================================================

with segyio.open(VEL_FILE, "r", ignore_geometry=True) as f:
    data = np.asarray(f.trace.raw[:], dtype=np.float32)

vp = data.T.copy()   # (nz, nx)
nz, nx = vp.shape

print(f"Model : nz={nz}, nx={nx}")
print(f"vp  min={vp.min():.1f}  max={vp.max():.1f}  mean={vp.mean():.1f}")

# ============================================================
# Extract vertical profile  v(z)
# ============================================================

ix = nx // 2 if IX is None else int(IX)
v  = vp[:, ix].astype(float)
z  = np.arange(nz) * DZ

print(f"Vertical profile at ix={ix}  (x = {ix*DZ:.0f} m)")

# ============================================================
# Reference velocities  (4 equal depth windows)
# ============================================================

WIN = nz // N_WIN          # samples per window
win_edges = [int(e) for e in np.linspace(0, nz, N_WIN + 1)]  # exactly N_WIN windows

v_local = np.empty_like(v)
for k in range(len(win_edges) - 1):
    s, e = win_edges[k], win_edges[k + 1]
    v_local[s:e] = v[s:e].mean()

v_global  = v.mean()
dv_local  = v - v_local
dv_global = v - v_global

print(f"WIN = {WIN} samples = {WIN*DZ:.0f} m  ({N_WIN} windows)")
print(f"Global reference : {v_global:.1f} m/s")
print(f"δv_L  rms : {np.sqrt(np.mean(dv_local**2)):.1f} m/s")
print(f"δv_G  rms : {np.sqrt(np.mean(dv_global**2)):.1f} m/s")

# ============================================================
# Colors
# ============================================================

C_GLOBAL = '#c0392b'   # deep red  — global reference
C_LOCAL  = '#1a6fad'   # navy blue — local reference
C_VEL    = '#2c3e50'   # dark charcoal — true velocity
C_WIN    = '#95a5a6'   # cool gray  — window boundaries

# ============================================================
# Plot  (depth on x-axis, velocity on y-axis)
# ============================================================

fig, ax = plt.subplots(figsize=(12, 5))
ax.set_facecolor('#fafafa')

# ---------- alternating window background tints ----------
for k in range(len(win_edges) - 1):
    s, e = win_edges[k], win_edges[k + 1]
    if k % 2 == 0:
        ax.axvspan(z[s], z[min(e, nz-1)], color='#f0f0f0', zorder=0)

# ---------- filled perturbation bands ----------
ax.fill_between(z, v_global, v, alpha=0.15,
                color=C_GLOBAL, label='_nolegend_')

ax.fill_between(z, v_local, v,
                where=(v >= v_local), alpha=0.30,
                color=C_LOCAL, label='_nolegend_')
ax.fill_between(z, v_local, v,
                where=(v  < v_local), alpha=0.30,
                color=C_LOCAL, label='_nolegend_')

# ---------- window boundary lines ----------
for edge in win_edges[1:-1]:
    ax.axvline(z[edge], color=C_WIN, linewidth=1.4,
               linestyle='-', alpha=0.8, zorder=2)

# window labels
for k in range(len(win_edges) - 1):
    s, e = win_edges[k], win_edges[k + 1]
    z_mid = 0.5 * (z[s] + z[min(e, nz-1)])
    ax.text(z_mid, v.max() + 80,
            f'Window {k+1}',
            color=C_LOCAL, fontsize=11, ha='center', va='bottom',
            fontweight='bold')

# ---------- main curves ----------
ax.axhline(v_global, color=C_GLOBAL, linestyle='--', linewidth=2.2,
           zorder=3, label='Global reference velocity')

ax.step(z, v_local, where='post', color=C_LOCAL, linewidth=2.4,
        zorder=4, label='Local reference velocity (per window)')

ax.plot(z, v, color=C_VEL, linewidth=1.4, zorder=5,
        label='True velocity')

# ---------- global perturbation arrow + label  (Window 2) ----------
w2_s, w2_e = win_edges[1], win_edges[2]
iz_g  = w2_s + int(np.argmax(np.abs(dv_global[w2_s:w2_e])))
mid_g = 0.5 * (v[iz_g] + v_global)
ax.annotate('', xy=(z[iz_g], v[iz_g]), xytext=(z[iz_g], v_global),
            arrowprops=dict(arrowstyle='<->', color=C_GLOBAL,
                            lw=2.0, mutation_scale=14), zorder=6)
ax.text(z[iz_g] + 0.010*(z[-1]-z[0]), mid_g,
        'Global\nperturbation', color=C_GLOBAL,
        fontsize=10, va='center', linespacing=1.5,
        bbox=dict(boxstyle='round,pad=0.25', fc='white', ec=C_GLOBAL,
                  alpha=0.75, lw=0.8))

# ---------- local perturbation: one arrow per window ----------
for k in range(len(win_edges) - 1):
    s, e = win_edges[k], win_edges[k + 1]
    seg  = dv_local[s:e]
    peak = int(np.argmax(np.abs(seg)))
    iz_l = s + peak
    if abs(v[iz_l] - v_local[iz_l]) < 15:
        continue
    ax.annotate('', xy=(z[iz_l], v[iz_l]),
                xytext=(z[iz_l], v_local[iz_l]),
                arrowprops=dict(arrowstyle='<->', color=C_LOCAL,
                                lw=1.8, mutation_scale=13), zorder=6)

# local perturbation label in Window 4
w4_s, w4_e = win_edges[3], win_edges[4]
iz_l4 = w4_s + int(np.argmax(np.abs(dv_local[w4_s:w4_e])))
mid_l = 0.5 * (v[iz_l4] + v_local[iz_l4])
ax.text(z[iz_l4] + 0.010*(z[-1]-z[0]), mid_l,
        'Local\nperturbation', color=C_LOCAL,
        fontsize=10, va='center', linespacing=1.5,
        bbox=dict(boxstyle='round,pad=0.25', fc='white', ec=C_LOCAL,
                  alpha=0.75, lw=0.8))

# ---------- axes ----------
margin_v = 300
ax.set_xlim(z[0], z[-1])
ax.set_ylim(v.min() - margin_v, v.max() + margin_v)

ax.set_xlabel('Distance (m)', fontsize=13)
ax.set_ylabel('P-wave velocity (m/s)', fontsize=13)
ax.set_title(
    f'Local and global reference velocities  |  {N_WIN} windows x {WIN*DZ:.0f} m each',
    fontsize=13
)

ax.xaxis.set_major_locator(ticker.MultipleLocator(500))
ax.yaxis.set_major_locator(ticker.AutoLocator())
ax.tick_params(labelsize=11)

ax.grid(True, linestyle=':', linewidth=0.7, color='#cccccc', alpha=0.8)
ax.legend(loc='lower right', fontsize=11, framealpha=0.95,
          edgecolor='#cccccc', fancybox=False)

fig.tight_layout()
fig.savefig("local_reference_velocity_profile.pdf", dpi=300, bbox_inches='tight')
fig.savefig("local_reference_velocity_profile.png", dpi=300, bbox_inches='tight')
plt.close(fig)

