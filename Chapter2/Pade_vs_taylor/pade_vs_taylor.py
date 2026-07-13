import numpy as np
import matplotlib.pyplot as plt

theta = np.linspace(30, 89.5, 800)
x = np.sin(np.deg2rad(theta))
s = -x**2

exact = np.sqrt(1 - x**2)

# Taylor approximations
taylor1 = 1 - 0.5*x**2
taylor2 = 1 - 0.5*x**2 - 0.125*x**4
taylor3 = 1 - 0.5*x**2 - 0.125*x**4 - 0.0625*x**6

# Continued-fraction approximations
cf1 = 1 - x**2 / 2
cf2 = 1 - x**2 / (2 - x**2 / 2)
cf3 = 1 - x**2 / (2 - x**2 / (2 - x**2 / 2))
cf2_optimized = 1 + 0.478242960 * s / (1 + 0.376369527 * s)

fig, ax = plt.subplots(figsize=(8, 6))

ax.plot(
    x, exact, 'k-', lw=2.5,
    label='Exact $\\sqrt{1-x^2}$'
)

ax.plot(x, taylor1, color='#1f77b4', lw=1.8, label='$T_1$')
ax.plot(x, taylor2, color='#2ca02c', lw=1.8, label='$T_2$')
ax.plot(x, taylor3, color='#9467bd', lw=1.8, label='$T_3$')

ax.plot(x, cf1, color='#ff7f0e', lw=1.8, ls='--', label='$C_1$')
ax.plot(x, cf2, color='#d62728', lw=1.8, ls='--', label='$C_2$')
ax.plot(x, cf3, color='#8c564b', lw=1.8, ls='--', label='$C_3$')
ax.plot(
    x, cf2_optimized,
    color='#e377c2',
    lw=1.8,
    ls=':',
    label='$C_2$ optimized'
)

ax.set_xlabel('$x=\\sin\\theta$')
ax.set_ylabel('$\\sqrt{1-x^2}$')
ax.set_xlim(np.sin(np.deg2rad(30)), 1)
ax.grid(True, linestyle=':')
ax.legend()

# Top axis: propagation angle
ax_top = ax.twiny()
ax_top.set_xlim(ax.get_xlim())

angle_ticks = [30, 45, 60, 75, 90]
ax_top.set_xticks(np.sin(np.deg2rad(angle_ticks)))
ax_top.set_xticklabels([f'${a}^\\circ$' for a in angle_ticks])
ax_top.set_xlabel('Angle (degrees)')

ax.set_title(
    'Taylor vs Continued-Fraction approximations of '
    '$\\sqrt{1-x^2}$',
    pad=30
)

plt.tight_layout()
plt.savefig('plot.pdf')
plt.show()