import numpy as np
import matplotlib.pyplot as plt

#  
theta_deg = np.linspace(0, 65, 65*2)
theta_rad = np.radians(theta_deg)

v0 = 3000.0
v1 = 2000.0
dv = v1- v0
Relative_pertubation = dv / v1
print(Relative_pertubation)

# Snell 
sin_theta1 = (v1 / v0) * np.sin(theta_rad)
sin_theta1 = np.clip(sin_theta1, -1.0, 1.0)  # arcsin
theta1_rad = np.arcsin(sin_theta1)

#  
r_exact = (v1 * np.cos(theta_rad) - v0 * np.cos(theta1_rad)) / (v1 * np.cos(theta_rad) + v0 * np.cos(theta1_rad))

#  
r_linear = dv / (2 * v1 * np.cos(theta_rad)**2)

#  
plt.figure(figsize=(4.5, 4))
plt.plot(theta_deg, r_exact, label='Exact scalar reflectivity', linewidth=2)
plt.plot(theta_deg, r_linear, '--', label='Linearized reflectivity', linewidth=2)
plt.xlabel('Half of scattering angle $\\theta_0$ (degree)')
plt.ylabel('Reflectivity')
plt.title(f'{Relative_pertubation*100:.1f}% relative perturbation')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("linearized_ref.png", dpi=300)
plt.savefig("linearized_ref.pdf", dpi=300)
plt.close()

plt.figure(figsize=(4.5, 4))
plt.plot(theta_deg, r_linear/r_exact, label='r_linear/r_exact', linewidth=2)
plt.xlabel('Half of scattering angle $\\theta_0$ (degree)')
plt.ylabel('Reflectivity')
plt.title(f'{Relative_pertubation*100:.1f}% relative perturbation')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("linearized_ref_scale.png", dpi=300)
plt.savefig("linearized_ref_scale.pdf", dpi=300)
plt.close()