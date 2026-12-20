import numpy as np
import matplotlib.pyplot as plt

# ========================================
# Domain and grid parameters
# ========================================
Nx, Ny = 250, 250  # Number of grid points in x and y
dx = 0.8           # Grid spacing in x
dt = 0.3           # Time step
T = 500            # Total number of time steps

V0 = 1.0           # Base growth velocity
alpha = 0.2        # Arrest rate

# ========================================
# Level-set Fields
# ========================================
phi = np.ones((Nx, Ny))  # Level-set function (growth front)
A = np.ones((Nx, Ny))    # Activity / arrest field

# ========================================
# Domain generation along circular boundary
# ========================================
num_domains = 50
np.random.seed(42)  # For reproducibility

center_x, center_y = Nx // 2, Ny // 2

max_radius = min(Nx, Ny) // 2 - 5  # radius of the outer circle
hole_ratio = 0.9                   # ratio for the inner hole
min_radius = max_radius * hole_ratio

domains = []

while len(domains) < num_domains:
    rx = np.random.randint(0, Nx)
    ry = np.random.randint(0, Ny)

    dist = np.sqrt((rx - center_x)**2 + (ry - center_y)**2)

    if min_radius < dist < max_radius:
        rt = np.random.randint(0, 20)  # Random start time
        domains.append((rx, ry, rt))

# ========================================
# Functions
# ========================================
def grad_norm(f):
    grads = np.gradient(f, dx)
    fx = grads[0]
    fy = grads[1]
    return np.sqrt(fx**2 + fy**2) + 1e-8  # Avoid division by zero

def heaviside(x):
    return (x > 0).astype(float)

# ========================================
# Masks for circular droplet
# ========================================
Y, X = np.ogrid[:Nx, :Ny]
dist_from_center = np.sqrt((X - center_x)**2 + (Y - center_y)**2)
circular_mask = dist_from_center > max_radius  # Mask for points outside the outer circle
inside_mask = ~circular_mask                   # Interior points for physical metrics

# ========================================
# Time evolution & Data tracking
# ========================================
snap_phi = []
snap_A = []
snap_steps = []

step_axis = np.arange(T)
mean_V_history = np.zeros(T)
max_V_history = np.zeros(T)
trans_rate_history = np.zeros(T)  # Phase transition rate: -<dA/dt>

for t in range(T):
    for (x, y, ts) in domains:
        if t == ts:
            phi[x, y] = -1.0

    V = V0 * A
    phi = phi - dt * V * grad_norm(phi)
    
    # Instantaneous phase transition rate before updating A
    dA_dt = -alpha * A * heaviside(-phi)
    A = A + dt * dA_dt

    # Record metrics strictly inside the circular droplet
    mean_V_history[t] = np.mean(V[inside_mask])
    max_V_history[t] = np.max(V[inside_mask])
    trans_rate_history[t] = np.mean(-dA_dt[inside_mask])

    if t % (T // 4) == 0:
        snap_phi.append(phi.copy())
        snap_A.append(A.copy())
        snap_steps.append(t)

# ========================================
# Visualization (Snapshots + Kinetics Plot)
# ========================================
fig = plt.figure(figsize=(20, 11), constrained_layout=True)
gs = fig.add_gridspec(3, len(snap_phi), height_ratios=[1, 1, 1.15])

axes = np.empty((2, len(snap_phi)), dtype=object)

for i in range(len(snap_phi)):
    curr_phi = snap_phi[i].copy()
    curr_A = snap_A[i].copy()
    curr_phi[circular_mask] = np.nan
    curr_A[circular_mask] = np.nan

    axes[0, i] = fig.add_subplot(gs[0, i])
    im1 = axes[0, i].imshow(curr_phi, cmap="gist_earth", vmin=-5, vmax=1)
    axes[0, i].set_title(f"phi (t={snap_steps[i]})", fontsize=16)
    axes[0, i].axis("off")

    axes[1, i] = fig.add_subplot(gs[1, i])
    im2 = axes[1, i].imshow(curr_A, cmap="viridis", vmin=0, vmax=1)
    axes[1, i].set_title(f"A (t={snap_steps[i]})", fontsize=16)
    axes[1, i].axis("off")

# V(t) & Phase Transition Rate plot
ax_v = fig.add_subplot(gs[2, :])
l1 = ax_v.plot(step_axis, mean_V_history, label="Spatial Mean Velocity ($\\langle V \\rangle$)", color="crimson", lw=2)
l2 = ax_v.plot(step_axis, max_V_history, label="Spatial Max Velocity ($V_{max}$)", color="darkblue", linestyle="--", lw=1.5)

ax_r = ax_v.twinx()
l3 = ax_r.plot(step_axis, trans_rate_history, label="Phase Transition Rate ($-\\langle \\partial A/\\partial t \\rangle$)", color="darkgreen", lw=2)
ax_r.fill_between(step_axis, 0, trans_rate_history, color="darkgreen", alpha=0.12)

for step in snap_steps:
    ax_v.axvline(x=step, color="gray", linestyle=":", alpha=0.7)
    ax_v.text(step, np.max(max_V_history) * 0.9, f"t={step}", rotation=90, verticalalignment='top', fontsize=14)

ax_v.set_xlabel("Time Step ($t$)", fontsize=14)
ax_v.set_ylabel("Growth Velocity ($V$)", fontsize=14, color="crimson")
ax_r.set_ylabel("Phase Transition Rate ($-\\langle \\partial A/\\partial t \\rangle$)", fontsize=14, color="darkgreen")
ax_r.set_ylim(0, np.max(trans_rate_history) * 1.25)

ax_v.set_title("Temporal Evolution of Growth Velocity $V(t)$ and Phase Transition Rate", fontsize=16, fontweight='bold')
ax_v.grid(True, linestyle="--", alpha=0.5)

lines = l1 + l2 + l3
labels = [l.get_label() for l in lines]
ax_v.legend(lines, labels, loc="upper right", fontsize=11)

# ==========================================
# Colorbars (Corrected phi label direction)
# ==========================================
cbar1 = fig.colorbar(im1, ax=axes[0, :], location='right', fraction=0.015, pad=0.01)
cbar1.set_label("Solidification Age / Depth ($\\phi$)\n[Old Solid    \\   Recent Boundary]", fontsize=14)

cbar2 = fig.colorbar(im2, ax=axes[1, :], location='right', fraction=0.015, pad=0.01)
cbar2.set_label("Growth Activity ($A$)\n[Active     \\Frozen]", fontsize=14)

plt.suptitle(f"Dynamic Growth (Total domains: {len(domains)})", fontsize=16, fontweight='bold')
plt.show()