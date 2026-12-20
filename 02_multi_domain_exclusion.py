import numpy as np
import matplotlib.pyplot as plt

# ========================================
# Domain and grid parameters
# ========================================
Nx, Ny = 250, 250  # Number of grid points in x and y
dx = 1.0           # Grid spacing in x
dt = 0.3           # Time step
T = 210           # Total number of time steps

V0 = 1.0           # Base growth velocity
alpha = 0.2        # Arrest rate
array_size = 10    # Number of domains in each row and column

# ========================================
# Level-set Fields
# ========================================
phi = np.ones((Nx, Ny))  # Level-set function (growth front)
A = np.ones((Nx, Ny))    # Activity / arrest field

# ========================================
# Domain generation in a grid pattern
# ========================================
num_rows = array_size
num_cols = array_size
spacing_x = Nx / array_size
spacing_y = Ny / array_size

center_x, center_y = Nx // 2, Ny // 2
start_x = center_x - ((num_cols - 1) * spacing_x) // 2
start_y = center_y - ((num_rows - 1) * spacing_y) // 2

domains = []
np.random.seed(42)

for r in range(num_rows):
    for c in range(num_cols):
        cx = int(start_x + c * spacing_x)
        cy = int(start_y + r * spacing_y)
        st = 0  # Synchronized start time
        domains.append((cx, cy, st))

# ========================================
# Functions
# ========================================
def grad_norm(f):
    grads = np.gradient(f, dx)
    fx = grads[0]
    fy = grads[1]
    return np.sqrt(fx**2 + fy**2) + 1e-8

def heaviside(x):
    return (x > 0).astype(float)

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
    
    # Compute instantaneous phase transition rate before updating A
    dA_dt = -alpha * A * heaviside(-phi)
    A = A + dt * dA_dt

    mean_V_history[t] = np.mean(V)
    max_V_history[t] = np.max(V)
    trans_rate_history[t] = np.mean(-dA_dt)

    if t % (T // 3) == 0:
        snap_phi.append(phi.copy())
        snap_A.append(A.copy())
        snap_steps.append(t)

# ========================================
# Visualization (Multi-domain & Time Step Matched)
# ========================================
fig = plt.figure(figsize=(20, 12), constrained_layout=True)
gs = fig.add_gridspec(3, len(snap_phi), height_ratios=[1, 1, 1.2])

axes = np.empty((2, len(snap_phi)), dtype=object)

for i in range(len(snap_phi)):
    axes[0, i] = fig.add_subplot(gs[0, i])
    im1 = axes[0, i].imshow(snap_phi[i], cmap="gist_earth", vmin=-5, vmax=1)
    axes[0, i].set_title(f"phi (step={snap_steps[i]})", fontsize=14)
    axes[0, i].axis("off")

    axes[1, i] = fig.add_subplot(gs[1, i])
    im2 = axes[1, i].imshow(snap_A[i], cmap="viridis", vmin=0, vmax=1)
    axes[1, i].set_title(f"A (step={snap_steps[i]})", fontsize=14)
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
    ax_v.text(step, np.max(max_V_history) * 0.9, f"step={step}", rotation=90, verticalalignment='top', fontsize=12)

ax_v.set_xlabel("Time Step ($t$)", fontsize=16)
ax_v.set_ylabel("Growth Velocity ($V$)", fontsize=16, color="crimson")
ax_r.set_ylabel("Phase Transition Rate ($-\\langle \\partial A/\\partial t \\rangle$)", fontsize=16, color="darkgreen")
ax_r.set_ylim(0, np.max(trans_rate_history) * 1.25)

ax_v.set_title("Temporal Evolution of Growth Velocity $V(t)$ and Phase Transition Rate", fontsize=16, fontweight='bold')
ax_v.grid(True, linestyle="--", alpha=0.5)

lines = l1 + l2 + l3
labels = [l.get_label() for l in lines]
ax_v.legend(lines, labels, loc="upper right", fontsize=16)

# ==========================================
# Colorbars (Fixed phi label direction)
# ==========================================
cbar1 = fig.colorbar(im1, ax=axes[0, :], location='right', fraction=0.015, pad=0.01)
cbar1.set_label("Solidification Age / Depth ($\\phi$)\n[Old Solid    \\    Recent Boundary]", fontsize=14)

cbar2 = fig.colorbar(im2, ax=axes[1, :], location='right', fraction=0.015, pad=0.01)
cbar2.set_label("Growth Activity ($A$)\n[Active    \\    Frozen]", fontsize=14)

plt.suptitle(f"Multi-Domain Dynamic Growth Analysis (Total domains: {len(domains)})", fontsize=16, fontweight='bold')
plt.show()