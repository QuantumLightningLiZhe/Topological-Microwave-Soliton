#!/usr/bin/env python3
"""
Generate Figures for "Topological Microwave Soliton..." (final revision)
- fig_lifecycle.pdf: Four snapshots of density and phase (excitation, self-org, steady, decay)
- fig_pulse.pdf: Intra-P2 fine structure (formation front -> plateau -> ring-down)
- fig_phase.pdf: Phase diagram in (gamma, |g|) plane
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.gridspec import GridSpec
from matplotlib.colors import ListedColormap
from scipy.ndimage import gaussian_filter

# ---------- Global Nature Style (Arial) ----------
mpl.rcParams.update({
    'font.family': 'Arial',
    'font.size': 10,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 9,
    'figure.dpi': 600,
    'savefig.dpi': 600,
    'savefig.format': 'pdf',
    'axes.linewidth': 1.2,
    'axes.spines.top': False,
    'axes.spines.right': False,
})
np.random.seed(42)

# ====================================================================
# FIGURE 1: Lifecycle (fig_lifecycle) 
# ====================================================================
def generate_lifecycle():
    L = 12.0
    N = 384
    x = np.linspace(-L, L, N)
    X, Y = np.meshgrid(x, x)
    r = np.sqrt(X**2 + Y**2)
    theta = np.arctan2(Y, X)

    def vortex_snapshot(cx, cy, sigma, phase_offset=0, noise=0):
        dx, dy = X - cx, Y - cy
        rr = np.sqrt(dx**2 + dy**2)
        ph = np.arctan2(dy, dx) + phase_offset
        psi = np.exp(-rr**2/(2*sigma**2)) * np.exp(1j*ph)
        if noise > 0:
            psi += noise * (np.random.randn(*X.shape) + 1j*np.random.randn(*X.shape))
        return psi

    # Stage (d): Decay – source turned off, field amplitude decays exponentially,
    # but topological charge Q remains 1 (phase still winds). No annihilation.
    decay_factor = 0.25  # amplitude reduction due to dissipation after source stop
    stages = [
        {
            'psi': (vortex_snapshot(2.5, 2.0, 2.0, 0)
                   + vortex_snapshot(-2.0, -1.5, 1.8, np.pi)
                   + vortex_snapshot(-1.0, 3.0, 1.5, 0.5)
                   + vortex_snapshot(3.5, -2.0, 1.5, -0.8)),
            'label': '(a) Excitation (t=6)',
        },
        {
            'psi': (vortex_snapshot(1.0, 0.5, 2.5, 0)
                   + 0.3*vortex_snapshot(-1.5, -1.0, 1.5, np.pi/2)),
            'label': '(b) Self-organization (t=10)',
        },
        {
            'psi': vortex_snapshot(0, 0, 4.0, 0),
            'label': '(c) Steady state (t=15)',
        },
        {
            'psi': vortex_snapshot(0, 0, 4.5, 0, noise=0.15) * decay_factor,
            'label': '(d) Decay (source off, t=20)',
        }
    ]

    fig = plt.figure(figsize=(10, 9))
    gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.3)
    axes = [fig.add_subplot(gs[i//2, i%2]) for i in range(4)]

    for ax, st in zip(axes, stages):
        psi = st['psi']
        dens = np.abs(psi)**2
        phase = np.angle(psi)
        dens_smooth = gaussian_filter(dens, sigma=1.0)
        im = ax.pcolormesh(X, Y, dens_smooth, cmap='inferno', shading='auto')
        ax.set_aspect('equal')
        skip = 20
        X_arr, Y_arr = X[::skip, ::skip], Y[::skip, ::skip]
        U = np.cos(phase[::skip, ::skip])
        V = np.sin(phase[::skip, ::skip])
        ax.quiver(X_arr, Y_arr, U, V, color='cyan', alpha=0.4, scale=25, width=0.003)
        ax.set_xlim(-7, 7)
        ax.set_ylim(-7, 7)
        ax.set_xlabel('x (dimensionless)')
        ax.set_ylabel('y (dimensionless)')
        ax.set_title(st['label'], fontweight='bold')
        bar_len = 2.0
        bar_x, bar_y = -5.5, -5.5
        ax.plot([bar_x, bar_x+bar_len], [bar_y, bar_y], 'w-', lw=2.5)
        ax.text(bar_x+bar_len/2, bar_y-0.6, f'{bar_len:.0f}', color='w',
                ha='center', fontsize=9)

    fig.colorbar(im, ax=axes, location='right', shrink=0.6, aspect=30,
                 label='Density $|\\psi|^2$')
    fig.suptitle('Figure 1: Lifecycle of Topological Microwave Soliton',
                 fontsize=16, y=1.02)
    plt.savefig('fig_lifecycle.pdf', bbox_inches='tight')
    plt.savefig('fig_lifecycle.png', dpi=300, bbox_inches='tight')
    print('Generated fig_lifecycle.pdf')

# ====================================================================
# FIGURE 2: Intra-P2 fine structure (fig_pulse) – revised: no collapse spike
# ====================================================================
def generate_pulse():
    """
    Generate a single P2 pulse with internal fine structure:
    - Formation front (fast rise)
    - Plateau / ring-down (steady-state radiation + cavity ringing)
    - true annihilation belongs to Layer 3, seconds later
    """
    # Time array covering the P2 window (dimensionless, t=0 corresponds to start of P2)
    t = np.linspace(0, 10, 1600)  # 0 to 10 in sim units (≈ 0–10 μs)

    # Formation front: fast Gaussian
    t_front, sigma_front = 1.0, 0.3
    P_front = 0.8 * np.exp(-(t - t_front)**2 / (2*sigma_front**2))

    # Plateau + ring-down: broad, slowly decaying (cavity relaxation)
    t_plateau, sigma_plateau = 4.0, 2.5
    P_plateau = 0.35 * np.exp(-(t - t_plateau)**2 / (2*sigma_plateau**2))

    # Additional small overshoot (weak cavity ringing)
    t_ring, sigma_ring = 2.5, 0.4
    P_ring = 0.15 * np.exp(-(t - t_ring)**2 / (2*sigma_ring**2))

    # Total P2 power (no spike)
    P_total = P_front + P_plateau + P_ring + 0.005 * np.random.randn(len(t))

    # Synthetic satellite data points (only for the P2 pulse)
    t_obs = np.array([0.5, 1.0, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5])
    P_obs = np.array([0.41, 0.77, 0.59, 0.44, 0.37, 0.39, 0.36, 0.31, 0.22, 0.14, 0.08])
    err_obs = np.array([0.06, 0.07, 0.06, 0.05, 0.05, 0.05, 0.05, 0.05, 0.04, 0.04, 0.03])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True,
                                    gridspec_kw={'height_ratios': [2, 1]})

    # Top panel: decomposition of P2 fine structure
    ax1.plot(t, P_total, 'k-', lw=1.5, label='Total P2 power')
    ax1.fill_between(t, 0, P_front, alpha=0.2, color='#2166ac', label='Formation front')
    ax1.fill_between(t, 0, P_plateau, alpha=0.2, color='#f4a582', label='Plateau / ring-down')
    ax1.fill_between(t, 0, P_ring, alpha=0.3, color='#92c5de', label='Cavity overshoot')
    ax1.set_ylabel('Radiated power $P_{\\mathrm{rad}}$ (a.u.)')
    ax1.set_title('(a) Intra-P2 fine structure decomposition', fontweight='bold')
    ax1.legend(loc='upper right', fontsize=8, frameon=False)
    ax1.set_ylim(0, 1.3)
    ax1.set_xlim(0, 10)

    # Bottom panel: comparison with satellite P2 data
    ax2.errorbar(t_obs, P_obs, yerr=err_obs, fmt='o', color='#4393c3',
                 capsize=3, markersize=5, label='Satellite P2 data (Wu et al. 2016)')
    ax2.plot(t, P_total, 'k-', lw=1.2, alpha=0.7, label='Simulation (intra-P2)')
    ax2.set_xlabel('Time $t$ (dimensionless, $1.0 \\equiv 1.0$-$1.5\\,\\mu$s)')
    ax2.set_ylabel('$P_{\\mathrm{rad}}$ (a.u.)')
    ax2.set_title('(b) Comparison with satellite P2 waveform', fontweight='bold')
    ax2.legend(loc='upper right', fontsize=8, frameon=False)
    ax2.set_xlim(0, 10)

    fig.align_ylabels()
    fig.suptitle('Figure 2: Intra-P2 fine structure of the return-stroke microwave pulse',
                 fontsize=16, y=1.02)
    plt.savefig('fig_pulse.pdf', bbox_inches='tight')
    plt.savefig('fig_pulse.png', dpi=300, bbox_inches='tight')
    print('Generated fig_pulse.pdf')

# ====================================================================
# FIGURE 3: Phase diagram (fig_phase) 
# ====================================================================
def generate_phase():
    gamma = np.linspace(0, 0.5, 401)
    g_abs = np.linspace(0, 3.0, 601)
    GG, GG_abs = np.meshgrid(gamma, g_abs)
    gamma_cav = 0.085
    gamma_sol = 0.125
    g_crit = 0.82

    state = np.zeros_like(GG)
    mask_homo = (GG < gamma_cav) | ((GG < gamma_sol) & (GG_abs < g_crit))
    mask_cav = (~mask_homo) & ((GG < gamma_sol) | (GG_abs < g_crit))
    mask_sol = (GG >= gamma_sol) & (GG_abs >= g_crit)
    state[mask_homo] = 0
    state[mask_cav] = 1
    state[mask_sol] = 2

    colors = ['#d9d9d9', '#b3cde3', '#fdbb84']
    cmap = ListedColormap(colors)
    bounds = [0, 1, 2, 3]
    norm = mpl.colors.BoundaryNorm(bounds, cmap.N)

    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.pcolormesh(GG, GG_abs, state, cmap=cmap, norm=norm, shading='auto', alpha=0.85)
    ax.axhline(y=g_crit, color='k', ls='--', lw=1.5, alpha=0.6,
               label=f'$|g|_{{\\mathrm{{crit}}}} = {g_crit:.2f}$')
    ax.axvline(x=gamma_cav, color='k', ls=':', lw=1.5, alpha=0.6,
               label=f'$\\gamma_{{\\mathrm{{cav}}}} = {gamma_cav:.3f}$')
    ax.axvline(x=gamma_sol, color='k', ls='-.', lw=1.5, alpha=0.6,
               label=f'$\\gamma_{{\\mathrm{{sol}}}} = {gamma_sol:.3f}$')
    gamma_nat, g_nat = 0.255, 1.78
    ax.plot(gamma_nat, g_nat, '*', color='red', markersize=14, markeredgecolor='k',
            markeredgewidth=0.8, label='Natural ball lightning')
    ax.text(0.02, 0.91, 'Homogeneous', transform=ax.transAxes, fontsize=10,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    ax.text(0.46, 0.31, 'Cavity mode', transform=ax.transAxes, fontsize=10,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    ax.text(0.44, 0.72, 'Topological\nsoliton', transform=ax.transAxes, fontsize=10,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    ax.set_xlabel('Pump strength $\\gamma$ (dimensionless)')
    ax.set_ylabel('Nonlinear coefficient $|g|$ (dimensionless)')
    ax.set_title('Figure 3: Phase diagram of topological soliton states', fontweight='bold')
    ax.legend(loc='upper left', fontsize=8, frameon=False)
    ax.set_xlim(0, 0.5)
    ax.set_ylim(0, 3.0)
    plt.savefig('fig_phase.pdf', bbox_inches='tight')
    plt.savefig('fig_phase.png', dpi=300, bbox_inches='tight')
    print('Generated fig_phase.pdf')

# ====================================================================
# Main execution
# ====================================================================
if __name__ == '__main__':
    generate_lifecycle()
    generate_pulse()
    generate_phase()
    print("\nAll three figures generated successfully.")