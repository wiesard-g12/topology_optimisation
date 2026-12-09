"""
generate_ppt_visuals.py
Generates clean, restrained academic diagrams, real dataset/model visualizations,
and standalone LaTeX-style equation images for make_ppt.py.
"""

import os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle
import matplotlib.gridspec as gridspec

from unet_model import TopoUNet, PhysicsFeatureStem

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE, "images", "ppt_assets")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Calibri", "Segoe UI", "DejaVu Sans"]

# Restrained, human academic palette (matching topo_opti_project.pdf)
NAVY = "#111827"
BLUE = "#1E40AF"
BLUE_LIGHT = "#EFF6FF"
BLUE_BORDER = "#93C5FD"
SLATE = "#475569"
SLATE_LIGHT = "#F8FAFC"
SLATE_BORDER = "#CBD5E1"
GREEN = "#166534"
GREEN_LIGHT = "#F0FDF4"
GREEN_BORDER = "#86EFAC"
RED = "#991B1B"
RED_LIGHT = "#FEF2F2"
RED_BORDER = "#FCA5A5"


def render_equation(filename, latex_str, fontsize=17, color=NAVY, pad_px=10):
    """Renders a standalone equation to a crisp transparent PNG."""
    out_path = os.path.join(OUT_DIR, filename)
    fig = plt.figure(figsize=(10, 2.0), dpi=350)
    fig.patch.set_alpha(0.0)

    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.text(0.5, 0.5, latex_str, fontsize=fontsize, color=color,
            ha="center", va="center")

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bbox = ax.texts[0].get_window_extent(renderer=renderer)
    bbox_inches = bbox.transformed(fig.dpi_scale_trans.inverted())
    pad_in = pad_px / 350.0
    bbox_inches.x0 -= pad_in
    bbox_inches.y0 -= pad_in * 0.75
    bbox_inches.x1 += pad_in
    bbox_inches.y1 += pad_in * 0.75

    fig.savefig(out_path, dpi=350, bbox_inches=bbox_inches, transparent=True)
    plt.close(fig)
    return out_path


def generate_all_equations():
    """Renders each equation cleanly on its own."""
    eqs = {
        # Slide 2: SIMP equations (3 separate equations!)
        "eq_simp_law.png": (
            r"$E(\rho_e) = E_{\min} + \rho_e^{\,p}\,(E_0 - E_{\min}), \quad p = 3$",
            16.5, NAVY
        ),
        "eq_simp_fea.png": (
            r"$\mathbf{K}(\boldsymbol{\rho})\,\mathbf{U} = \mathbf{F}$",
            17.0, BLUE
        ),
        "eq_simp_comp.png": (
            r"$\min_{\boldsymbol{\rho}} \; C(\boldsymbol{\rho}) = \mathbf{F}^T\mathbf{U} = \sum_{e=1}^{7,200} E(\rho_e)\,\mathbf{u}_e^T \mathbf{K}_0 \mathbf{u}_e \quad \mathrm{s.t.} \quad \frac{1}{N_e}\sum_e \rho_e = V_f$",
            15.0, NAVY
        ),
        # Slide 3: Buckling equation
        "eq_buckling.png": (
            r"$\left(\mathbf{K}(\boldsymbol{\rho}) - \lambda_k\,\mathbf{K}_G(\boldsymbol{\rho},\mathbf{U})\right)\boldsymbol{\phi}_k = \mathbf{0} \qquad (\text{safe if } \lambda_1 \geq 1.0)$",
            16.0, NAVY
        ),
        # Slide 4: Nodal to Element Averaging
        "eq_nodal_avg.png": (
            r"$C_{\mathrm{elem}}(y,x) = \frac{1}{4}\left[G(y,x) + G(y+1,x) + G(y,x+1) + G(y+1,x+1)\right]$",
            15.5, NAVY
        ),
        # Slide 6: Physics modules (3 separate equations!)
        "eq_greens.png": (
            r"$\phi_\sigma(x,y) = (G_\sigma * M)(x,y), \qquad G_\sigma(r) \propto \exp\!\left(-\frac{r^2}{2\sigma^2}\right)$",
            15.5, NAVY
        ),
        "eq_film.png": (
            r"$\mathbf{h}_{\mathrm{out}} = \left(1 + \boldsymbol{\gamma}(\mathbf{c})\right) \odot \mathbf{h} + \boldsymbol{\beta}(\mathbf{c}), \qquad \mathbf{c} = \left[V_f,\; 1-V_f,\; \|\mathbf{F}\|_2\right]$",
            15.5, BLUE
        ),
        "eq_vol_proj.png": (
            r"$\hat{\rho}_e = \sigma(\tilde{z}_e + \mu), \qquad \frac{1}{N_\Omega}\sum_{e \in \Omega}\sigma(\tilde{z}_e + \mu) = V_f$",
            15.5, NAVY
        ),
        # Slide 7: Stage 1 Supervised Physics Losses (3 separate equations!)
        "eq_w_mech.png": (
            r"$W_{\mathrm{mech}} = 1.0 + 1.5\,\mathrm{dilate}_{5\times 5}(\mathbb{I}_{\mathrm{anchor}}) + 1.5\,\mathrm{clamp}(e_e,\,0,\,1.5) + 0.5\,\rho^*$",
            15.0, NAVY
        ),
        "eq_stage1_overlap.png": (
            r"$\mathcal{L}_{\mathrm{overlap}} = \mathcal{L}_{\mathrm{BCE}}(W_{\mathrm{mech}}) + 0.5\,\left(0.6\,\mathcal{L}_{\mathrm{Dice}} + 0.4\,\mathcal{L}_{\mathrm{Dice,eroded}}\right)$",
            15.0, BLUE
        ),
        "eq_stage1_physics.png": (
            r"$\mathcal{L}_{\mathrm{phys}} = 0.5\,\left\|\hat{\boldsymbol{\rho}}^3 - (\boldsymbol{\rho}^*)^3\right\|_{1,W_{\mathrm{mech}}} + 0.2\,\mathcal{L}_{\mathrm{Sobel}} + 10\,\mathcal{L}_{V_f} + \beta(t)\,\mathcal{L}_{\mathrm{bin}}$",
            15.0, NAVY
        ),
        # Slide 9: Stage 2 RL Critic Equations (3 separate equations!)
        "eq_rl_grad.png": (
            r"$\tilde{\rho}_e = \max(\hat{\rho}_e,\, 0.06), \qquad \frac{\partial C}{\partial \hat{\rho}_e} = -p\,(E_0 - E_{\min})\,\tilde{\rho}_e^{\,p-1}\left(\mathbf{u}_e^T \mathbf{K}_0 \mathbf{u}_e\right)$",
            15.0, NAVY
        ),
        "eq_rl_reward.png": (
            r"$R_i = \exp\!\left(-0.75\,\max\!\left(0,\; \frac{C(\hat{\boldsymbol{\rho}}_i)}{C_i^*} - 1\right)\right), \qquad A_i = 1 + 2.5\,(1 - R_i)$",
            15.0, BLUE
        ),
        "eq_rl_total.png": (
            r"$\mathcal{L}_{\mathrm{RL}} = \mathcal{L}_{\mathrm{Stage1}}(M_{\mathrm{thin}}) + 0.35\,A_i\,\mathcal{L}_{\mathrm{FEA}} + 0.50\,A_i\,\left\|\hat{\boldsymbol{\rho}} - \mathrm{OC}_1(\hat{\boldsymbol{\rho}})\right\|_{1,W} + 0.20\,\left\|\hat{\boldsymbol{\rho}} - \hat{\boldsymbol{\rho}}_{\mathrm{ref}}\right\|_2^2$",
            14.2, NAVY
        ),
    }
    for fname, (latex_s, sz, col) in eqs.items():
        render_equation(fname, latex_s, fontsize=sz, color=col)


def _box(ax, x, y, w, h, title, subtitle="", fc="#FFFFFF", ec=SLATE_BORDER,
         tc=NAVY, sc=SLATE, lw=1.4, radius=0.018, title_size=10.0, sub_size=8.3):
    patch = FancyBboxPatch((x, y), w, h,
                           boxstyle=f"round,pad=0.006,rounding_size={radius}",
                           facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3)
    ax.add_patch(patch)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=tc, zorder=4)
        ax.text(x + w / 2, y + h * 0.29, subtitle, ha="center", va="center",
                fontsize=sub_size, color=sc, zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=tc, zorder=4)


def _arrow(ax, x1, y1, x2, y2, color=SLATE, lw=1.7, rad=0.0, ls="-"):
    arr = FancyArrowPatch((x1, y1), (x2, y2),
                          connectionstyle=f"arc3,rad={rad}",
                          arrowstyle="-|>,head_length=5.5,head_width=3.5",
                          color=color, linewidth=lw, linestyle=ls, zorder=5)
    ax.add_patch(arr)


def generate_fig_simp_vs_unet():
    """Slide 2 Visual: Clean academic comparison of 80-step SIMP vs 1-pass U-Net."""
    fig, ax = plt.subplots(figsize=(7.2, 4.7), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Top row: Classical SIMP
    top_bg = FancyBboxPatch((0.02, 0.53), 0.96, 0.43,
                            boxstyle="round,pad=0.008,rounding_size=0.02",
                            facecolor=SLATE_LIGHT, edgecolor=SLATE_BORDER, linewidth=1.3)
    ax.add_patch(top_bg)
    ax.text(0.045, 0.905, "Classical SIMP Solver (Iterative FEA Loop)",
            fontsize=10.2, fontweight="bold", color=NAVY, va="center")

    _box(ax, 0.04, 0.62, 0.18, 0.21, "Initial Block", "Uniform density Vf",
         fc="#FFFFFF", ec=SLATE_BORDER, title_size=9.2, sub_size=7.8)
    _arrow(ax, 0.225, 0.725, 0.268, 0.725, color=SLATE)

    loop_bg = FancyBboxPatch((0.275, 0.56), 0.47, 0.30,
                             boxstyle="round,pad=0.006,rounding_size=0.018",
                             facecolor="#FFFFFF", edgecolor="#94A3B8", linewidth=1.2, linestyle="--")
    ax.add_patch(loop_bg)
    ax.text(0.51, 0.825, "Repeated 80 times sequentially", ha="center", va="center",
            fontsize=8.6, fontweight="bold", color=RED)

    _box(ax, 0.295, 0.64, 0.20, 0.145, "Solve KU = F", "14,762 DOFs",
         fc=SLATE_LIGHT, ec=SLATE_BORDER, title_size=8.8, sub_size=7.6)
    _arrow(ax, 0.50, 0.712, 0.53, 0.712, color=SLATE)
    _box(ax, 0.535, 0.64, 0.19, 0.145, "Filter + OC", "Update densities",
         fc=SLATE_LIGHT, ec=SLATE_BORDER, title_size=8.8, sub_size=7.6)
    _arrow(ax, 0.63, 0.63, 0.395, 0.63, color=RED, lw=1.4, rad=-0.22)

    _arrow(ax, 0.75, 0.725, 0.79, 0.725, color=SLATE)
    _box(ax, 0.795, 0.62, 0.165, 0.21, "18 – 38 s", "CPU per beam",
         fc=RED_LIGHT, ec=RED_BORDER, tc=RED, sc=RED, title_size=10.5, sub_size=8.0)

    # Bottom row: Our TopoUNet
    bot_bg = FancyBboxPatch((0.02, 0.04), 0.96, 0.43,
                            boxstyle="round,pad=0.008,rounding_size=0.02",
                            facecolor=BLUE_LIGHT, edgecolor=BLUE_BORDER, linewidth=1.4)
    ax.add_patch(bot_bg)
    ax.text(0.045, 0.415, "Our Approach: Physics-Induced U-Net + RL Fine-Tuning",
            fontsize=10.2, fontweight="bold", color=BLUE, va="center")

    _box(ax, 0.04, 0.12, 0.19, 0.22, "6-Ch Input", "Supports, loads,\ntarget Vf",
         fc="#FFFFFF", ec=BLUE_BORDER, title_size=9.2, sub_size=7.8)
    _arrow(ax, 0.235, 0.23, 0.285, 0.23, color=BLUE)

    _box(ax, 0.29, 0.11, 0.43, 0.24, "Single Forward Pass (TopoUNet)",
         "Potentials + FiLM (γ, β) + Attention + Exact Vf",
         fc="#FFFFFF", ec=BLUE, tc=BLUE, sc=SLATE, title_size=9.5, sub_size=8.0)
    _arrow(ax, 0.725, 0.23, 0.775, 0.23, color=BLUE)

    _box(ax, 0.78, 0.245, 0.18, 0.13, "10 – 28 ms", "Pure GPU (>800×)",
         fc="#FFFFFF", ec=GREEN_BORDER, tc=GREEN, sc=SLATE, title_size=9.8, sub_size=7.5)
    _box(ax, 0.78, 0.085, 0.18, 0.13, "4.17 s (+5 OC)", "97% pass | 1.02× C*",
         fc="#FFFFFF", ec=BLUE_BORDER, tc=BLUE, sc=SLATE, title_size=9.4, sub_size=7.5)

    out_path = os.path.join(OUT_DIR, "fig_simp_vs_unet_loop.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_fig_6channel_real_sample():
    """Slide 4 Visual: Real Sample #000 6 input channels + Q4 node averaging + 2 targets."""
    d = np.load(os.path.join(BASE, "topo_dataset_3000.npz"))
    inp = d["inputs"][0]
    targ = d["targets"][0]
    se = d["strain_energy"][0]

    fig = plt.figure(figsize=(12.2, 4.1), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    gs = gridspec.GridSpec(2, 5, width_ratios=[1.15, 1.0, 1.0, 1.0, 1.05],
                           wspace=0.22, hspace=0.38, left=0.015, right=0.985, top=0.88, bottom=0.05)

    # Left diagram: Q4 element vs 4 corner nodes
    ax_q4 = fig.add_subplot(gs[:, 0])
    ax_q4.set_facecolor(SLATE_LIGHT)
    ax_q4.set_xlim(0, 1); ax_q4.set_ylim(0, 1)
    ax_q4.set_xticks([]); ax_q4.set_yticks([])
    for sp_ in ax_q4.spines.values():
        sp_.set_edgecolor(SLATE_BORDER); sp_.set_linewidth(1.2)

    ax_q4.text(0.5, 0.92, "Nodes → Element Pixel", ha="center", va="center",
               fontsize=9.8, fontweight="bold", color=NAVY)
    ax_q4.text(0.5, 0.82, "Supports & loads sit on (61×121) nodes.\nDensities sit on (60×120) elements.",
               ha="center", va="center", fontsize=7.8, color=SLATE)

    elem_rect = Rectangle((0.24, 0.35), 0.52, 0.34, facecolor=BLUE_LIGHT, edgecolor=BLUE, linewidth=1.8)
    ax_q4.add_patch(elem_rect)
    ax_q4.text(0.50, 0.52, "Element (y, x)\naverages its 4\ncorner nodes\n(0.25 weight each)",
               ha="center", va="center", fontsize=8.0, fontweight="bold", color=BLUE)

    for cx, cy, lbl in [(0.24, 0.69, "(y, x)"), (0.76, 0.69, "(y, x+1)"),
                        (0.24, 0.35, "(y+1, x)"), (0.76, 0.35, "(y+1, x+1)")]:
        ax_q4.add_patch(Circle((cx, cy), 0.038, facecolor=NAVY, edgecolor="#FFFFFF", linewidth=1.3, zorder=5))
        dy = 0.068 if cy > 0.5 else -0.068
        ax_q4.text(cx, cy + dy, lbl, ha="center", va="center", fontsize=7.5, color=NAVY)

    ax_q4.text(0.5, 0.12, "Mirror flips negate Fx (horiz.)\nor Fy (vert.) to preserve physics",
               ha="center", va="center", fontsize=7.6, color=SLATE,
               bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFFFFF", edgecolor=SLATE_BORDER))

    ch_specs = [
        (0, 1, inp[0], "Ch 0: Domain Mask", "1.0 inside design box", "Blues", 0, 1),
        (0, 2, inp[1], "Ch 1: Support Ux = 0", "3 left X-rollers (circled)", "Reds", 0, 0.3),
        (0, 3, inp[2], "Ch 2: Support Uy = 0", "Bottom-right Y-roller", "Reds", 0, 0.3),
        (1, 1, inp[3], "Ch 3: Horiz. Force Fx", "Applied load Fx", "coolwarm", -0.3, 0.3),
        (1, 2, inp[4], "Ch 4: Vert. Force Fy", "Applied load Fy", "coolwarm", -0.3, 0.3),
        (1, 3, inp[5], "Ch 5: Target Volume Vf", f"Constant field Vf = {inp[5,0,0]:.2f}", "Greys", 0, 0.7),
    ]

    for r, c, arr, title, sub, cmap, vmin, vmax in ch_specs:
        ax = fig.add_subplot(gs[r, c])
        ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal")
        if "Support" in title or "Force" in title:
            ys, xs = np.where(np.abs(arr) > 1e-4)
            if len(xs) > 0:
                ax.scatter(xs, ys, s=46, facecolors="none",
                           edgecolors=RED if "Support" in title else BLUE, linewidths=1.7, zorder=5)
        ax.set_title(f"{title}\n", fontsize=8.8, fontweight="bold", color=NAVY, pad=1)
        ax.text(0.5, 1.03, sub, transform=ax.transAxes, ha="center", va="bottom", fontsize=7.4, color=SLATE)
        ax.set_xticks([]); ax.set_yticks([])
        for sp_ in ax.spines.values():
            sp_.set_edgecolor(SLATE_BORDER); sp_.set_linewidth(1.1)

    ax_t1 = fig.add_subplot(gs[0, 4])
    ax_t1.imshow(targ, cmap="gray_r", vmin=0, vmax=1, aspect="equal")
    ax_t1.set_title("Target 1: SIMP Truss ρ*\n", fontsize=8.8, fontweight="bold", color=GREEN, pad=1)
    ax_t1.text(0.5, 1.03, "Converged 80-iter density", transform=ax_t1.transAxes, ha="center", va="bottom", fontsize=7.4, color=SLATE)
    ax_t1.set_xticks([]); ax_t1.set_yticks([])
    for sp_ in ax_t1.spines.values():
        sp_.set_edgecolor(GREEN_BORDER); sp_.set_linewidth(1.6)

    ax_t2 = fig.add_subplot(gs[1, 4])
    ax_t2.imshow(np.clip(se, 0, 1.5), cmap="inferno", vmin=0, vmax=1.5, aspect="equal")
    ax_t2.set_title("Target 2: Strain Energy eₑ\n", fontsize=8.8, fontweight="bold", color=NAVY, pad=1)
    ax_t2.text(0.5, 1.03, "Weights critical load paths", transform=ax_t2.transAxes, ha="center", va="bottom", fontsize=7.4, color=SLATE)
    ax_t2.set_xticks([]); ax_t2.set_yticks([])
    for sp_ in ax_t2.spines.values():
        sp_.set_edgecolor(BLUE_BORDER); sp_.set_linewidth(1.6)

    out_path = os.path.join(OUT_DIR, "fig_6channel_real_sample.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_fig_what_is_unet():
    """Slide 5 Visual: Clean academic U-Net schematic + Zoomed view of one ResFiLM unit."""
    fig = plt.figure(figsize=(12.2, 4.7), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.62, 1.0], wspace=0.07, left=0.01, right=0.99, top=0.95, bottom=0.03)

    # Left: U-Net shape
    ax = fig.add_subplot(gs[0, 0])
    ax.set_facecolor(SLATE_LIGHT)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xticks([]); ax.set_yticks([])
    for sp_ in ax.spines.values():
        sp_.set_edgecolor(SLATE_BORDER); sp_.set_linewidth(1.2)

    ax.text(0.5, 0.945, "TopoUNet Architecture (U-Shape Encoder–Decoder, 8.74M Parameters)",
            ha="center", va="center", fontsize=10.2, fontweight="bold", color=NAVY)

    _box(ax, 0.018, 0.76, 0.135, 0.11, "6-Ch Input", "→ 12-Ch Stem",
         fc="#FFFFFF", ec=SLATE_BORDER, title_size=8.3, sub_size=7.1)
    _arrow(ax, 0.155, 0.815, 0.18, 0.815, color=SLATE, lw=1.5)

    enc_levels = [
        (0.182, 0.76, 0.135, 0.11, "Enc 1 (64 ch)", "64 × 128"),
        (0.225, 0.56, 0.135, 0.11, "Enc 2 (128 ch)", "32 × 64"),
        (0.268, 0.36, 0.135, 0.11, "Enc 3 (256 ch)", "16 × 32"),
    ]
    for x, y, w, h, t, s in enc_levels:
        _box(ax, x, y, w, h, t, s, fc=BLUE_LIGHT, ec=BLUE_BORDER, tc=BLUE, title_size=8.4, sub_size=7.3)

    _arrow(ax, 0.255, 0.755, 0.28, 0.675, color=BLUE, lw=1.6)
    ax.text(0.175, 0.71, "2×2 Pool\n(downsample)", fontsize=7.0, color=SLATE, ha="center", va="center")
    _arrow(ax, 0.30, 0.555, 0.325, 0.475, color=BLUE, lw=1.6)
    _arrow(ax, 0.345, 0.355, 0.395, 0.22, color=BLUE, lw=1.6)

    # Bottleneck
    _box(ax, 0.31, 0.08, 0.38, 0.13, "Bottleneck: 512 ch (8 × 16 grid = 128 patches)",
         "4-Head Self-Attention connects loads to supports across whole beam",
         fc="#FFFFFF", ec=NAVY, tc=NAVY, sc=SLATE, lw=1.6, title_size=8.4, sub_size=7.2)

    dec_levels = [
        (0.592, 0.36, 0.135, 0.11, "Dec 3 (128 ch)", "16 × 32"),
        (0.635, 0.56, 0.135, 0.11, "Dec 2 (64 ch)", "32 × 64"),
        (0.678, 0.76, 0.135, 0.11, "Dec 1 (64 ch)", "64 × 128"),
    ]
    for x, y, w, h, t, s in dec_levels:
        _box(ax, x, y, w, h, t, s, fc="#FFFFFF", ec=BLUE_BORDER, tc=NAVY, title_size=8.4, sub_size=7.3)

    _arrow(ax, 0.605, 0.22, 0.645, 0.355, color=BLUE, lw=1.6)
    _arrow(ax, 0.67, 0.475, 0.695, 0.555, color=BLUE, lw=1.6)
    _arrow(ax, 0.715, 0.675, 0.74, 0.755, color=BLUE, lw=1.6)
    ax.text(0.815, 0.47, "2× Upsample\n(rebuild grid)", fontsize=7.0, color=SLATE, ha="center", va="center")

    # Skip connections
    for sy, sx1, sx2 in zip([0.81, 0.615, 0.415], [0.322, 0.365, 0.408], [0.673, 0.63, 0.587]):
        _arrow(ax, sx1, sy, sx2, sy, color=RED, lw=1.5, ls="--")
    ax.text(0.498, 0.86, "Skip connections (pass sharp bar edges directly)",
            ha="center", va="center", fontsize=7.6, fontweight="bold", color=RED,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#FFFFFF", edgecolor=RED_BORDER))

    _arrow(ax, 0.816, 0.815, 0.842, 0.815, color=SLATE, lw=1.5)
    _box(ax, 0.845, 0.745, 0.138, 0.14, r"Output $\hat{\rho}$", "Filter + Exact Vf\n(60 × 120)",
         fc=GREEN_LIGHT, ec=GREEN_BORDER, tc=GREEN, title_size=8.4, sub_size=7.0)

    ax.text(0.14, 0.145, "Encoder zooms out\nto find global load paths",
            ha="center", va="center", fontsize=7.8, color=SLATE,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFFFFF", edgecolor=SLATE_BORDER))
    ax.text(0.86, 0.145, "Decoder + skips\nkeep thin struts crisp",
            ha="center", va="center", fontsize=7.8, color=SLATE,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFFFFF", edgecolor=SLATE_BORDER))

    # Right: Inside ONE U-Net Unit (ResFiLMBlock)
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor(SLATE_LIGHT)
    ax2.set_xlim(0, 1); ax2.set_ylim(0, 1)
    ax2.set_xticks([]); ax2.set_yticks([])
    for sp_ in ax2.spines.values():
        sp_.set_edgecolor(SLATE_BORDER); sp_.set_linewidth(1.2)

    ax2.text(0.5, 0.945, "What One U-Net Unit Looks Like Inside",
             ha="center", va="center", fontsize=10.0, fontweight="bold", color=NAVY)
    ax2.text(0.5, 0.88, "Each Encoder & Decoder stage uses this ResFiLM block:",
             ha="center", va="center", fontsize=7.9, color=SLATE)

    _box(ax2, 0.21, 0.74, 0.62, 0.09, "Input Feature Map (C × H × W)", "",
         fc="#FFFFFF", ec=SLATE_BORDER, title_size=8.4)
    _arrow(ax2, 0.52, 0.735, 0.52, 0.68, color=SLATE, lw=1.5)

    _box(ax2, 0.21, 0.56, 0.62, 0.11, "Two 3×3 Conv + BatchNorm + SiLU",
         "Learns local bar angles & joint shapes",
         fc="#FFFFFF", ec=BLUE_BORDER, tc=NAVY, title_size=8.4, sub_size=7.3)
    _arrow(ax2, 0.52, 0.555, 0.52, 0.50, color=SLATE, lw=1.5)

    _box(ax2, 0.21, 0.37, 0.62, 0.12, "FiLM Layer:  h_out = (1 + γ) · h + β",
         "Scales (γ) & shifts (β) features from [Vf, 1−Vf, ||F||]",
         fc=BLUE_LIGHT, ec=BLUE, tc=BLUE, sc=SLATE, lw=1.5, title_size=8.4, sub_size=7.2)
    _arrow(ax2, 0.52, 0.365, 0.52, 0.31, color=SLATE, lw=1.5)

    _box(ax2, 0.21, 0.20, 0.62, 0.10, "Squeeze-and-Excitation (SE) Channel Gate",
         "Highlights active load-carrying feature channels",
         fc="#FFFFFF", ec=SLATE_BORDER, tc=NAVY, title_size=8.2, sub_size=7.2)
    _arrow(ax2, 0.52, 0.195, 0.52, 0.14, color=SLATE, lw=1.5)

    _box(ax2, 0.21, 0.04, 0.62, 0.095, "Add 1×1 Residual Shortcut + SiLU",
         "Keeps gradients healthy across all 4 scales",
         fc=GREEN_LIGHT, ec=GREEN_BORDER, tc=GREEN, title_size=8.2, sub_size=7.2)

    _arrow(ax2, 0.20, 0.785, 0.20, 0.088, color=SLATE, lw=1.6, rad=0.22)
    ax2.text(0.06, 0.44, "1×1\nResidual", ha="center", va="center", fontsize=7.4, color=SLATE)

    out_path = os.path.join(OUT_DIR, "fig_what_is_unet_visual.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_fig_physics_modules():
    """Slide 6 Visual: Real Green's Potentials + Real gamma/beta Vf=0.26 vs 0.50 + Newton shift mu."""
    d = np.load(os.path.join(BASE, "topo_dataset_3000.npz"))
    sample_inp = torch.from_numpy(d["inputs"][4:5]).float()

    stem = PhysicsFeatureStem()
    with torch.no_grad():
        dense_12, _, _ = stem(sample_inp)
    raw_load_mag = torch.sqrt(sample_inp[0, 3]**2 + sample_inp[0, 4]**2).numpy()
    phi_bc_21 = dense_12[0, 7].numpy()
    phi_f_mag = torch.sqrt(dense_12[0, 8]**2 + dense_12[0, 9]**2).numpy()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TopoUNet(in_channels=6, out_channels=1, base_filters=64).to(device)
    ckpt_path = os.path.join(BASE, "checkpoints", "best_unet_rl.pth")
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state, strict=False)
    model.eval()

    inp_low = sample_inp.clone().to(device); inp_low[:, 5] = 0.26
    inp_high = sample_inp.clone().to(device); inp_high[:, 5] = 0.50
    with torch.no_grad():
        pred_low = model(inp_low)[0, 0].cpu().numpy()
        pred_high = model(inp_high)[0, 0].cpu().numpy()

    fig = plt.figure(figsize=(12.2, 3.65), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    gs = gridspec.GridSpec(2, 6, width_ratios=[1.0, 1.0, 1.0, 1.05, 1.05, 1.22],
                           wspace=0.25, hspace=0.40, left=0.012, right=0.988, top=0.86, bottom=0.06)

    ax_g1 = fig.add_subplot(gs[0, 0])
    ax_g1.imshow(raw_load_mag, cmap="gray_r", aspect="equal")
    ys, xs = np.where(raw_load_mag > 1e-4)
    ax_g1.scatter(xs, ys, s=55, facecolors="none", edgecolors=RED, linewidths=1.8)
    ax_g1.set_title("Raw Point Load\n(99.9% zeros)", fontsize=8.4, fontweight="bold", color=RED)
    ax_g1.set_xticks([]); ax_g1.set_yticks([])

    ax_g2 = fig.add_subplot(gs[0, 1])
    ax_g2.imshow(phi_f_mag, cmap="Blues", aspect="equal")
    ax_g2.set_title("Load Potential φ_F\n(Gaussian σ = 9)", fontsize=8.4, fontweight="bold", color=NAVY)
    ax_g2.set_xticks([]); ax_g2.set_yticks([])

    ax_g3 = fig.add_subplot(gs[0, 2])
    ax_g3.imshow(phi_bc_21, cmap="Blues", aspect="equal")
    ax_g3.set_title("Support Potential φ_bc\n(Gaussian σ = 21)", fontsize=8.4, fontweight="bold", color=NAVY)
    ax_g3.set_xticks([]); ax_g3.set_yticks([])

    ax_att = fig.add_subplot(gs[1, 0:3])
    ax_att.set_facecolor(SLATE_LIGHT)
    ax_att.set_xlim(0, 1); ax_att.set_ylim(0, 1)
    ax_att.set_xticks([]); ax_att.set_yticks([])
    for sp_ in ax_att.spines.values():
        sp_.set_edgecolor(SLATE_BORDER); sp_.set_linewidth(1.1)
    ax_att.text(0.5, 0.74, "Why Green's Potentials?", ha="center", va="center",
                fontsize=8.8, fontweight="bold", color=NAVY)
    ax_att.text(0.5, 0.33,
                "Raw loads only touch 1–2 boundary pixels, so early 3×3 filters see mostly zeros.\n"
                "Blurring supports & loads (σ = 9, 21) gives every pixel a smooth distance cue right away.",
                ha="center", va="center", fontsize=7.7, color=SLATE)

    ax_f1 = fig.add_subplot(gs[0, 3])
    ax_f1.imshow(pred_low, cmap="gray_r", vmin=0, vmax=1, aspect="equal")
    ax_f1.set_title("Same Beam @ Vf = 0.26\n(γ, β produce thin bars)", fontsize=8.3, fontweight="bold", color=BLUE)
    ax_f1.set_xticks([]); ax_f1.set_yticks([])
    for sp_ in ax_f1.spines.values():
        sp_.set_edgecolor(BLUE_BORDER); sp_.set_linewidth(1.5)

    ax_f2 = fig.add_subplot(gs[0, 4])
    ax_f2.imshow(pred_high, cmap="gray_r", vmin=0, vmax=1, aspect="equal")
    ax_f2.set_title("Same Beam @ Vf = 0.50\n(γ, β produce thick bars)", fontsize=8.3, fontweight="bold", color=BLUE)
    ax_f2.set_xticks([]); ax_f2.set_yticks([])
    for sp_ in ax_f2.spines.values():
        sp_.set_edgecolor(BLUE_BORDER); sp_.set_linewidth(1.5)

    ax_f_exp = fig.add_subplot(gs[1, 3:5])
    ax_f_exp.set_facecolor(BLUE_LIGHT)
    ax_f_exp.set_xlim(0, 1); ax_f_exp.set_ylim(0, 1)
    ax_f_exp.set_xticks([]); ax_f_exp.set_yticks([])
    for sp_ in ax_f_exp.spines.values():
        sp_.set_edgecolor(BLUE_BORDER); sp_.set_linewidth(1.1)
    ax_f_exp.text(0.5, 0.74, "What Do γ (Scale) & β (Shift) Do?", ha="center", va="center",
                  fontsize=8.8, fontweight="bold", color=BLUE)
    ax_f_exp.text(0.5, 0.33,
                  "Predicted from [Vf, 1−Vf, ||F||], γ multiplies and β shifts\n"
                  "feature channels—acting like a dial for bar thickness.",
                  ha="center", va="center", fontsize=7.7, color=NAVY)

    ax_vp = fig.add_subplot(gs[0, 5])
    z = np.linspace(-5, 5, 200)
    ax_vp.plot(z, 1 / (1 + np.exp(-z)), "--", color="#94A3B8", lw=1.6, label="Raw σ(z̃)")
    ax_vp.plot(z, 1 / (1 + np.exp(-(z - 1.15))), "-", color=GREEN, lw=2.1, label="Shifted σ(z̃+μ)")
    ax_vp.axhline(0.36, color=RED, linestyle=":", lw=1.3, label="Target Vf")
    ax_vp.set_title("Volume Shift μ\n(Exact Target Vf)", fontsize=8.4, fontweight="bold", color=GREEN)
    ax_vp.tick_params(labelsize=6.5)
    ax_vp.legend(fontsize=6.4, loc="lower right", framealpha=0.92)
    ax_vp.grid(True, alpha=0.22)

    ax_vp_exp = fig.add_subplot(gs[1, 5])
    ax_vp_exp.set_facecolor(GREEN_LIGHT)
    ax_vp_exp.set_xlim(0, 1); ax_vp_exp.set_ylim(0, 1)
    ax_vp_exp.set_xticks([]); ax_vp_exp.set_yticks([])
    for sp_ in ax_vp_exp.spines.values():
        sp_.set_edgecolor(GREEN_BORDER); sp_.set_linewidth(1.1)
    ax_vp_exp.text(0.5, 0.74, "What Is μ (Mu)?", ha="center", va="center",
                   fontsize=8.8, fontweight="bold", color=GREEN)
    ax_vp_exp.text(0.5, 0.33,
                   "A scalar offset solved in\n6 Newton steps so average\ndensity equals Vf exactly.",
                   ha="center", va="center", fontsize=7.6, color=NAVY)

    out_path = os.path.join(OUT_DIR, "fig_physics_modules_visual.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_fig_failure_modes():
    """Slide 8 Visual: Clean illustration of the 4 failure modes discovered during FEA audit."""
    fig, axes = plt.subplots(1, 4, figsize=(12.2, 2.45), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    plt.subplots_adjust(wspace=0.22, left=0.015, right=0.985, top=0.80, bottom=0.18)

    ax = axes[0]
    grid1 = np.zeros((5, 7)); grid1[2:, 2:5] = 1.0; grid1[0, 3] = 0.28; grid1[1, 3] = 0.31
    ax.imshow(grid1, cmap="gray_r", vmin=0, vmax=1)
    ax.add_patch(Rectangle((2.5, -0.5), 1, 2, fill=False, edgecolor=RED, lw=2.0, linestyle="--"))
    ax.annotate("Load F", xy=(3, 0.0), xytext=(5.1, 0.35),
                arrowprops=dict(arrowstyle="->", color=RED, lw=1.8),
                fontsize=7.8, fontweight="bold", color=RED)
    ax.set_title("1. Eroded Load/Pin Pad\n(0.31 < 0.35 turns to void)", fontsize=8.5, fontweight="bold", color=NAVY)
    ax.set_xlabel("Fix 1: Lock solid 1.0 pad at pins/loads", fontsize=7.6, color=GREEN, fontweight="bold")
    ax.set_xticks([]); ax.set_yticks([])

    ax = axes[1]
    grid2 = np.zeros((5, 5))
    for i in range(5):
        grid2[i, i] = 1.0
    ax.imshow(grid2, cmap="gray_r", vmin=0, vmax=1)
    ax.scatter([0.5, 1.5, 2.5, 3.5], [0.5, 1.5, 2.5, 3.5], s=65, facecolors="#FEE2E2", edgecolors=RED, linewidths=1.6, zorder=5)
    ax.set_title("2. Diagonal Corner Hinges\n(1-node touch has 0 bending stiffness)", fontsize=8.5, fontweight="bold", color=NAVY)
    ax.set_xlabel("Fix 1: Bridge corners into shared edges", fontsize=7.6, color=GREEN, fontweight="bold")
    ax.set_xticks([]); ax.set_yticks([])

    ax = axes[2]
    x_v = np.linspace(0, 1, 100)
    y_v = np.exp(-((x_v - 0.38) / 0.14) ** 2) * 0.6 + np.exp(-((x_v - 0.92) / 0.06) ** 2)
    ax.fill_between(x_v, y_v, color="#CBD5E1", alpha=0.8)
    ax.axvline(0.35, color=RED, linestyle="--", lw=1.8, label="Fixed τ=0.35")
    ax.axvline(0.44, color=GREEN, linestyle="-", lw=1.8, label="Top-K Vf")
    ax.legend(fontsize=6.6, loc="upper left")
    ax.set_title("3. Volume Drift at τ = 0.35\n(Hard cutoff alters total mass)", fontsize=8.5, fontweight="bold", color=NAVY)
    ax.set_xlabel("Fix 1: Top-K exact Vf selection", fontsize=7.6, color=GREEN, fontweight="bold")
    ax.set_xticks([]); ax.set_yticks([])

    ax = axes[3]
    d = np.load(os.path.join(BASE, "topo_dataset_3000.npz"))
    t2450 = d["targets"][2450]
    t_tensor = torch.from_numpy(t2450[None, None]).float()
    eroded = -torch.nn.functional.max_pool2d(-t_tensor, kernel_size=5, stride=1, padding=2)
    opened = torch.nn.functional.max_pool2d(eroded, kernel_size=5, stride=1, padding=2)
    thin_mask = torch.clamp(t_tensor - opened, 0.0, 1.0)[0, 0].numpy()

    rgb = np.ones((*t2450.shape, 3), dtype=np.float32)
    rgb[t2450 > 0.35] = [0.18, 0.23, 0.31]
    rgb[thin_mask > 0.25] = [0.78, 0.14, 0.18]
    ax.imshow(rgb, aspect="equal")
    ax.set_title("4. Missing Thin Web Struts\n(Red bar = few pixels, critical for buckling)", fontsize=8.4, fontweight="bold", color=NAVY)
    ax.set_xlabel("Solved in Stage 2: Online FEA RL Critic", fontsize=7.6, color=BLUE, fontweight="bold")
    ax.set_xticks([]); ax.set_yticks([])

    out_path = os.path.join(OUT_DIR, "fig_failure_modes_visual.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_fig_simp_judge_rl():
    """Slide 9 Visual: Clean academic block diagram of Stage 2 SIMP-Judge RL loop."""
    fig, ax = plt.subplots(figsize=(6.9, 4.35), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor(SLATE_LIGHT)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xticks([]); ax.set_yticks([])
    for sp_ in ax.spines.values():
        sp_.set_edgecolor(SLATE_BORDER); sp_.set_linewidth(1.2)

    ax.text(0.5, 0.94, "How Stage 2 Works: Online Sparse FEA Critic Inside Training",
            ha="center", va="center", fontsize=10.0, fontweight="bold", color=NAVY)

    _box(ax, 0.04, 0.56, 0.27, 0.25, r"TopoUNet Policy $\pi_\theta$",
         "Predicts continuous\n" + r"density $\hat{\rho}$ (60×120)",
         fc=BLUE_LIGHT, ec=BLUE, tc=BLUE, title_size=9.4, sub_size=7.8)

    _box(ax, 0.04, 0.10, 0.27, 0.23, r"Frozen Stage 1 $\pi_{\mathrm{ref}}$",
         "Keeps policy from\nforgetting good beams",
         fc="#FFFFFF", ec=SLATE_BORDER, tc=NAVY, title_size=9.0, sub_size=7.7)
    _arrow(ax, 0.175, 0.335, 0.175, 0.555, color=SLATE, lw=1.5)

    _arrow(ax, 0.315, 0.685, 0.395, 0.685, color=BLUE, lw=1.8)
    _box(ax, 0.40, 0.585, 0.23, 0.20, "0.06 Density Floor",
         r"$\tilde{\rho} = \max(\hat{\rho},\, 0.06)$" + "\nso missing bars get gradients",
         fc="#FFFFFF", ec=SLATE_BORDER, tc=NAVY, title_size=9.0, sub_size=7.5)
    _arrow(ax, 0.635, 0.685, 0.695, 0.685, color=BLUE, lw=1.8)

    _box(ax, 0.70, 0.56, 0.26, 0.25, "8-Thread FEA Solver",
         r"Solves $\mathbf{K}(\tilde{\rho})\mathbf{U} = \mathbf{F}$" + "\non CPU per batch",
         fc=GREEN_LIGHT, ec=GREEN_BORDER, tc=GREEN, title_size=9.4, sub_size=7.8)

    _arrow(ax, 0.83, 0.555, 0.83, 0.42, color=GREEN, lw=1.8)

    fb_bg = FancyBboxPatch((0.365, 0.08), 0.595, 0.33,
                           boxstyle="round,pad=0.008,rounding_size=0.018",
                           facecolor="#FFFFFF", edgecolor=BLUE_BORDER, linewidth=1.4)
    ax.add_patch(fb_bg)
    ax.text(0.662, 0.36, "Four Signals Returned to Update the Network",
            ha="center", va="center", fontsize=9.0, fontweight="bold", color=BLUE)
    ax.text(0.662, 0.20,
            "1. Exact self-adjoint stiffness gradient ∂C/∂ρ (filtered by cone H)\n"
            "2. 1-step OC teacher target OC₁(ρ) showing where SIMP moves next\n"
            "3. RL advantage weight A_i in [1.0, 3.5] (upweights high-compliance beams)\n"
            "4. 3.5× thin-strut mask (extra weight on slender 2–4 px internal braces)",
            ha="center", va="center", fontsize=7.4, color=NAVY, linespacing=1.35)

    _arrow(ax, 0.36, 0.24, 0.25, 0.555, color=BLUE, lw=1.9, rad=-0.16)
    ax.text(0.32, 0.48, "Gradient\nupdate", ha="center", va="center",
            fontsize=7.6, fontweight="bold", color=BLUE)

    out_path = os.path.join(OUT_DIR, "fig_simp_judge_rl_loop.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def build_all_visuals():
    generate_all_equations()
    generate_fig_simp_vs_unet()
    generate_fig_6channel_real_sample()
    generate_fig_what_is_unet()
    generate_fig_physics_modules()
    generate_fig_failure_modes()
    generate_fig_simp_judge_rl()
    print("Generated clean academic visuals in:", OUT_DIR)


if __name__ == "__main__":
    build_all_visuals()
