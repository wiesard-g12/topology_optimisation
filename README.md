# Real-Time Structural Topology Optimization via Physics-Induced Deep Learning & SIMP-Judge RL

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An end-to-end computational mechanics and deep learning framework for **2D Continuum & Truss Structural Topology Optimization**. This repository pairs a multi-core **Solid Isotropic Material with Penalization (SIMP)** finite element engine (with active in-plane Euler buckling sensitivity) with an **8.74M-parameter Physics-Induced U-Net (`TopoUNet` / `PI-UNet`)** fine-tuned inside a differentiable **SIMP-Judge Reinforcement Learning (RL) Environment**.

Rather than iterating through 80 sparse FEA solves ($18.2\text{–}27.2\text{ s}$ per design on CPU), `TopoUNet` predicts the full structural layout in a **single forward pass** ($8.6\text{–}28.0\text{ ms}$ on GPU, **$> 800\times$ faster**), and when paired with a lightweight 5-step Optimality Criteria (OC) polish (`RL U-Net + OC5`), achieves **$97.0\%$ multi-constraint structural pass rate** ($1.020\times$ median compliance ratio, $0.841$ Dice) at **$5.4\times\text{–}11.5\times$ speedup** over classical 80-iteration SIMP.

---

## Key Quantitative Results

### 1. 100-Sample Unseen Held-Out Ablation Study (`run_paper_ablation_100.py`)
Evaluated across $N = 100$ unseen held-out test cases ($0/100$ overlap with training split, minimum 5-channel $L_2$ distance $= 0.0663 > 0$) on a $120 \times 60$ bilinear $Q_4$ mesh ($14,762$ DOFs) under $F = 1,500\text{ N}$ on Structural Steel A36 ($E = 200\text{ GPa}, \sigma_y = 250\text{ MPa}$):

| Method | FEA Calls | Stable $C/C^*$ (Mean $\pm$ SD) | $C/C^*$ Median | Dice (Mean $\pm$ SD) | Yield FoS | Buckling $\lambda_1$ | **All Constraints Pass (%)** | Total Time (ms) | **Speedup vs SIMP** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **M0: SIMP (80 iter)** | 80 | $1.00 \pm 0.00$ | $1.000\times$ | $1.000 \pm 0.000$ | $13.84$ | $56.79$ | **100.0%** | $22,508.1$ | $1.0\times$ |
| **M1: Base U-Net (Naive $\hat{\rho} \ge 0.35$)** | 0 | $1.26 \pm 0.37$ | $1.470\times$ | $0.807 \pm 0.110$ | $10.21$ | $53.08$ | $11.0\%$ | $25.78$ | **$873.1\times$** |
| **M2: Base U-Net (VolQuant)** | 0 | $1.34 \pm 0.42$ | $2.140\times$ | $0.804 \pm 0.112$ | $8.99$ | $45.36$ | $55.0\%$ | $26.67$ | **$844.1\times$** |
| **M3: Base U-Net + ConvPost** | 0 | $1.34 \pm 0.42$ | $2.140\times$ | $0.804 \pm 0.112$ | $8.98$ | $45.36$ | $55.0\%$ | $27.74$ | **$811.5\times$** |
| **M4: RL U-Net Pure (0 FEA)** | 0 | $1.36 \pm 0.44$ | **$1.860\times$** | $0.803 \pm 0.111$ | $8.99$ | $42.45$ | **$57.0\%$** | **$28.01$** | **$803.6\times$** |
| **M5: Base U-Net + OC5** | 5 | $1.07 \pm 0.15$ | $1.024\times$ | $0.836 \pm 0.109$ | $12.89$ | $57.85$ | $98.0\%$ | $4,237.1$ | $5.3\times$ |
| **M6: RL U-Net + OC2 (Ours)** | 2 | $1.16 \pm 0.29$ | $1.054\times$ | $0.828 \pm 0.113$ | $11.46$ | $50.85$ | **$86.0\%$** | **$2,384.7$** | **$9.4\times$** |
| **M7: RL U-Net + OC5 (Ours)** | 5 | $1.09 \pm 0.21$ | **$1.020\times$** | **$0.841 \pm 0.112$** | $12.83$ | $55.65$ | **$97.0\%$** | **$4,171.3$** | **$5.4\times$** |

*All-Constraints Pass requires simultaneous satisfaction of: (1) load-to-support connectivity, (2) stiffness $C/C^* \le 2.5$, (3) Von Mises yield safety $\text{FoS} \ge 1.0$, (4) Euler buckling stability $\lambda_1 \ge 1.0$, and (5) volume conservation $|\Delta V_f| \le 0.02$.*

### 2. Out-of-Dataset Generalization: 24 Brand-New Parametric Cases (`run_paper_parametric_variations.py`)
Evaluated across 4 brand-new parametric suites ($0/24$ matches in `topo_dataset_3000.npz`, minimum max-channel distance $= 0.1883 > 0$):

| Parametric Suite ($N=6$ each) | `RL U-Net + OC5` Pass Rate | Median $C/C^*$ | Mean Dice | Avg Time (ms) | Speedup vs SIMP |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Suite 1: Loading Variations** | **100.0%** (6/6) | $1.23\times$ | $0.692$ | $2,367.4$ | $11.9\times$ |
| **Suite 2: Support Positions** | **83.3%** (5/6) | $1.14\times$ | $0.761$ | $2,311.2$ | $11.0\times$ |
| **Suite 3: Load Angles** ($\theta \in [-115^\circ, -30^\circ]$) | **100.0%** (6/6) | $1.11\times$ | $0.764$ | $2,308.5$ | $11.7\times$ |
| **Suite 4: Volume Fraction Sweep** ($V_f \in [0.25, 0.50]$) | **66.7%** (100% for $V_f \ge 0.35$) | $1.15\times$ | $0.779$ | $2,442.8$ | $11.5\times$ |
| **Overall (All 24 Unseen Cases)** | **87.5%** (21/24) | **$1.16\times$** | **$0.749$** | **$2,357.5$** | **$11.5\times$** |

---

## Visual Overview

### 1. 100-Sample Unseen Ablation Study & Two-Stage Training Curves
![100-Sample Unseen Ablation Study](images/paper_fig1_ablation_comparison.png)
![Combined Stage 1 & Stage 2 RL Training Curves](images/paper_fig2_training_curves_combined.png)

### 2. 24-Case Out-of-Dataset Parametric Variations
![24-Case Parametric Sweeps](images/paper_fig3_parametric_sweeps.png)
![Parametric Variations Visual Gallery](images/paper_fig4_parametric_gallery.png)

### 3. 4-Way Side-by-Side Generalization on Unseen Beams ($F = 1,500\text{ N}$, Steel A36)
Comparison of **(1) Unoptimized Uniform Block**, **(2) 80-Iteration Classical SIMP**, **(3) Baseline U-Net (Naive $\hat{\rho} \ge 0.35$)**, and **(4) SIMP-Judge RL U-Net (`best_unet_rl.pth`)**:

![New Random Cantilever 4-Way Comparison](images/new_cantilever_4way.png)
![New Random Bridge Beam 4-Way Comparison](images/new_bridge_beam_4way.png)

### 4. 100-Sample Structural Stability Audit (`95.0%` Stable) & Active Buckling-Aware SIMP
![100-Sample SIMP-Judge RL Stability Report](images/stability_100_rl_report.png)
![Experiment 2 Bridge With Buckling](images/exp2_with_buckling_sample2_bridge.png)
![Experiment 3 MBB Comparison](images/exp3_comparison_sample1_mbb.png)

---

## Repository Structure

```text
topo_opto/
├── simp_solver.py                       # Unified 2D Q4 FEA, Von Mises stress, geometric stiffness KG & SIMP solver
├── dataset_generator.py                 # Multi-core parallel SIMP dataset generator (canonical + Sosnovik Poisson fixtures)
├── dataset.py                           # PyTorch Dataset & DataLoaders with physics-consistent mirror augmentations
├── unet_model.py                        # 8.74M-param TopoUNet (PhysicsFeatureStem, ResFiLM, 4-Head MHSA, VolProj)
├── losses.py                            # Stage 1 physics composite loss, exact nodal BC reconstruction, stability inspector
├── losses_rl_ver.py                     # Stage 2 SIMP-Judge RL environment, self-adjoint FEA critic, White Top-Hat loss
├── train_unet.py                        # Stage 1 supervised physics-guided GPU training (AMP FP16, TF32, Cosine LR)
├── train_unet_rl_ver.py                 # Stage 2 SIMP-Judge RL & self-adjoint physics fine-tuning pipeline
├── run_paper_ablation_100.py            # 8-method ablation benchmark on N=100 unseen held-out test cases
├── run_paper_parametric_variations.py   # 24-case out-of-dataset parametric generalization benchmark
├── evaluate_stability_100.py            # 100-sample structural stability & breakage audit (connectivity, FEA, FoS, λ₁)
├── compare_new_beams_side_by_side.py    # 4-way generalization benchmark on newly generated beams under 1500 N load
├── generate_validation_comparison.py    # Held-out validation evaluator & publication summary figure generator
├── generate_paper_excel.py              # Multi-sheet publication Excel workbook builder (Paper_Results_Master_Tables.xlsx)
├── generate_ppt_visuals.py              # Matplotlib equation & schematic diagram generator for presentation slides
├── make_ppt.py                          # Automated PowerPoint presentation builder (Topology_Optimization_Presentation_Final.pptx)
├── predict_unet.py                      # Full-dataset inference latency benchmark & comparison plotter
├── visualize_data.py                    # Engineering drawing primitives (pins, rollers, load vectors, scorecards)
├── visualize_unet.py                    # 5-mode diagnostic suite (comparison, sweep_vf, sweep_threshold, stress, batch)
├── interactive_demo.py                  # Fast CLI benchmark & dataset sample runner
├── demo_server.py                       # Zero-dependency browser web app for real-time interactive design & live SIMP
├── checkpoints/
│   ├── best_unet.pth                    # Stage 1 baseline TopoUNet weights (50 epochs on 3,000 samples)
│   ├── best_unet_rl.pth                 # Stage 2 SIMP-Judge RL fine-tuned TopoUNet weights
│   ├── training_curves.png              # Stage 1 training & validation curves
│   ├── training_curves_rl.png           # Stage 2 SIMP-Judge RL fine-tuning curves
│   ├── training_history.json            # Stage 1 training metrics log
│   ├── training_history_rl.json         # Stage 2 RL fine-tuning metrics log
│   ├── paper_ablation_100_report.json   # Complete 8-method, 100-sample unseen ablation JSON log
│   ├── paper_parametric_24_report.json  # Complete 24-case unseen parametric sweep JSON log
│   ├── stability_100_report.json        # 100-sample baseline stability audit JSON
│   ├── stability_100_rl_report.json     # 100-sample SIMP-Judge RL stability audit JSON
│   └── new_beams_4way_report.json       # Quantitative report for 4-way unseen beam study
├── images/                              # Publication figures, stability plots, and PPT visual assets
├── topo_dataset_3000.npz                # 3,000-sample verified SIMP ground-truth dataset (6-ch inputs, targets, strain energy)
├── Research_Paper.tex                   # Complete LaTeX research paper manuscript
├── Paper_Results_Master_Tables.xlsx     # Formatted 7-sheet Excel workbook with all publication tables & raw logs
├── Topology_Optimization_Presentation_Final.pptx # Final presentation slide deck
└── topo_opti_project.pdf                # Project specification document
```

---

## Mathematical & Architectural Formulation

### 1. Standardized 6-Channel Input Representation
Every structural problem on the $N_y \times N_x = 60 \times 120$ bilinear quadrilateral ($Q_4$) mesh is encoded as a 6-channel spatial tensor $\mathbf{X} \in \mathbb{R}^{6 \times 60 \times 120}$ paired with converged SIMP density $\boldsymbol{\rho}^* \in [0, 1]^{60 \times 120}$ and element strain energy $e_e = \mathbf{u}_e^T \mathbf{K}_e \mathbf{u}_e$:

| Channel | Name | Shape | Range | Physical Meaning |
| :---: | :--- | :---: | :---: | :--- |
| `0` | `ch_domain` | $(60, 120)$ | $\{0.0, 1.0\}$ | Active design domain mask ($1.0 = \text{optimizable continuum}$) |
| `1` | `ch_bc_x` | $(60, 120)$ | $[0.0, 1.0]$ | Horizontal displacement constraint mask ($U_x = 0$, $0.25$/node) |
| `2` | `ch_bc_y` | $(60, 120)$ | $[0.0, 1.0]$ | Vertical displacement constraint mask ($U_y = 0$, $0.25$/node) |
| `3` | `ch_fx` | $(60, 120)$ | $[-1.5, +1.5]$ | Horizontal applied nodal force component $F_x$ |
| `4` | `ch_fy` | $(60, 120)$ | $[-1.5, +1.5]$ | Vertical applied nodal force component $F_y$ |
| `5` | `ch_vf` | $(60, 120)$ | $[0.22, 0.55]$ | Uniform target volume fraction field $V_f$ |

### 2. `TopoUNet` (`PI-UNet`) Architecture (`unet_model.py`)
```mermaid
flowchart LR
    In["6-Ch Input<br/>(B, 6, 60, 120)"] --> Stem["PhysicsFeatureStem<br/>Green's Potentials + Coords<br/>(B, 12, 60, 120)"]
    Stem --> Enc["4-Stage ResFiLM Encoder<br/>(64 → 128 → 256 → 512)"]
    Enc --> Attn["LoadPathSelfAttention<br/>4-Head MHSA @ 8×16"]
    Attn --> Dec["ResFiLM Decoder<br/>+ Skip Connections"]
    Dec --> Filter["ConicalSIMPFilter<br/>(r_min = 1.5)"]
    Filter --> Proj["DifferentiableVolumeProjection<br/>6-Step Newton-Raphson (ΔVf = 0)"]
    Proj --> Out["Predicted Topology<br/>(B, 1, 60, 120)"]
```

### 3. SIMP-Judge RL & Self-Adjoint Physics Environment (`losses_rl_ver.py`)
To eliminate thin-strut erosion and boundary pin disconnection observed under purely pixel-supervised training, `SIMPJudgeEnvironment` embeds a multi-threaded sparse $Q_4$ FEA solver directly inside Stage 2 fine-tuning:
1. **Self-Adjoint Compliance Gradient:**
   $$\frac{\partial C}{\partial \hat{\rho}_e} = -p(E_0 - E_{\min})\tilde{\rho}_e^{p-1}\left(\mathbf{u}_e^T \mathbf{K}_0 \mathbf{u}_e\right)$$
   filtered through Sigmund's conical sensitivity operator $\mathbf{H}$ ($r_{\min}=1.5$).
2. **Online 1-Step Optimality Criteria (OC) Teacher (`rho_judge`):** Computes a volume-preserving 1-step OC update $\boldsymbol{\rho}_{\text{judge}} = \text{OC}_1(\hat{\boldsymbol{\rho}}, \widehat{\nabla C})$ as a dense structural refinement target.
3. **White Top-Hat Thin-Strut Detector:** Isolates $2\text{–}4$ pixel internal bracing bars via $\text{TopHat}_5(\boldsymbol{\rho}^*) = \text{clamp}(\boldsymbol{\rho}^* - \delta_5(\varepsilon_5(\boldsymbol{\rho}^*)), 0, 1)$ and upweights them by $3.5\times$.
4. **RL Stability Reward & Advantage Weighting:**
   $$R_i = \exp\left(-0.75 \max\left(0, \frac{C(\hat{\boldsymbol{\rho}}_i)}{C_i^*} - 1.0\right)\right), \quad A_i = 1.0 + 2.5(1.0 - R_i) \in [1.0, 3.5]$$

---

## Quickstart & Execution Guide

### Prerequisites
```bash
pip install numpy scipy matplotlib torch openpyxl python-pptx
```
*(Core solver, training, and web demo only require `numpy`, `scipy`, `matplotlib`, and `torch`; `openpyxl` and `python-pptx` are only needed to regenerate the Excel workbook and PowerPoint deck.)*

### 1. Interactive Web Application (`demo_server.py`)
Launch the zero-dependency browser UI with real-time `TopoUNet` inference and live SIMP comparison:
```bash
python demo_server.py --port 5000 --checkpoint checkpoints/best_unet_rl.pth --dataset topo_dataset_3000.npz
```
Open `http://127.0.0.1:5000` in your browser.

### 2. Publication Benchmarks & Reports
```bash
# 8-method ablation study on N=100 unseen held-out test cases
python run_paper_ablation_100.py

# 24-case out-of-dataset parametric generalization study
python run_paper_parametric_variations.py

# Regenerate Paper_Results_Master_Tables.xlsx from the JSON benchmark logs
python generate_paper_excel.py

# Regenerate the final PowerPoint presentation deck
python make_ppt.py
```

### 3. 100-Sample Stability Audit & 4-Way Unseen Beam Comparison
```bash
# 100-sample structural stability audit (95.0% overall stability)
python evaluate_stability_100.py --dataset topo_dataset_3000.npz --checkpoint checkpoints/best_unet_rl.pth --polish_steps 5

# 4-way comparison (Uniform Block vs SIMP vs Baseline U-Net vs RL U-Net) under 1,500 N
python compare_new_beams_side_by_side.py
```

### 4. Multi-Mode U-Net Diagnostic Suite (`visualize_unet.py`)
```bash
# 6-panel engineering comparison (BCs, SIMP, Continuous, Binarized, Error, Histogram)
python visualize_unet.py --mode comparison --sample_idx 132 --checkpoint checkpoints/best_unet_rl.pth

# Real-time Volume Fraction parameter sweep (Vf = 0.25, 0.35, 0.45, 0.55)
python visualize_unet.py --mode sweep_vf --case cantilever --checkpoint checkpoints/best_unet_rl.pth

# 2D plane-stress Von Mises recovery & Factor of Safety verification
python visualize_unet.py --mode stress --sample_idx 132 --material steel --force 1500

# Batch statistical scorecard
python visualize_unet.py --mode batch --dataset topo_dataset_3000.npz --num_samples 100
```

### 5. Unified SIMP & Active Buckling Solver (`simp_solver.py`)
```bash
python simp_solver.py --case bridge --volfrac 0.35 --compare-buckling --buckle-weight 0.45 --max-iter 50
```

### 6. Dataset Generation & Two-Stage Training
```bash
# 1. Generate 3,000-sample SIMP ground-truth dataset in parallel across CPU cores
python dataset_generator.py --num_samples 3000 --output topo_dataset_3000.npz --cores 12 --max_iter 80

# 2. Stage 1: Train baseline TopoUNet (50 epochs, AMP FP16)
python train_unet.py --dataset topo_dataset_3000.npz --epochs 50 --batch_size 32 --lr 1e-3

# 3. Stage 2: Fine-tune TopoUNet inside the SIMP-Judge RL environment
python train_unet_rl_ver.py --dataset topo_dataset_3000.npz --resume checkpoints/best_unet.pth --epochs 6 --batch_size 16 --judge_workers 8
```

---

## Deliverables

- **[`Research_Paper.tex`](Research_Paper.tex)**: Full LaTeX manuscript detailing the methodology, ablation study, and parametric generalization results.
- **[`Paper_Results_Master_Tables.xlsx`](Paper_Results_Master_Tables.xlsx)**: Multi-sheet Excel workbook containing all 7 publication tables and raw per-sample logs.
- **[`Topology_Optimization_Presentation_Final.pptx`](Topology_Optimization_Presentation_Final.pptx)**: Final presentation slide deck (reproducible via `make_ppt.py`).
- **[`topo_opti_project.pdf`](topo_opti_project.pdf)**: Original project specification document.

---

## Authors & Team Members

- **Aditya Amodkar** (CE23BTECH11004)
- **Ayush Dhakad** (CE23BTECH11010)
- **Pushpraj Singh Khichi** (CE23BTECH11043)
- **Vedant Gupta** (CE23BTECH11059) — [vedantgupta070@gmail.com](mailto:vedantgupta070@gmail.com)

GitHub Repository: [https://github.com/wiesard-g12/topology_optimisation/tree/new](https://github.com/wiesard-g12/topology_optimisation/tree/new)
