# Publication Results Report: Physics-Induced & SIMP-Judge RL Topology Optimization

> [!IMPORTANT]
> **Master Excel Workbook Available**: All 7 publication tables (including full 800-row unseen test logs and 144-row parametric case logs) have been compiled into a formatted multi-sheet Excel workbook:
> - **Excel File**: [`Paper_Results_Master_Tables.xlsx`](file:///c:/Users/vedan/OneDrive/Desktop/Study/topo_opto/Paper_Results_Master_Tables.xlsx)
> - **Excel Generator**: [`generate_paper_excel.py`](file:///c:/Users/vedan/OneDrive/Desktop/Study/topo_opto/generate_paper_excel.py)
> - **100-Sample Unseen Ablation Script & JSON**: [`run_paper_ablation_100.py`](file:///c:/Users/vedan/OneDrive/Desktop/Study/topo_opto/run_paper_ablation_100.py) | [`paper_ablation_100_report.json`](file:///c:/Users/vedan/OneDrive/Desktop/Study/topo_opto/checkpoints/paper_ablation_100_report.json)
> - **24-Case Parametric Variation Script & JSON**: [`run_paper_parametric_variations.py`](file:///c:/Users/vedan/OneDrive/Desktop/Study/topo_opto/run_paper_parametric_variations.py) | [`paper_parametric_24_report.json`](file:///c:/Users/vedan/OneDrive/Desktop/Study/topo_opto/checkpoints/paper_parametric_24_report.json)

---

## 1. Dataset, Train/Val/Test Split Independence, Representations & Architecture (Excel Sheet 1)

### 1.1 Dataset Scale, Consistent FEA Mesh & Unseen Split Verification
| Category | Parameter / Specification | Value / Configuration | Verification & Notes |
| :--- | :--- | :--- | :--- |
| **SIMP Ground-Truth Dataset** | [`topo_dataset_3000.npz`](file:///c:/Users/vedan/OneDrive/Desktop/Study/topo_opto/topo_dataset_3000.npz) | **3,000 samples** | Generated across 12 CPU cores with 80 Optimality Criteria (OC) FEA iterations per sample |
| **Out-of-Dataset Parametric Suite** | Unseen Parametric Variations | **24 brand-new cases** (4 suites $\times$ 6) | Newly synthesized across Load, Support, Angle $\theta$, and Volume $V_f$ variations |
| **Consistent FEA Mesh** | 2D Plane-Stress Continuum | **$120 \times 60$ bilinear $Q_4$ elements** | $7,200$ elements, $7,381$ nodes, $14,762$ global degrees of freedom (DOFs) |
| **Consistent Material & Filter** | SIMP Law & Sigmund Filter | $E_0=1.0, E_{\min}=10^{-9}, \nu=0.3, p=3.0, r_{\min}=1.5$ | Physical evaluation under $F=1500\text{ N}$ on A36 structural steel ($E=200\text{ GPa}, \sigma_y=250\text{ MPa}$) |
| **Data Split Protocol** | `torch.random_split(seed=42)` | **2,550 Train (85%) / 450 Held-Out (15%)** | Identical split seed used in both [`train_unet.py`](file:///c:/Users/vedan/OneDrive/Desktop/Study/topo_opto/train_unet.py) and [`train_unet_rl_ver.py`](file:///c:/Users/vedan/OneDrive/Desktop/Study/topo_opto/train_unet_rl_ver.py) |
| **Unseen Test Set 1 ($N=100$)** | Held-Out Test Split Audit | **0 / 100 overlap** with training set | Minimum $L_2$ distance in 5-ch boundary/load/volume space to any training sample $= \mathbf{0.0663 > 0}$ |
| **Unseen Test Set 2 ($N=24$)** | Parametric Variations Audit | **0 / 24 matches** in `topo_dataset_3000.npz` | Minimum max-channel distance to any sample in 3,000-sample dataset $= \mathbf{0.1883 > 0}$ |

### 1.2 Standardized Input & Output Tensor Representations
Every structural problem is represented as a 6-channel spatial input tensor $\mathbf{X} \in \mathbb{R}^{6 \times 60 \times 120}$ and 1-channel output topology $\hat{\boldsymbol{\rho}} \in [0, 1]^{1 \times 60 \times 120}$:
- **Channel 0 (`ch_domain`)**: Binary design domain indicator $\{0.0, 1.0\}$.
- **Channel 1 (`ch_bc_x`)**: Horizontal support constraint mask $U_x = 0$ in $[0.0, 1.0]$ (nodal $0.25$ incident element distribution).
- **Channel 2 (`ch_bc_y`)**: Vertical support constraint mask $U_y = 0$ in $[0.0, 1.0]$.
- **Channel 3 (`ch_fx`)**: Horizontal nodal point load distribution $F_x \in [-1.5, +1.5]$.
- **Channel 4 (`ch_fy`)**: Vertical nodal point load distribution $F_y \in [-1.5, +1.5]$.
- **Channel 5 (`ch_vf`)**: Uniform spatial field of the target volume fraction $V_f \in [0.22, 0.55]$.
- **Output (`rho_pred`)**: Optimal structural density field $\hat{\boldsymbol{\rho}} \in [0, 1]^{60 \times 120}$ satisfying $\frac{1}{N_e}\sum_e \hat{\rho}_e = V_f$.

### 1.3 Model Architecture (`TopoUNet` / `PI-UNet`) & Two-Stage Loss Functions
- **Architecture** ([`unet_model.py`](file:///c:/Users/vedan/OneDrive/Desktop/Study/topo_opto/unet_model.py)): **8,744,153 trainable parameters** comprising:
  1. `PhysicsFeatureStem` ($6 \to 12$ channels: 4 multi-scale Green's potential fields $\sigma \in \{9.0, 21.0\}$ + normalized Cartesian coordinates $\hat{x}, \hat{y}$).
  2. 4-level Encoder-Decoder `[64, 128, 256, 512]` with `ResFiLMBlock` (Squeeze-and-Excitation + Feature-wise Linear Modulation conditioned on $[V_f, 1-V_f, \|\mathbf{F}\|_2]$).
  3. `LoadPathSelfAttention` (4-head spatial self-attention at the $8 \times 16$ bottleneck).
  4. `DifferentiableVolumeProjection` (6-step Newton-Raphson bisection layer enforcing exact volume conservation $\Delta V_f \equiv 0.0000$).
- **Stage 1 Supervised Physics Composite Loss** ([`losses.py`](file:///c:/Users/vedan/OneDrive/Desktop/Study/topo_opto/losses.py), 50 Epochs):
  $$\mathcal{L}_{\text{Stage1}} = 1.0\,\mathcal{L}_{\text{BCE}}(W_{\text{mech}}) + 0.5\,\mathcal{L}_{\text{Dice+Eroded}} + 0.5\,\|\hat{\boldsymbol{\rho}}^3 - (\boldsymbol{\rho}^*)^3\|_{1,W} + 0.2\,\mathcal{L}_{\text{Sobel}} + 10.0\,\mathcal{L}_{V_f} + \beta(t)\,\mathcal{L}_{\text{bin}}$$
- **Stage 2 SIMP-Judge RL Fine-Tuning Loss** ([`losses_rl_ver.py`](file:///c:/Users/vedan/OneDrive/Desktop/Study/topo_opto/losses_rl_ver.py), 6 Epochs):
  Upgrades $W_{\text{mech}}$ with a $3.5\times$ **White Top-Hat Thin-Strut Skeleton Detector** (`clamp(target - open_5x5(target), 0, 1)`) and couples the policy network to a parallel 8-worker **SIMP-Judge FEA Environment** returning:
  1. Exact Sigmund-filtered self-adjoint compliance sensitivity $\frac{\partial (C/C^*)}{\partial \hat{\rho}_e}$ ($w_{\text{FEA}} = 0.35$).
  2. Advantage-weighted 1-step Optimality Criteria teacher distillation $\hat{\boldsymbol{\rho}}_{\text{judge}} = \text{OC}_1(\hat{\boldsymbol{\rho}})$ ($w_{\text{OC}} = 0.50$), where $R_i = \exp(-0.75\max(0, C_i/C_i^* - 1))$ and $A_i = 1 + 2.5(1 - R_i)$.
  3. PPO-style frozen reference policy anchor ($w_{\text{ref}} = 0.20$).

![Combined Two-Stage Training Curves](C:/Users/vedan/.gemini/antigravity/brain/0da37506-2126-4381-97da-7e6d2c039193/paper_fig2_training_curves_combined.png)

---

## 2. Ablation Study & Actual Contribution of RL on $N=100$ Unseen Test Cases (Excel Sheet 2)

To isolate the **actual contribution of RL** versus **conventional post-processing** and **physics-aware OC refinement**, all 8 methods were evaluated under identical mesh ($120 \times 60$ $Q_4$) and FEA settings across $N=100$ unseen held-out test cases:

| Method | FEA Calls | Stable $C/C^*$ (Mean $\pm$ SD) | Raw $C/C^*$ (Mean $\pm$ SD) | $C/C^*$ Median | $C/C^*$ 95th-% (Worst) | Dice (Mean $\pm$ SD) | Yield FoS (Mean $\pm$ SD) | Buckling $\lambda_1$ (Mean $\pm$ SD) | **All Constraints Pass (%)** | GPU Time (ms) | Post / OC Time (ms) | **Total Time (ms)** | **Speedup vs SIMP** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **M0: SIMP (80 iter)** | 80 | $1.00 \pm 0.00$ | $1.00 \pm 0.00$ | $1.00\times$ | $1.00\times$ | $1.000 \pm 0.000$ | $13.84 \pm 6.56$ | $56.79 \pm 68.80$ | **100.0%** | $0.0$ | $0.0$ | $22,508.1$ | $1.0\times$ |
| **M1: Base U-Net (Naive)** | 0 | $1.26 \pm 0.37$ | $1.28\times 10^6 \pm 5.65\times 10^6$ | $1.47\times$ | $6.47\times 10^6$ | $0.807 \pm 0.110$ | $10.21 \pm 7.56$ | $53.08 \pm 72.03$ | **11.0%** | $25.68$ | $0.10$ | **$25.78$** | **$873.1\times$** |
| **M2: Base U-Net (VolQuant)** | 0 | $1.34 \pm 0.42$ | $3.27\times 10^6 \pm 9.55\times 10^6$ | $2.14\times$ | $1.93\times 10^7$ | $0.804 \pm 0.112$ | $8.99 \pm 6.92$ | $45.36 \pm 70.86$ | **55.0%** | $25.68$ | $0.99$ | **$26.67$** | **$844.1\times$** |
| **M3: Base U-Net + ConvPost** | 0 | $1.34 \pm 0.42$ | $3.27\times 10^6 \pm 9.55\times 10^6$ | $2.14\times$ | $1.93\times 10^7$ | $0.804 \pm 0.112$ | $8.98 \pm 6.92$ | $45.36 \pm 70.86$ | **55.0%** | $25.68$ | $2.06$ | **$27.74$** | **$811.5\times$** |
| **M4: RL U-Net Pure (0 FEA)** | 0 | $1.36 \pm 0.44$ | **$2.60\times 10^6 \pm 9.48\times 10^6$** | **$1.86\times$** | **$1.44\times 10^7$** | $0.803 \pm 0.111$ | $8.99 \pm 7.00$ | $42.45 \pm 65.91$ | **57.0%** | $25.81$ | $2.20$ | **$28.01$** | **$803.6\times$** |
| **M5: Base U-Net + OC5** | 5 | $1.07 \pm 0.15$ | $18.32 \pm 171.33$ | $1.024\times$ | $1.368\times$ | $0.836 \pm 0.109$ | $12.89 \pm 6.72$ | $57.85 \pm 69.35$ | **98.0%** | $25.68$ | $4,211.42$ | $4,237.10$ | $5.3\times$ |
| **M6: RL U-Net + OC2 (Ours)** | 2 | $1.16 \pm 0.29$ | $1.20\times 10^4 \pm 1.19\times 10^5$ | $1.054\times$ | $12.81\times$ | $0.828 \pm 0.113$ | $11.46 \pm 7.23$ | $50.85 \pm 65.00$ | **86.0%** | $25.81$ | $2,358.86$ | **$2,384.67$** | **$9.4\times$** |
| **M7: RL U-Net + OC5 (Ours)** | 5 | $1.09 \pm 0.21$ | **$18.09 \pm 167.90$** | **$1.020\times$** | **$1.349\times$** | **$0.841 \pm 0.112$** | $12.83 \pm 6.74$ | $55.65 \pm 67.72$ | **97.0%** | $25.81$ | $4,145.51$ | **$4,171.32$** | **$5.4\times$** |

### Sub-Constraint Satisfaction Breakdown ($N=100$ Unseen Test Cases)
| Method | Connectivity (%) | Stiffness $C/C^* \le 2.5$ (%) | Yield Stress Safe (%) | Buckling $\lambda_1 \ge 1.0$ (%) | Volume $|\Delta V_f| \le 0.02$ (%) | **Overall All-Constraints Pass (%)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **M0: SIMP (80 iter)** | $100.0\%$ | $100.0\%$ | $100.0\%$ | $100.0\%$ | $100.0\%$ | **$100.0\%$** |
| **M1: Base U-Net (Naive)** | $99.0\%$ | $66.0\%$ | $77.0\%$ | $80.0\%$ | $28.0\%$ | **$11.0\%$** |
| **M2: Base U-Net (VolQuant)** | $96.0\%$ | $56.0\%$ | $70.0\%$ | $71.0\%$ | $100.0\%$ | **$55.0\%$** |
| **M3: Base U-Net + ConvPost** | $96.0\%$ | $56.0\%$ | $70.0\%$ | $71.0\%$ | $100.0\%$ | **$55.0\%$** |
| **M4: RL U-Net Pure (0 FEA)** | **$98.0\%$** | **$58.0\%$** | $70.0\%$ | **$74.0\%$** | $100.0\%$ | **$57.0\%$** |
| **M5: Base U-Net + OC5** | $100.0\%$ | $98.0\%$ | $98.0\%$ | $99.0\%$ | $100.0\%$ | **$98.0\%$** |
| **M6: RL U-Net + OC2 (Ours)** | $99.0\%$ | $87.0\%$ | $88.0\%$ | $91.0\%$ | $100.0\%$ | **$86.0\%$** |
| **M7: RL U-Net + OC5 (Ours)** | **$100.0\%$** | **$98.0\%$** | **$98.0\%$** | **$97.0\%$** | **$100.0\%$** | **$97.0\%$** |

![100-Sample Unseen Ablation Study](C:/Users/vedan/.gemini/antigravity/brain/0da37506-2126-4381-97da-7e6d2c039193/paper_fig1_ablation_comparison.png)

---

## 3. Systematic Parametric Variations on 24 Unseen Cases (Excel Sheets 3, 4 & 5)

Across all **24 brand-new unseen parametric variation cases** (Suite 1: 6 Loading conditions, Suite 2: 6 Support positions, Suite 3: 6 Load angles $\theta \in [-115^\circ, -30^\circ]$, Suite 4: 6 Target volume fractions $V_f \in [0.25, 0.50]$):

| Variation Suite | Method | FEA Calls | $C/C^*$ (Mean $\pm$ SD) | $C/C^*$ Median | $C/C^*$ Worst (Max) | Dice (Mean $\pm$ SD) | Yield FoS (Mean $\pm$ SD) | Buckling $\lambda_1$ (Mean $\pm$ SD) | **All Constraints Pass (%)** | Total Time (ms) | Speedup vs SIMP |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **All 24 Unseen Cases (Overall)** | **SIMP (80 iter)** | 80 | $1.00 \pm 0.00$ | $1.00\times$ | $1.00\times$ | $1.000 \pm 0.000$ | $8.07 \pm 3.11$ | $16.22 \pm 12.34$ | **100.0%** | $27,189.9$ | $1.0\times$ |
| | **Base U-Net (Naive)** | 0 | $28.49 \pm 30.93$ | $6.71\times$ | $1.96\times 10^7$ | $0.725 \pm 0.080$ | $2.54 \pm 3.07$ | $4.30 \pm 6.90$ | **4.2%** | $83.7$ | $324.9\times$ |
| | **Base U-Net + ConvPost** | 0 | $30.28 \pm 26.73$ | $28.31\times$ | $1.98\times 10^7$ | $0.720 \pm 0.084$ | $2.10 \pm 2.98$ | $2.21 \pm 4.27$ | **8.3%** | $84.7$ | $321.1\times$ |
| | **RL U-Net Pure (0 FEA)** | 0 | $33.25 \pm 29.20$ | $36.35\times$ | $1.99\times 10^7$ | $0.728 \pm 0.082$ | $2.01 \pm 3.01$ | $2.15 \pm 4.13$ | **8.3%** | $55.3$ | $491.8\times$ |
| | **RL U-Net + OC2 (2 FEA)** | 2 | $9.36 \pm 11.72$ | $3.65\times$ | $51.36\times$ | $0.743 \pm 0.089$ | $3.32 \pm 3.88$ | $7.27 \pm 9.53$ | **29.2%** | $1,397.5$ | $19.5\times$ |
| | **RL U-Net + OC5 (5 FEA)** | 5 | **$1.62 \pm 1.19$** | **$1.16\times$** | **$5.32\times$** | **$0.749 \pm 0.089$** | **$6.11 \pm 3.69$** | **$16.15 \pm 12.28$** | **87.5%** | **$2,357.5$** | **$11.5\times$** |
| **Suite 1: Loading Variations (N=6)** | **Base U-Net + ConvPost** | 0 | $11.03 \pm 10.28$ | $7.31\times$ | $1,048.7\times$ | $0.688 \pm 0.104$ | $2.94 \pm 4.42$ | $4.04 \pm 5.51$ | **16.7%** | $166.2$ | $170.1\times$ |
| | **RL U-Net + OC5 (5 FEA)** | 5 | **$1.20 \pm 0.11$** | **$1.23\times$** | **$1.34\times$** | **$0.692 \pm 0.129$** | **$7.25 \pm 4.92$** | **$17.44 \pm 9.48$** | **100.0%** | **$2,367.4$** | **$11.9\times$** |
| **Suite 2: Support Positions (N=6)** | **Base U-Net + ConvPost** | 0 | $17.12 \pm 17.76$ | $7.24\times$ | $50.97\times$ | $0.703 \pm 0.106$ | $2.90 \pm 2.45$ | $4.06 \pm 5.31$ | **16.7%** | $55.4$ | $458.0\times$ |
| | **RL U-Net + OC5 (5 FEA)** | 5 | **$1.77 \pm 1.43$** | **$1.14\times$** | **$4.97\times$** | **$0.761 \pm 0.072$** | **$7.52 \pm 4.17$** | **$22.39 \pm 12.79$** | **83.3%** | **$2,311.2$** | **$11.0\times$** |
| **Suite 3: Load Angles $\theta$ (N=6)** | **Base U-Net + ConvPost** | 0 | $49.90 \pm 30.61$ | $67.84\times$ | $1.98\times 10^7$ | $0.752 \pm 0.023$ | $2.05 \pm 1.98$ | $0.54 \pm 1.09$ | **0.0%** | $55.8$ | $483.1\times$ |
| | **RL U-Net + OC5 (5 FEA)** | 5 | **$1.26 \pm 0.32$** | **$1.11\times$** | **$1.96\times$** | **$0.764 \pm 0.056$** | **$5.10 \pm 1.38$** | **$12.56 \pm 10.66$** | **100.0%** | **$2,308.5$** | **$11.7\times$** |
| **Suite 4: Target $V_f$ Sweep (N=6)** | **Base U-Net + ConvPost** | 0 | $54.56 \pm 15.73$ | $52.24\times$ | $149.85\times$ | $0.735 \pm 0.044$ | $0.50 \pm 0.18$ | $0.19 \pm 0.15$ | **0.0%** | $61.2$ | $460.2\times$ |
| | **RL U-Net + OC5 (5 FEA)** | 5 | **$2.22 \pm 1.68$** | **$1.15\times$** | **$5.32\times$** | **$0.779 \pm 0.027$** | **$4.57 \pm 2.46$** | **$12.19 \pm 13.06$** | **66.7% (100% for $V_f \ge 0.35$)** | **$2,442.8$** | **$11.5\times$** |

````carousel
![Parametric Sweeps Across 24 Unseen Cases](C:/Users/vedan/.gemini/antigravity/brain/0da37506-2126-4381-97da-7e6d2c039193/paper_fig3_parametric_sweeps.png)
<!-- slide -->
![Visual Gallery of Unseen Parametric Variations](C:/Users/vedan/.gemini/antigravity/brain/0da37506-2126-4381-97da-7e6d2c039193/paper_fig4_parametric_gallery.png)
````

---

## 4. Mathematical & Physical Cross-Check Verification Audit

During the cross-check of the evaluation scripts and FEA solver pipeline, **4 subtle evaluation bugs** were identified, mathematically diagnosed, and fixed before generating the final tables above:

1. **Unused Support Anchor Pad in Active-Submesh Buckling Solver** ([`losses.py`](file:///c:/Users/vedan/OneDrive/Desktop/Study/topo_opto/losses.py)):
   - *Diagnosis*: On multi-support Poisson dataset samples (`272`, `1994`, `2983`), stamping $3\times 3$ anchor pads on all supports created an isolated 8-pixel island on an unused secondary roller support. Because `anc_4` kept all 4-connected components touching any support, and a single roller support only constrains $U_y = 0$, that 8-pixel island had an unconstrained horizontal rigid-body mode ($U_x$), causing `solve_inplane_buckling` to return $\lambda_1 = 0.0$ on completely stable structures ($C/C^* = 1.02\times$).
   - *Fix*: Filtered `bin_pred_anchored` and `bin_simp_anc` to `active_4 = anc_4.intersection(load_4)` so only load-carrying structural components connecting both supports and loads are passed to the eigensolver.
2. **Hardcoded `c_pred < 500.0` Cutoff Failing High-Compliance Ground-Truth SIMP Cases** ([`losses.py`](file:///c:/Users/vedan/OneDrive/Desktop/Study/topo_opto/losses.py)):
   - *Diagnosis*: Three unseen test cases (`181`, `207`, `2469`) had natural SIMP compliance $C^* > 500$ due to long cantilevers or low volume fractions, causing `M0_SIMP_80` itself to score $97.0\%$ instead of $100.0\%$.
   - *Fix*: Changed the absolute compliance guard to `c_pred < max(500.0, max_compliance_ratio * c_target)` when ground-truth SIMP compliance $C^*$ is available, restoring `M0_SIMP_80` to **100.0% across all constraints**.
3. **Missing `simp_density` Reference in 24-Case Parametric Evaluator** ([`run_paper_parametric_variations.py`](file:///c:/Users/vedan/OneDrive/Desktop/Study/topo_opto/run_paper_parametric_variations.py)):
   - *Diagnosis*: `evaluate_pred_topology` previously passed `simp_density=None` to `check_structural_stability`, triggering the fallback `c_pred < 250.0` threshold instead of relative compliance ratio $C/C^* \le 2.5$.
   - *Fix*: Passed `simp_density=simp_density, c_target_cached=c_star, res_simp_cached=res_simp_cached` so all 24 parametric cases use the exact same relative stiffness and stress/buckling tolerances as the 100-sample evaluation.
4. **Identical 0-FEA Post-Processor & C-Contiguous Top-$K$ Volume Thresholding** ([`losses.py`](file:///c:/Users/vedan/OneDrive/Desktop/Study/topo_opto/losses.py)):
   - *Diagnosis*: Standardized `M3_Base_UNet_ConvPost` and `M4_RL_UNet_Pure_0FEA` to use the exact same 0-FEA post-processor (`physics_aware_binarize(..., polish_steps=0)`), and replaced `np.quantile` thresholding with C-contiguous top-$K$ element selection (`np.argpartition` with continuous probability tie-breaking) to eliminate volume drift on flat density plateaus ($100.0\%$ volume constraint satisfaction across all methods `M2`–`M7`).
