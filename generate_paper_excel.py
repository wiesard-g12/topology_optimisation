"""
generate_paper_excel.py - Generates the Master Publication Excel Workbook
(Paper_Results_Master_Tables.xlsx) and CSV tables from the verified evaluation JSON reports.

Sheets included in Paper_Results_Master_Tables.xlsx:
  1. 1_Setup_Dataset_Arch_Losses   : Dataset, Unseen Split Audit, 6-Ch Input/Output, Architecture, Loss Functions, FEA Settings
  2. 2_Ablation_100_Unseen_Test    : 8-Method Ablation on N=100 Unseen Test Cases (Mean, SD, Median, Worst-Case, Constraints %, Timing & FEA Calls)
  3. 3_Parametric_Suites_Summary   : Overall & Per-Suite (Loads, Supports, Angles, Vf) Statistical Comparison across 24 Unseen Cases
  4. 4_Parametric_24_Case_By_Case  : Detailed Case-by-Case & Method-by-Method Table (24 Cases x 6 Methods = 144 Rows)
  5. 5_Wide_24_Cases_Comparison    : Side-by-Side Wide Matrix of All 24 Parametric Cases for Direct Manuscript Copy-Paste
  6. 6_Training_History_Curves     : Epoch-by-Epoch Training & Validation Metrics (Stage 1: 50 Epochs + Stage 2 RL: 6 Epochs)
  7. 7_Unseen_100_Per_Sample_Raw   : Full 100-Sample x 8-Method (800 Rows) Per-Sample Verification Log
"""

import json
import os
import numpy as np
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

from run_paper_parametric_variations import plot_paper_fig3_parametric_sweeps


def style_worksheet(ws, title_text, subtitle_text, header_row_idx):
    # Fonts
    title_font = Font(name="Calibri", size=14, bold=True, color="FFFFFF")
    sub_font = Font(name="Calibri", size=10, italic=True, color="1F4E79")
    header_font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    bold_font = Font(name="Calibri", size=10, bold=True, color="000000")
    regular_font = Font(name="Calibri", size=10, bold=False, color="000000")

    # Fills
    title_fill = PatternFill(start_color="1F4E79", end_color="1F4E79", fill_type="solid")
    sub_fill = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
    header_fill = PatternFill(start_color="2F5597", end_color="2F5597", fill_type="solid")
    zebra_fill = PatternFill(start_color="F2F4F8", end_color="F2F4F8", fill_type="solid")
    highlight_fill = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")

    # Borders
    thin_side = Side(border_style="thin", color="BFBFBF")
    med_bottom = Side(border_style="medium", color="1F4E79")
    data_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)
    header_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=med_bottom)

    max_col = ws.max_column
    max_row = ws.max_row

    # Merge and style Title & Subtitle
    if max_col > 1:
        ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=max_col)
        ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=max_col)

    ws.cell(row=1, column=1, value=title_text)
    ws.cell(row=1, column=1).font = title_font
    ws.cell(row=1, column=1).fill = title_fill
    ws.cell(row=1, column=1).alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws.row_dimensions[1].height = 28

    ws.cell(row=2, column=1, value=subtitle_text)
    ws.cell(row=2, column=1).font = sub_font
    ws.cell(row=2, column=1).fill = sub_fill
    ws.cell(row=2, column=1).alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws.row_dimensions[2].height = 20

    # Style Header Row
    ws.row_dimensions[header_row_idx].height = 28
    for c in range(1, max_col + 1):
        cell = ws.cell(row=header_row_idx, column=c)
        cell.font = header_font
        cell.fill = header_fill
        cell.border = header_border
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    # Style Data Rows
    for r in range(header_row_idx + 1, max_row + 1):
        ws.row_dimensions[r].height = 20
        first_val = str(ws.cell(row=r, column=1).value or "")
        second_val = str(ws.cell(row=r, column=2).value or "")
        is_rl_highlight = ("RL_UNet_OC5" in first_val or "M7_RL_UNet_OC5" in first_val or
                           "RL_UNet_OC5" in second_val or "M6_RL_UNet_OC2" in first_val or
                           "Proposed" in first_val or "Proposed" in second_val)
        is_section = first_val.startswith("===") or first_val.startswith(">>>")

        for c in range(1, max_col + 1):
            cell = ws.cell(row=r, column=c)
            cell.border = data_border
            if is_section:
                cell.font = Font(name="Calibri", size=10, bold=True, color="1F4E79")
                cell.fill = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
            elif is_rl_highlight:
                cell.font = bold_font
                cell.fill = highlight_fill
            else:
                cell.font = bold_font if c == 1 else regular_font
                if (r - header_row_idx) % 2 == 0:
                    cell.fill = zebra_fill

            if isinstance(cell.value, (int, float)):
                cell.alignment = Alignment(horizontal="right", vertical="center")
            elif c <= 2:
                cell.alignment = Alignment(horizontal="left", vertical="center")
            else:
                cell.alignment = Alignment(horizontal="center", vertical="center")

    # Auto-fit column widths
    for c in range(1, max_col + 1):
        col_letter = get_column_letter(c)
        max_len = 0
        for r in range(header_row_idx, min(max_row + 1, header_row_idx + 120)):
            val = ws.cell(row=r, column=c).value
            if val is not None:
                s = f"{val:.4f}" if isinstance(val, float) else str(val)
                for line in s.split("\n"):
                    max_len = max(max_len, len(line))
        ws.column_dimensions[col_letter].width = max(12, min(max_len + 4, 44))

    ws.freeze_panes = f"A{header_row_idx + 1}"


def compute_bounded_ratio_stats(per_sample_records, method_key, cap=50.0):
    """Computes Mean and SD of Compliance Ratio both on stable cases and bounded at cap=50x (excluding singular mechanism blowups >1e4)."""
    ratios = [r[method_key]["fea_ratio"] for r in per_sample_records]
    bounded = [min(float(x), cap) for x in ratios]
    non_singular = [float(x) for x in ratios if float(x) <= 100.0]
    return {
        "bounded_mean": float(np.mean(bounded)),
        "bounded_sd": float(np.std(bounded)),
        "nonsing_mean": float(np.mean(non_singular)) if non_singular else float("nan"),
        "nonsing_sd": float(np.std(non_singular)) if non_singular else float("nan")
    }


def main():
    with open("checkpoints/paper_ablation_100_report.json", "r") as f:
        ablation = json.load(f)
    with open("checkpoints/paper_parametric_24_report.json", "r") as f:
        parametric = json.load(f)
    with open("checkpoints/training_history.json", "r") as f:
        hist_s1 = json.load(f)
    with open("checkpoints/training_history_rl.json", "r") as f:
        hist_s2 = json.load(f)

    # Re-render Figure 3 with log scale and OC-2 included
    plot_paper_fig3_parametric_sweeps(parametric["per_case_records"], "images/paper_fig3_parametric_sweeps.png")

    wb = openpyxl.Workbook()
    # Remove default sheet later
    default_ws = wb.active

    # =========================================================================
    # SHEET 1: EXPERIMENTAL SETUP, DATASET, SPLIT AUDIT, ARCHITECTURE & LOSSES
    # =========================================================================
    ws1 = wb.create_sheet(title="1_Setup_Dataset_Arch_Losses")
    ws1.append(["Title Placeholder"])
    ws1.append(["Subtitle Placeholder"])
    ws1.append(["Category / Component", "Parameter / Module Name", "Specification / Value", "Physical & Mathematical Formulation / Notes"])

    setup_rows = [
        ["=== 1. SIMP DATASET & FEA MESH SETTINGS ===", "", "", ""],
        ["Ground-Truth Dataset", "Dataset Archive", "topo_dataset_3000.npz (3,000 samples)", "Generated via parallel 12-core SIMP solver (80 OC iterations/sample)"],
        ["Out-of-Dataset Parametric Suite", "Unseen Parametric Variations", "24 new engineering cases (4 suites x 6)", "Solved from scratch with 80-iter SIMP; 0% overlap with 3,000-sample dataset"],
        ["Finite Element Mesh", "Continuum Discretization", "120 x 60 Bilinear Q4 Elements", "7,200 elements, 7,381 nodes, 14,762 global degrees of freedom (DOFs)"],
        ["Material Law (SIMP)", "Interpolation & Penalization", "E0 = 1.0, Emin = 1e-9, nu = 0.3, p = 3.0", "E(rho_e) = Emin + rho_e^p * (E0 - Emin)"],
        ["Mesh Independency Filter", "Conical Sensitivity Filter", "Filter Radius r_min = 1.5 elements", "Sigmund conical convolution preventing checkerboard & mesh dependency"],
        ["Physical Structural Audit", "Reference Material & Force", "A36 Steel (E = 200 GPa, sigma_y = 250 MPa), F = 1500 N", "Consistent across all methods for Von Mises yield (FoS >= 1.0) & Euler buckling (lambda_1 >= 1.0)"],

        ["=== 2. DATA SPLIT & UNSEEN INDEPENDENCE AUDIT ===", "", "", ""],
        ["Train / Val / Test Split", "Training Set (85%)", "2,550 samples (torch.random_split, seed=42)", "Used for gradient updates in Stage 1 (Supervised) and Stage 2 (RL)"],
        ["Train / Val / Test Split", "Held-Out Unseen Pool (15%)", "450 samples (never seen in gradient updates)", "Strictly held out during both Stage 1 and Stage 2 training"],
        ["Unseen Test Benchmark 1", "Random Unseen Test Set", "N = 100 samples from 450 held-out pool", "0/100 index overlap with training set; Min L2 input distance to train = 0.0663 > 0"],
        ["Unseen Test Benchmark 2", "Systematic Parametric Suite", "N = 24 newly synthesized variation cases", "0/24 exact matches in topo_dataset_3000.npz; Min max-channel distance = 0.1883 > 0"],
        ["Volume Fraction Distribution", "Target Vf Range", "Vf in [0.220, 0.550] (Mean = 0.417 +/- 0.073)", "Parametric Suite 4 specifically sweeps Vf in {0.25, 0.30, 0.35, 0.40, 0.45, 0.50}"],

        ["=== 3. INPUT & OUTPUT TENSOR REPRESENTATIONS ===", "", "", ""],
        ["Input Channel 0", "ch_domain (60 x 120)", "Binary {0.0, 1.0}", "Active solid design domain mask (1.0 = optimizable continuum)"],
        ["Input Channel 1", "ch_bc_x (60 x 120)", "Continuous [0.0, 1.0]", "Horizontal support constraint mask (Ux = 0 fixed/pin fixtures, nodal 0.25 distribution)"],
        ["Input Channel 2", "ch_bc_y (60 x 120)", "Continuous [0.0, 1.0]", "Vertical support constraint mask (Uy = 0 pin/roller fixtures, nodal 0.25 distribution)"],
        ["Input Channel 3", "ch_fx (60 x 120)", "Continuous [-1.5, +1.5]", "Horizontal applied nodal force component Fx distributed to incident Q4 elements"],
        ["Input Channel 4", "ch_fy (60 x 120)", "Continuous [-1.5, +1.5]", "Vertical applied nodal force component Fy distributed to incident Q4 elements"],
        ["Input Channel 5", "ch_vf (60 x 120)", "Uniform scalar field [0.22, 0.55]", "Target volume fraction constraint Vf broadcast across the 60 x 120 domain"],
        ["Output Tensor", "rho_pred (1 x 60 x 120)", "Continuous [0.0, 1.0] -> Binary {0, 1}", "Predicted element density field; exactly satisfies mean(rho_pred) = Vf"],

        ["=== 4. MODEL ARCHITECTURE (TopoUNet / PI-UNet) ===", "", "", ""],
        ["Total Model Capacity", "Trainable Parameters", "8,744,153 parameters (8.74M)", "FP16 mixed-precision compatible; ~35 MB checkpoint size"],
        ["Physics Feature Stem", "PhysicsFeatureStem (6 -> 12 Ch)", "4 Multi-Scale Green's Potentials + (x, y) coords", "Gaussian/Green kernels sigma in {9.0, 21.0} on supports & loads + Cartesian grids"],
        ["Conditioning Blocks", "ResFiLMBlock + SE Attention", "Encoder/Decoder [64, 128, 256, 512] channels", "Feature-wise Linear Modulation conditioned on [Vf, 1 - Vf, ||F||_2] + Squeeze-Excitation"],
        ["Bottleneck Attention", "LoadPathSelfAttention (8 x 16)", "4-Head Multi-Head Spatial Self-Attention", "Captures long-range global load paths between distant supports and applied loads"],
        ["Output Volume Layer", "DifferentiableVolumeProjection", "6-Step Newton-Raphson Logit Projection", "Enforces exact volume conservation (1/N_e sum rho_e = Vf) to machine precision"],

        ["=== 5. LOSS FUNCTIONS & TWO-STAGE TRAINING PROTOCOL ===", "", "", ""],
        ["Stage 1: Supervised Pre-Training", "Training Configuration", "50 Epochs, Batch Size 32, AdamW (lr = 1e-3)", "Cosine annealing to 1e-5; Best Val Dice = 0.8250, Val MSE = 0.0887 (~15.5 min on RTX 3050)"],
        ["Stage 1 Loss Term 1", "Mechanics-Weighted BCE (w=1.0)", "W_mech = 1 + 2*Anchors + 1.5*e_norm + 0.5*rho*", "Prioritizes high strain-energy load-bearing paths and fixture anchor zones"],
        ["Stage 1 Loss Term 2", "SIMP Cubic Stiffness Loss (w=0.5)", "L_stiff = mean(W_mech * |rho_pred^3 - (rho*)^3|)", "Penalizes cubic SIMP stiffness discrepancy directly"],
        ["Stage 1 Loss Term 3", "Multi-Scale Eroded Dice (w=0.5)", "0.5 * Dice(rho, rho*) + 0.5 * Dice(erode3(rho), erode3(rho*))", "Preserves slender truss bars against morphological erosion"],
        ["Stage 1 Loss Term 4", "Sobel Edge + Volume + Binarization", "w_edge=0.2, alpha_vf=10.0, beta_bin=0.01", "Sharpens bar boundaries and penalizes gray intermediate densities 4*rho*(1-rho)"],
        ["Stage 2: SIMP-Judge RL Fine-Tuning", "Training Configuration", "6 Epochs warm-started from Stage 1, lr = 1.5e-4", "8-worker parallel CPU SuperLU FEA Judge + GPU AMP policy update"],
        ["Stage 2 RL Term 1", "Self-Adjoint FEA Sensitivity (w=0.35)", "dC/d_rho_e = -p*(E0-Emin)*rho_e^(p-1)*(u_e^T K0 u_e)", "Exact Sigmund-filtered analytical compliance gradient scaled by RL advantage A_i"],
        ["Stage 2 RL Term 2", "Online 1-Step OC Teacher (w=0.50)", "L_oc = mean(A_i * W_mech * |rho_pred - OC_1(rho_pred)|)", "Distills 1-step Optimality Criteria trajectory updates weighted by advantage A_i"],
        ["Stage 2 RL Term 3", "Thin-Strut White Top-Hat Weight (w=3.5)", "thin_mask = clamp(rho* - open_5x5(rho*), 0, 1)", "Upweights 2-4 pixel internal web struts by 3.5x to prevent missing internal bars"],
        ["Stage 2 RL Term 4", "Reward, Advantage & PPO Anchor", "R_i = exp(-0.75*max(0, C/C* - 1)), A_i = 1 + 2.5*(1 - R_i)", "Focuses policy updates on high-compliance cases while anchoring to frozen reference policy (w=0.20)"]
    ]
    for row in setup_rows:
        ws1.append(row)
    style_worksheet(
        ws1,
        "Table 1: Experimental Setup, Dataset Independence Audit, Tensor Representations, TopoUNet Architecture & Loss Functions",
        "Consistent 120x60 Q4 Continuum Mesh (14,762 DOFs) | 3,000 SIMP Samples + 24 Unseen Parametric Variations | Verified 0% Training Data Leakage",
        header_row_idx=3
    )

    # =========================================================================
    # SHEET 2: 8-METHOD ABLATION ON N=100 UNSEEN TEST SAMPLES
    # =========================================================================
    ws2 = wb.create_sheet(title="2_Ablation_100_Unseen_Test")
    ws2.append(["Title Placeholder"])
    ws2.append(["Subtitle Placeholder"])
    headers_s2 = [
        "Method ID",
        "Method Description",
        "FEA Calls / Design",
        "Stable C/C* Mean",
        "Stable C/C* SD",
        "Bounded C/C* Mean (<=50x)",
        "Bounded C/C* SD (<=50x)",
        "C/C* Median (All 100)",
        "C/C* 95th-% (Worst-Case)",
        "Dice Score Mean",
        "Dice Score SD",
        "Dice Worst-Case (Min)",
        "Yield FoS Mean",
        "Yield FoS SD",
        "Yield FoS Worst (Min)",
        "Buckling lambda_1 Mean",
        "Buckling lambda_1 SD",
        "Volume Error Mean",
        "Connectivity Pass (%)",
        "Stiffness Pass C/C*<=2.5 (%)",
        "Yield Safe FoS>=1 (%)",
        "Buckling Safe lam1>=1 (%)",
        "Volume Exact |dVf|<=0.02 (%)",
        "Physics Stability Pass (%)",
        "OVERALL ALL-CONSTRAINTS PASS (%)",
        "GPU Inference Time (ms)",
        "Post-Proc / OC Time (ms)",
        "Total Time per Case (ms)",
        "Speedup vs 80-Iter SIMP (x)"
    ]
    ws2.append(headers_s2)

    method_labels_ablation = [
        ("M0_SIMP_80", "0. Classical SIMP Solver (80 FEA Iterations Ground Truth)"),
        ("M1_Base_UNet_Naive", "1. Baseline U-Net (Naive Threshold rho >= 0.35, 0 FEA)"),
        ("M2_Base_UNet_VolQuantile", "2. Baseline U-Net (Exact Volume-Quantile Threshold, 0 FEA)"),
        ("M3_Base_UNet_ConvPost", "3. Baseline U-Net + Conventional Morphological Post-Proc (0 FEA)"),
        ("M4_RL_UNet_Pure_0FEA", "4. RL-Refined U-Net + Conventional Post-Proc (Pure Neural, 0 FEA)"),
        ("M5_Base_UNet_OC5", "5. Baseline U-Net + 5-Step OC Physics Refinement (5 FEA)"),
        ("M6_RL_UNet_OC2", "6. Proposed RL-Refined U-Net + Fast 2-Step OC Refinement (2 FEA)"),
        ("M7_RL_UNet_OC5", "7. Proposed RL-Refined U-Net + Full 5-Step OC Refinement (5 FEA)")
    ]

    for m_key, m_desc in method_labels_ablation:
        ms = ablation["method_summaries"][m_key]
        b_stats = compute_bounded_ratio_stats(ablation["per_sample_records"], m_key, cap=50.0)
        cr = ms["compliance_ratio"]
        dc = ms["dice_score"]
        yf = ms["yield_fos"]
        bk = ms["buckling_lambda_1"]
        ve = ms["volume_error"]
        pr = ms["pass_rates_pct"]
        tm = ms["timing_breakdown"]

        row = [
            m_key,
            m_desc,
            int(ms["fea_calls_per_design"]),
            round(cr["stable_mean"], 4),
            round(cr["stable_std"], 4),
            round(b_stats["bounded_mean"], 4),
            round(b_stats["bounded_sd"], 4),
            round(cr["median"], 4),
            round(min(cr["p95"], 999.0), 4),
            round(dc["mean"], 4),
            round(dc["std"], 4),
            round(dc["min"], 4),
            round(yf["mean"], 2),
            round(yf["std"], 2),
            round(yf["min"], 3),
            round(bk["mean"], 2),
            round(bk["std"], 2),
            round(ve["mean"], 5),
            round(pr["connectivity"], 1),
            round(pr["stiffness_ratio_le_2_5"], 1),
            round(pr["yield_stress_safe"], 1),
            round(pr["buckling_stable"], 1),
            round(pr["volume_constraint_le_0_02"], 1),
            round(pr["physics_stability_stable"], 1),
            round(pr["overall_all_constraints_satisfied"], 1),
            round(tm["gpu_forward_ms_mean"], 2),
            round(tm["postproc_or_oc_ms_mean"], 2),
            round(tm["total_inference_ms_mean"], 2),
            round(tm["speedup_vs_simp"], 1)
        ]
        ws2.append(row)

    style_worksheet(
        ws2,
        "Table 2: Ablation Study & Actual Contribution of RL on N = 100 Unseen Held-Out Test Cases (Identical 120x60 Q4 Mesh & FEA Settings)",
        "Compares Classical SIMP (80 FEA), Baseline U-Net (Naive & VolQuantile), Baseline U-Net + Conventional Post-Processing (0 FEA), Pure RL U-Net (0 FEA), and OC-Refined Models (2 & 5 FEA)",
        header_row_idx=3
    )

    # =========================================================================
    # SHEET 3: PARAMETRIC VARIATION SUITES SUMMARY (24 UNSEEN CASES ACROSS 4 AXES)
    # =========================================================================
    ws3 = wb.create_sheet(title="3_Parametric_Suites_Summary")
    ws3.append(["Title Placeholder"])
    ws3.append(["Subtitle Placeholder"])
    headers_s3 = [
        "Variation Suite",
        "Method Name",
        "FEA Calls",
        "Cases (N)",
        "C/C* Mean (Finite <=100x)",
        "C/C* SD (Finite <=100x)",
        "C/C* Median",
        "C/C* Worst-Case (Max)",
        "Dice Mean",
        "Dice SD",
        "Dice Worst (Min)",
        "Yield FoS Mean",
        "Yield FoS SD",
        "Yield FoS Worst (Min)",
        "Buckling lam1 Mean",
        "Buckling lam1 SD",
        "Buckling lam1 Worst (Min)",
        "Volume Err Mean",
        "Connectivity Pass (%)",
        "Stiffness Pass C/C*<=2.5 (%)",
        "Yield Pass FoS>=1 (%)",
        "Buckling Pass lam1>=1 (%)",
        "Volume Pass |dVf|<=0.02 (%)",
        "OVERALL ALL-CONSTRAINTS PASS (%)",
        "GPU Time Mean (ms)",
        "Post/OC Time Mean (ms)",
        "Total Time Mean (ms)",
        "Speedup vs SIMP (x)"
    ]
    ws3.append(headers_s3)

    fea_calls_map = {
        "SIMP_80": 80,
        "Base_UNet_Naive": 0,
        "Base_UNet_ConvPost": 0,
        "RL_UNet_Pure_0FEA": 0,
        "RL_UNet_OC2": 2,
        "RL_UNet_OC5": 5
    }
    method_Pretty = {
        "SIMP_80": "Classical SIMP (80 FEA Iters)",
        "Base_UNet_Naive": "Baseline U-Net (Naive, 0 FEA)",
        "Base_UNet_ConvPost": "Baseline U-Net + Conv Post-Proc (0 FEA)",
        "RL_UNet_Pure_0FEA": "RL-Refined U-Net (Pure Neural, 0 FEA)",
        "RL_UNet_OC2": "Proposed RL U-Net + 2-Step OC (2 FEA)",
        "RL_UNet_OC5": "Proposed RL U-Net + 5-Step OC (5 FEA)"
    }

    def append_suite_block(suite_label, summary_dict):
        ws3.append([f"=== {suite_label} ==="] + [""] * (len(headers_s3) - 1))
        simp_t = summary_dict["SIMP_80"]["latency_ms"]["total_mean"]
        for m_key in ["SIMP_80", "Base_UNet_Naive", "Base_UNet_ConvPost", "RL_UNet_Pure_0FEA", "RL_UNet_OC2", "RL_UNet_OC5"]:
            ms = summary_dict[m_key]
            fr = ms["fea_ratio"]
            dc = ms["dice"]
            fy = ms["fos_yield"]
            lm = ms["lambda_1"]
            vl = ms["volume"]
            cp = ms["constraints_pass_pct"]
            lt = ms["latency_ms"]
            tot_t = lt["total_mean"]
            speedup = simp_t / max(tot_t, 1e-6)
            worst_r = min(fr["worst_case_max"], 999.9)
            ws3.append([
                suite_label,
                method_Pretty[m_key],
                fea_calls_map[m_key],
                int(ms["num_cases"]),
                round(fr["mean"], 3),
                round(fr["sd"], 3),
                round(fr["median"], 3),
                round(worst_r, 3),
                round(dc["mean"], 4),
                round(dc["sd"], 4),
                round(dc["worst_case_min"], 4),
                round(fy["mean"], 2),
                round(fy["sd"], 2),
                round(fy["worst_case_min"], 2),
                round(lm["mean"], 2),
                round(lm["sd"], 2),
                round(lm["worst_case_min"], 3),
                round(vl["mean_abs_error"], 5),
                round(cp["connectivity_pct"], 1),
                round(cp["stiffness_pct"], 1),
                round(cp["yield_pct"], 1),
                round(cp["buckling_pct"], 1),
                round(cp["volume_pct"], 1),
                round(cp["all_constraints_pct"], 1),
                round(lt["gpu_forward_mean"], 2),
                round(lt["postprocess_mean"], 2),
                round(tot_t, 2),
                round(speedup, 1)
            ])

    append_suite_block("ALL 24 UNSEEN PARAMETRIC CASES (OVERALL)", parametric["overall_summary"])
    for s_key in ["suite_1_loads", "suite_2_supports", "suite_3_angles", "suite_4_vfs"]:
        s_obj = parametric["per_suite_summary"][s_key]
        append_suite_block(s_obj["suite_name"].upper(), s_obj["metrics"])

    style_worksheet(
        ws3,
        "Table 3: Parametric Variation Study Across 24 Unseen Cases (Loading Conditions, Support Positions, Load Angles, and Target Volume Fractions)",
        "Mean, Standard Deviation (SD), Median, Worst-Case Performance, Structural Constraint Satisfaction Rates (%), and Computational Time Breakdown",
        header_row_idx=3
    )

    # =========================================================================
    # SHEET 4: CASE-BY-CASE & METHOD-BY-METHOD DETAILED TABLE (24 x 6 = 144 ROWS)
    # =========================================================================
    ws4 = wb.create_sheet(title="4_Parametric_24_Case_By_Case")
    ws4.append(["Title Placeholder"])
    ws4.append(["Subtitle Placeholder"])
    headers_s4 = [
        "Case ID",
        "Variation Suite",
        "Variation Parameter",
        "Engineering Description",
        "Target Vf",
        "Method",
        "FEA Calls",
        "Compliance C",
        "SIMP Optimum C*",
        "Compliance Ratio C/C*",
        "Dice Score",
        "Yield FoS",
        "Buckling lambda_1",
        "Actual Vf",
        "Volume Error |dVf|",
        "Connected?",
        "Stiff Pass (<=2.5x)?",
        "Yield Pass (FoS>=1)?",
        "Buckle Pass (lam1>=1)?",
        "Volume Pass (<=0.02)?",
        "ALL CONSTRAINTS PASS?",
        "Engineering Verdict",
        "GPU Time (ms)",
        "Post/OC Time (ms)",
        "Total Time (ms)"
    ]
    ws4.append(headers_s4)

    for c_obj in parametric["per_case_records"]:
        cid = c_obj["case_id"]
        suite_name = c_obj["suite"]
        axis_lbl = c_obj["axis_label"]
        desc = c_obj["desc"]
        vf_targ = c_obj["volfrac"]
        for m_key in ["SIMP_80", "Base_UNet_Naive", "Base_UNet_ConvPost", "RL_UNet_Pure_0FEA", "RL_UNet_OC2", "RL_UNet_OC5"]:
            m = c_obj["methods"][m_key]
            ws4.append([
                cid,
                suite_name,
                axis_lbl,
                desc,
                round(vf_targ, 2),
                method_Pretty[m_key],
                fea_calls_map[m_key],
                round(min(m["compliance"], 999999.0), 2),
                round(m["c_star"], 2),
                round(min(m["fea_ratio"], 999.9), 3),
                round(m["dice"], 4),
                round(m["fos_yield"], 2),
                round(m["lambda_1"], 2),
                round(m["actual_vf"], 4),
                round(m["vf_err"], 4),
                "PASS" if m["is_connected"] else "FAIL",
                "PASS" if m["stiff_pass"] else "FAIL",
                "PASS" if m["yield_pass"] else "FAIL",
                "PASS" if m["buckle_pass"] else "FAIL",
                "PASS" if m["volume_pass"] else "FAIL",
                "PASS" if m["all_pass"] else "FAIL",
                m["status_badge"],
                round(m["time_gpu_ms"], 2),
                round(m["time_post_ms"], 2),
                round(m["time_total_ms"], 2)
            ])

    style_worksheet(
        ws4,
        "Table 4: Complete Case-by-Case & Method-by-Method Results for All 24 Unseen Parametric Variations (144 Evaluations)",
        "Every unseen variation case evaluated under identical 120x60 Q4 mesh and FEA settings (F = 1500 N, A36 Steel)",
        header_row_idx=3
    )

    # =========================================================================
    # SHEET 5: WIDE SIDE-BY-SIDE MATRIX OF ALL 24 CASES (1 ROW PER CASE)
    # =========================================================================
    ws5 = wb.create_sheet(title="5_Wide_24_Cases_Comparison")
    ws5.append(["Title Placeholder"])
    ws5.append(["Subtitle Placeholder"])
    headers_s5 = [
        "Case ID",
        "Variation Suite",
        "Parameter Value",
        "Target Vf",
        "SIMP C*",
        "SIMP Time (ms)",
        "Base Naive C/C*",
        "Base Naive Pass?",
        "Base Naive Time (ms)",
        "Base ConvPost C/C*",
        "Base ConvPost Pass?",
        "Base ConvPost Time (ms)",
        "RL Pure (0-FEA) C/C*",
        "RL Pure (0-FEA) Pass?",
        "RL Pure Time (ms)",
        "RL + OC2 (2-FEA) C/C*",
        "RL + OC2 Pass?",
        "RL + OC2 Time (ms)",
        "Proposed RL + OC5 C/C*",
        "Proposed RL + OC5 FoS",
        "Proposed RL + OC5 lam1",
        "Proposed RL + OC5 Pass?",
        "Proposed RL + OC5 Time (ms)",
        "RL+OC5 Speedup vs SIMP (x)"
    ]
    ws5.append(headers_s5)

    for c_obj in parametric["per_case_records"]:
        ms = c_obj["methods"]
        simp_ms = ms["SIMP_80"]["time_total_ms"]
        oc5_ms = ms["RL_UNet_OC5"]["time_total_ms"]
        ws5.append([
            c_obj["case_id"],
            c_obj["suite"],
            c_obj["axis_label"],
            round(c_obj["volfrac"], 2),
            round(ms["SIMP_80"]["c_star"], 2),
            round(simp_ms, 1),
            round(min(ms["Base_UNet_Naive"]["fea_ratio"], 999.9), 2),
            "PASS" if ms["Base_UNet_Naive"]["all_pass"] else "FAIL",
            round(ms["Base_UNet_Naive"]["time_total_ms"], 1),
            round(min(ms["Base_UNet_ConvPost"]["fea_ratio"], 999.9), 2),
            "PASS" if ms["Base_UNet_ConvPost"]["all_pass"] else "FAIL",
            round(ms["Base_UNet_ConvPost"]["time_total_ms"], 1),
            round(min(ms["RL_UNet_Pure_0FEA"]["fea_ratio"], 999.9), 2),
            "PASS" if ms["RL_UNet_Pure_0FEA"]["all_pass"] else "FAIL",
            round(ms["RL_UNet_Pure_0FEA"]["time_total_ms"], 1),
            round(min(ms["RL_UNet_OC2"]["fea_ratio"], 999.9), 2),
            "PASS" if ms["RL_UNet_OC2"]["all_pass"] else "FAIL",
            round(ms["RL_UNet_OC2"]["time_total_ms"], 1),
            round(ms["RL_UNet_OC5"]["fea_ratio"], 3),
            round(ms["RL_UNet_OC5"]["fos_yield"], 2),
            round(ms["RL_UNet_OC5"]["lambda_1"], 2),
            "PASS" if ms["RL_UNet_OC5"]["all_pass"] else "FAIL",
            round(oc5_ms, 1),
            round(simp_ms / max(oc5_ms, 1e-6), 1)
        ])

    style_worksheet(
        ws5,
        "Table 5: Side-by-Side Compact Comparison Matrix Across All 24 Unseen Parametric Variations",
        "Direct comparison of Compliance Ratio (C/C*), Structural Constraint Satisfaction, and Execution Time (ms) per case",
        header_row_idx=3
    )

    # =========================================================================
    # SHEET 6: TRAINING CURVES HISTORY (STAGE 1 SUPERVISED & STAGE 2 RL)
    # =========================================================================
    ws6 = wb.create_sheet(title="6_Training_History_Curves")
    ws6.append(["Title Placeholder"])
    ws6.append(["Subtitle Placeholder"])
    headers_s6 = [
        "Stage",
        "Epoch",
        "Learning Rate",
        "Epoch Time (s)",
        "Train Total Loss",
        "Train BCE Loss",
        "Train Dice Loss",
        "Train Stiffness Loss",
        "Train Edge Loss",
        "Train Volume MSE",
        "Train Binarization Loss",
        "Val Total Loss",
        "Val Dice Score",
        "Val Binary Acc",
        "Val MSE",
        "Val MAE",
        "Judge FEA Ratio (Train)",
        "Judge FEA Ratio (Val)",
        "RL Reward (Val)",
        "Val Stability Pass (%)"
    ]
    ws6.append(headers_s6)

    for h in hist_s1:
        tl = h["train_loss"]
        vl = h["val_loss"]
        vm = h["val_metrics"]
        ws6.append([
            "Stage 1: Supervised Physics Pre-Training",
            h["epoch"],
            round(h["lr"], 7),
            round(h["time_sec"], 2),
            round(tl["total"], 4),
            round(tl["bce"], 4),
            round(tl["dice"], 4),
            round(tl["stiff"], 4),
            round(tl["edge"], 4),
            round(tl["vf_mse"], 6),
            round(tl["bin"], 4),
            round(vl["total"], 4),
            round(vm["dice"], 4),
            round(vm["acc"], 4),
            round(vm["mse"], 4),
            round(vm["mae"], 4),
            "-",
            "-",
            "-",
            "-"
        ])

    for h in hist_s2:
        tl = h["train_loss"]
        vl = h["val_loss"]
        vm = h["val_metrics"]
        ws6.append([
            "Stage 2: SIMP-Judge RL Fine-Tuning",
            h["epoch"],
            round(h["lr"], 7),
            round(h["time_sec"], 2),
            round(tl["total"], 4),
            round(tl["bce"], 4),
            round(tl["dice"], 4),
            round(tl["stiff"], 4),
            round(tl["edge"], 4),
            round(tl["vf_mse"], 6),
            round(tl["bin"], 4),
            round(vl["total"], 4),
            round(vm["dice"], 4),
            round(vm["acc"], 4),
            round(vm["mse"], 4),
            round(vm["mae"], 4),
            round(tl.get("fea_ratio", 0.0), 3),
            round(vm.get("val_fea_ratio", 0.0), 3),
            round(vm.get("val_reward", 0.0), 4),
            round(vm.get("val_stable_pct", 0.0), 2)
        ])

    style_worksheet(
        ws6,
        "Table 6: Complete Epoch-by-Epoch Training & Validation Curves Data (Stage 1 Supervised Physics + Stage 2 SIMP-Judge RL)",
        "Logged from checkpoints/training_history.json (50 epochs) and checkpoints/training_history_rl.json (6 RL epochs)",
        header_row_idx=3
    )

    # =========================================================================
    # SHEET 7: N=100 UNSEEN TEST SAMPLES RAW PER-SAMPLE LOG (800 EVALUATIONS)
    # =========================================================================
    ws7 = wb.create_sheet(title="7_Unseen_100_Per_Sample_Raw")
    ws7.append(["Title Placeholder"])
    ws7.append(["Subtitle Placeholder"])
    headers_s7 = [
        "Dataset Sample Index (Unseen)",
        "Method ID",
        "FEA Calls",
        "Target Vf",
        "Predicted Vf",
        "Volume Error |dVf|",
        "Predicted Compliance C",
        "SIMP Ground-Truth C*",
        "Compliance Ratio C/C*",
        "Dice Score",
        "Yield FoS",
        "Buckling lambda_1",
        "Connected?",
        "Stiff Pass (<=2.5x)?",
        "Yield Pass (FoS>=1)?",
        "Buckle Pass (lam1>=1)?",
        "Volume Pass (<=0.02)?",
        "OVERALL PASS?",
        "GPU Time (ms)",
        "Post/OC Time (ms)",
        "Total Time (ms)"
    ]
    ws7.append(headers_s7)

    for rec in ablation["per_sample_records"]:
        s_idx = rec["sample_idx"]
        for m_key, _ in method_labels_ablation:
            m = rec[m_key]
            ws7.append([
                s_idx,
                m_key,
                int(m["fea_calls"]),
                round(m["vf_target"], 4),
                round(m["vf_pred"], 4),
                round(m["vf_error"], 5),
                round(min(m["c_pred"], 999999.0), 3),
                round(m["c_target"], 3),
                round(min(m["fea_ratio"], 999.9), 4),
                round(m["dice"], 4),
                round(m["fos_yield"], 2),
                round(m["lambda_1"], 2),
                "PASS" if m["is_connected"] else "FAIL",
                "PASS" if m["stiff_pass"] else "FAIL",
                "PASS" if m["yield_pass"] else "FAIL",
                "PASS" if m["buckle_pass"] else "FAIL",
                "PASS" if m["vol_pass"] else "FAIL",
                "PASS" if m["overall_pass"] else "FAIL",
                round(m["gpu_forward_ms"], 2),
                round(m["postproc_or_oc_ms"], 2),
                round(m["total_inference_ms"], 2)
            ])

    style_worksheet(
        ws7,
        "Table 7: Per-Sample Verification Log Across All 100 Unseen Test Samples x 8 Methods (800 Structural Evaluations)",
        "All 100 test indices are strictly drawn from the held-out split (seed=42) unseen during Stage 1 and Stage 2 training",
        header_row_idx=3
    )

    # Remove default sheet
    wb.remove(default_ws)

    out_xlsx = "Paper_Results_Master_Tables.xlsx"
    wb.save(out_xlsx)
    print(f"[Saved Master Excel Workbook] {os.path.abspath(out_xlsx)}")


if __name__ == "__main__":
    main()
