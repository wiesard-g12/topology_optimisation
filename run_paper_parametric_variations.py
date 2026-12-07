"""
run_paper_parametric_variations.py - Publication-Grade Parametric Variation Evaluation

Evaluates 6 structural design methods across 24 brand-new unseen parametric test cases
organized into 4 systematic engineering axes:
  Suite 1: Loading Condition Variations (6 cases)
  Suite 2: Support Position Variations (6 cases)
  Suite 3: Load Angle Variations (6 cases)
  Suite 4: Target Volume Fraction Variations (6 cases)

Methods evaluated on all 24 cases:
  1. SIMP_80: Classical iterative SIMP solver (80 iters, rmin=1.5, penal=3.0)
  2. Base_UNet_Naive: checkpoints/best_unet.pth + naive thresholding (rho >= 0.35, 0 FEA calls)
  3. Base_UNet_ConvPost: checkpoints/best_unet.pth + conventional morphological post-processing (0 FEA calls)
  4. RL_UNet_Pure_0FEA: checkpoints/best_unet_rl.pth + 3x3 anchor lock + exact Vf quantile + bridge (0 FEA calls)
  5. RL_UNet_OC2: checkpoints/best_unet_rl.pth + physics_aware_binarize (polish_steps=2, 2 FEA calls)
  6. RL_UNet_OC5: checkpoints/best_unet_rl.pth + physics_aware_binarize (polish_steps=5, 5 FEA calls)

Outputs:
  - checkpoints/paper_parametric_24_report.json
  - images/paper_fig3_parametric_sweeps.png
  - images/paper_fig4_parametric_gallery.png
"""

import os
import sys
import time
import json

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
import numpy as np
import scipy.sparse as sp
from scipy.ndimage import binary_dilation, label

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches

import torch
import argparse
from unet_model import TopoUNet
from simp_solver import (
    solve_simp_unified,
    analyze_structural_integrity,
    precompute_mesh_and_filter
)
from losses_rl_ver import (
    check_structural_stability,
    physics_aware_binarize,
    compute_fea_compliance_ratio,
    get_cached_fea_mesh
)
from losses import bridge_diagonal_hinges


# =============================================================================
# 1. PARAMETRIC TEST CASE GENERATOR
# =============================================================================

def build_custom_random_beam(nelx=120, nely=60, supports=None, loads=None, volfrac=0.38):
    """
    Constructs:
      1. Exact FEA nodal DOFs & Force vector on (nelx+1) x (nely+1) nodal grid.
      2. Exact 6-channel TopoUNet input tensor:
         Ch 0: Domain mask (all 1s)
         Ch 1: Support constraint X (0.25 nodal distribution)
         Ch 2: Support constraint Y (0.25 nodal distribution)
         Ch 3: Point load Fx (0.25 nodal distribution)
         Ch 4: Point load Fy (0.25 nodal distribution)
         Ch 5: Uniform target volume fraction Vf
    """
    ndof = 2 * (nelx + 1) * (nely + 1)
    F_vec = np.zeros(ndof, dtype=np.float64)
    fixed_dofs = []

    inp_np = np.zeros((6, nely, nelx), dtype=np.float32)
    inp_np[0, :, :] = 1.0
    inp_np[5, :, :] = float(volfrac)

    def get_adjacent_elements(nx, ny):
        elems = []
        for i in (nx - 1, nx):
            for j in (ny - 1, ny):
                if 0 <= i < nelx and 0 <= j < nely:
                    elems.append((j, i))
        return elems

    for (nx, ny, fix_x, fix_y) in supports:
        nid = nx * (nely + 1) + ny
        adj = get_adjacent_elements(nx, ny)
        if fix_x:
            fixed_dofs.append(2 * nid)
            for (r, c) in adj:
                inp_np[1, r, c] += 0.25
        if fix_y:
            fixed_dofs.append(2 * nid + 1)
            for (r, c) in adj:
                inp_np[2, r, c] += 0.25

    for (nx, ny, fx, fy) in loads:
        nid = nx * (nely + 1) + ny
        F_vec[2 * nid] += float(fx)
        F_vec[2 * nid + 1] += float(fy)
        adj = get_adjacent_elements(nx, ny)
        for (r, c) in adj:
            inp_np[3, r, c] += 0.25 * float(fx)
            inp_np[4, r, c] += 0.25 * float(fy)

    inp_np[1] = np.clip(inp_np[1], 0.0, 1.0)
    inp_np[2] = np.clip(inp_np[2], 0.0, 1.0)
    fixed_dofs = np.unique(fixed_dofs)
    return inp_np, fixed_dofs, F_vec


def define_24_parametric_cases(nelx=120, nely=60):
    """
    Constructs the 24 brand-new unseen parametric test cases across 4 systematic axes.
    """
    cases = []

    # -------------------------------------------------------------------------
    # SUITE 1: Loading Condition Variations (6 cases, fixed Vf = 0.38)
    # -------------------------------------------------------------------------
    wall_left = [(0, y, True, True) for y in range(nely + 1)]
    bridge_sup = [(0, nely, True, True), (nelx, nely, False, True)]

    cases.append({
        "case_id": "L1_Single_Tip_End",
        "suite": "Suite 1: Loading Variations",
        "suite_key": "suite_1_loads",
        "axis_label": "Single Tip End (120, 30)",
        "axis_val": "Single Tip",
        "supports": wall_left,
        "loads": [(120, 30, 0.0, 1.0)],
        "volfrac": 0.38,
        "desc": "Cantilever full left wall, single downward tip load at (120, 30)"
    })

    cases.append({
        "case_id": "L2_Single_Bottom_Corner",
        "suite": "Suite 1: Loading Variations",
        "suite_key": "suite_1_loads",
        "axis_label": "Bottom Corner (120, 60)",
        "axis_val": "Bottom Corner",
        "supports": wall_left,
        "loads": [(120, 60, 0.0, 1.0)],
        "volfrac": 0.38,
        "desc": "Cantilever full left wall, downward load at bottom-right corner (120, 60)"
    })

    cases.append({
        "case_id": "L3_Double_Cantilever_Loads",
        "suite": "Suite 1: Loading Variations",
        "suite_key": "suite_1_loads",
        "axis_label": "Dual Loads (75, 60)+(120, 60)",
        "axis_val": "Dual Tip",
        "supports": wall_left,
        "loads": [(75, 60, 0.0, 1.0), (120, 60, 0.0, 1.0)],
        "volfrac": 0.38,
        "desc": "Cantilever full left wall, dual downward loads at (75, 60) and (120, 60)"
    })

    cases.append({
        "case_id": "L4_Bridge_Center_Point",
        "suite": "Suite 1: Loading Variations",
        "suite_key": "suite_1_loads",
        "axis_label": "Bridge Center (60, 0)",
        "axis_val": "Bridge Center",
        "supports": bridge_sup,
        "loads": [(60, 0, 0.0, 1.0)],
        "volfrac": 0.38,
        "desc": "Simply supported bridge, downward center top load at (60, 0)"
    })

    cases.append({
        "case_id": "L5_Bridge_Triple_Deck",
        "suite": "Suite 1: Loading Variations",
        "suite_key": "suite_1_loads",
        "axis_label": "Bridge 3-Deck Loads",
        "axis_val": "Bridge 3-Deck",
        "supports": bridge_sup,
        "loads": [(35, 60, 0.0, 1.0), (60, 60, 0.0, 1.0), (85, 60, 0.0, 1.0)],
        "volfrac": 0.38,
        "desc": "Simply supported bridge, 3 distributed deck loads at (35, 60), (60, 60), (85, 60)"
    })

    cases.append({
        "case_id": "L6_Cantilever_Opposing_Moment",
        "suite": "Suite 1: Loading Variations",
        "suite_key": "suite_1_loads",
        "axis_label": "Opposing Moment (+0.5, -1.0)",
        "axis_val": "Opposing Moment",
        "supports": [(0, 10, True, True), (0, 50, True, True)],
        "loads": [(80, 0, 0.0, -0.5), (120, 60, 0.0, 1.0)],
        "volfrac": 0.38,
        "desc": "Dual left pins at (0, 10) & (0, 50), upward load at (80, 0) and downward load at (120, 60)"
    })

    # -------------------------------------------------------------------------
    # SUITE 2: Support Position Variations (6 cases, fixed Vf = 0.38)
    # -------------------------------------------------------------------------
    cases.append({
        "case_id": "S1_Full_Left_Wall",
        "suite": "Suite 2: Support Variations",
        "suite_key": "suite_2_supports",
        "axis_label": "Full Wall (0..60)",
        "axis_val": "Full Wall",
        "supports": wall_left,
        "loads": [(120, 35, 0.0, 1.0)],
        "volfrac": 0.38,
        "desc": "Full vertical left wall fixed at x=0, tip load at (120, 35)"
    })

    cases.append({
        "case_id": "S2_Wide_Dual_Pins",
        "suite": "Suite 2: Support Variations",
        "suite_key": "suite_2_supports",
        "axis_label": "Wide Pins (0, 4) & (0, 56)",
        "axis_val": "Wide Pins",
        "supports": [(0, 4, True, True), (0, 56, True, True)],
        "loads": [(120, 35, 0.0, 1.0)],
        "volfrac": 0.38,
        "desc": "Wide-spaced discrete pins at (0, 4) and (0, 56), tip load at (120, 35)"
    })

    cases.append({
        "case_id": "S3_Mid_Narrow_Pins",
        "suite": "Suite 2: Support Variations",
        "suite_key": "suite_2_supports",
        "axis_label": "Narrow Pins (0, 16) & (0, 44)",
        "axis_val": "Narrow Pins",
        "supports": [(0, 16, True, True), (0, 44, True, True)],
        "loads": [(120, 30, 0.0, 1.0)],
        "volfrac": 0.38,
        "desc": "Narrow-spaced discrete pins at (0, 16) and (0, 44), tip load at (120, 30)"
    })

    cases.append({
        "case_id": "S4_Asymmetric_Corner_Pins",
        "suite": "Suite 2: Support Variations",
        "suite_key": "suite_2_supports",
        "axis_label": "Corner Pins (0, 20)+(40, 60)",
        "axis_val": "Corner Pins",
        "supports": [(0, 20, True, True), (40, 60, True, True)],
        "loads": [(120, 40, 0.0, 1.0)],
        "volfrac": 0.38,
        "desc": "Asymmetric pins at left wall (0, 20) and bottom edge (40, 60), tip load at (120, 40)"
    })

    cases.append({
        "case_id": "S5_Three_Pier_Arch",
        "suite": "Suite 2: Support Variations",
        "suite_key": "suite_2_supports",
        "axis_label": "3-Pier Arch (0, 60, 120)",
        "axis_val": "3-Pier Arch",
        "supports": [(0, 60, True, True), (60, 60, True, True), (120, 60, False, True)],
        "loads": [(30, 0, 0.0, 1.0), (90, 0, 0.0, 1.0)],
        "volfrac": 0.38,
        "desc": "3-pier multi-span arch (pins at (0, 60), (60, 60) and roller at (120, 60)), dual deck loads at (30, 0) and (90, 0)"
    })

    cases.append({
        "case_id": "S6_Overhanging_Bridge",
        "suite": "Suite 2: Support Variations",
        "suite_key": "suite_2_supports",
        "axis_label": "Overhang Bridge (0, 60)+(85, 60)",
        "axis_val": "Overhang",
        "supports": [(0, 60, True, True), (85, 60, False, True)],
        "loads": [(120, 60, 0.0, 1.0), (42, 0, 0.0, 1.0)],
        "volfrac": 0.38,
        "desc": "Overhanging bridge with pin at (0, 60) and roller at (85, 60), loads at cantilever tip (120, 60) and mid-span (42, 0)"
    })

    # -------------------------------------------------------------------------
    # SUITE 3: Load Angle Variations (6 cases, Dual Left Pins (0, 6) & (0, 54), Vf = 0.36)
    # -------------------------------------------------------------------------
    angle_cases = [
        ("A1_Angle_Minus90", -90.0, r"-90° (Vertical)", "-90°"),
        ("A2_Angle_Minus75", -75.0, r"-75° (Steep)", "-75°"),
        ("A3_Angle_Minus60", -60.0, r"-60° (Angled)", "-60°"),
        ("A4_Angle_Minus45", -45.0, r"-45° (Diagonal)", "-45°"),
        ("A5_Angle_Minus30", -30.0, r"-30° (Shallow Axial)", "-30°"),
        ("A6_Angle_Minus115", -115.0, r"-115° (Inward Shear)", "-115°"),
    ]
    pins_suite3 = [(0, 6, True, True), (0, 54, True, True)]
    for (cid, theta_deg, ax_lbl, ax_val) in angle_cases:
        rad = np.radians(theta_deg)
        fx = float(np.cos(rad))
        fy = float(-np.sin(rad))  # in grid coordinates, -sin(-90) = +1.0 (downward)
        cases.append({
            "case_id": cid,
            "suite": "Suite 3: Load Angle Variations",
            "suite_key": "suite_3_angles",
            "axis_label": ax_lbl,
            "axis_val": ax_val,
            "theta_deg": theta_deg,
            "supports": pins_suite3,
            "loads": [(120, 36, fx, fy)],
            "volfrac": 0.36,
            "desc": f"Dual pins at (0, 6) & (0, 54), point load at (120, 36) with angle {theta_deg} deg"
        })

    # -------------------------------------------------------------------------
    # SUITE 4: Target Volume Fraction Variations (6 cases, Pins (0, 8) & (0, 52), Load at (120, 38) @ -80 deg)
    # -------------------------------------------------------------------------
    vf_list = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
    rad_v4 = np.radians(-80.0)
    fx_v4 = float(np.cos(rad_v4))
    fy_v4 = float(-np.sin(rad_v4))
    pins_suite4 = [(0, 8, True, True), (0, 52, True, True)]

    for vf in vf_list:
        cid = f"V{int(round((vf - 0.20) / 0.05))}_Vf_{vf:.2f}"
        cases.append({
            "case_id": cid,
            "suite": "Suite 4: Volume Fraction Variations",
            "suite_key": "suite_4_vfs",
            "axis_label": f"Vf = {vf:.2f}",
            "axis_val": f"{vf:.2f}",
            "supports": pins_suite4,
            "loads": [(120, 38, fx_v4, fy_v4)],
            "volfrac": vf,
            "desc": f"Asymmetric cantilever (pins at (0, 8) & (0, 52), load at (120, 38) @ -80 deg) with Vf = {vf:.2f}"
        })

    return cases


# =============================================================================
# 2. INDEPENDENCE VERIFICATION AGAINST TRAINING DATASET
# =============================================================================

def verify_dataset_independence(cases, dataset_path="topo_dataset_3000.npz"):
    """
    Rigorously verifies that all 24 cases have 0 exact matches in topo_dataset_3000.npz.
    """
    print(f"\n[Verification] Checking 24 parametric test cases against {dataset_path}...")
    if not os.path.exists(dataset_path):
        print(f"  [Warning] Dataset {dataset_path} not found. Skipping exact dataset comparison.")
        return {"exact_matches": 0, "min_distance_overall": None, "details": []}

    d = np.load(dataset_path)
    inputs_all = d['inputs']  # Shape: (3000, 6, 60, 120)
    n_samples = len(inputs_all)

    exact_matches = 0
    min_dists = []
    details = []

    for c in cases:
        inp_np, _, _ = build_custom_random_beam(
            nelx=120, nely=60, supports=c["supports"], loads=c["loads"], volfrac=c["volfrac"]
        )
        # Max absolute difference across all channels & pixels vs each training sample
        diffs = np.max(np.abs(inputs_all - inp_np[None, ...]), axis=(1, 2, 3))
        min_diff = float(np.min(diffs))
        min_dists.append(min_diff)
        is_match = bool(min_diff < 1e-4)
        if is_match:
            exact_matches += 1

        details.append({
            "case_id": c["case_id"],
            "suite": c["suite"],
            "min_max_diff_vs_train": min_diff,
            "is_unseen": not is_match
        })

    overall_min = min(min_dists)
    print(f"  Total Cases: {len(cases)} | Training Pool: {n_samples} samples")
    print(f"  Exact Matches in Training Data: {exact_matches} / {len(cases)}")
    print(f"  Minimum Max-Channel Distance Across All Cases: {overall_min:.4f}")
    assert exact_matches == 0, f"Critical: {exact_matches} cases matched training data!"
    print("  => CONFIRMED: 100% of all 24 parametric cases are completely unseen and independent.\n")

    return {
        "exact_matches": exact_matches,
        "min_distance_overall": overall_min,
        "details": details
    }


# =============================================================================
# 3. POST-PROCESSING METHODS
# =============================================================================

def postprocess_base_convpost(pred_density, inp_np):
    """
    Conventional Morphological Post-Processing (0 FEA calls):
      1. 3x3 anchor pad lock around supports and loads
      2. Exact volume-preserving quantile threshold matching target Vf
      3. Diagonal hinge bridging (converts 1-node hinges to 4-connected elements)
      (Identical 0-FEA post-processor as RL_UNet_Pure_0FEA for strict ablation parity)
    """
    return physics_aware_binarize(pred_density, inp_np, threshold=0.35, polish_steps=0)


# =============================================================================
# 4. SINGLE CASE EVALUATION ENGINE
# =============================================================================

def evaluate_case_all_methods(case_info, model_base, model_rl, device,
                              edofMat, iK, jK, H, Hs, force_real_N=1500.0):
    """
    Evaluates SIMP_80, Base_UNet_Naive, Base_UNet_ConvPost, RL_UNet_Pure_0FEA,
    RL_UNet_OC2, and RL_UNet_OC5 on a single parametric test case.
    """
    case_id = case_info["case_id"]
    volfrac = case_info["volfrac"]
    inp_np, fixed_dofs, F_vec = build_custom_random_beam(
        nelx=120, nely=60, supports=case_info["supports"], loads=case_info["loads"], volfrac=volfrac
    )
    nelx, nely = inp_np.shape[2], inp_np.shape[1]

    # -------------------------------------------------------------------------
    # 1. SIMP_80 (Classical Iterative Solver Ground Truth)
    # -------------------------------------------------------------------------
    t0 = time.perf_counter()
    simp_res = solve_simp_unified(
        nelx=nelx, nely=nely, volfrac=volfrac, penal=3.0,
        fixeddofs=fixed_dofs, F=F_vec,
        edofMat=edofMat, iK=iK, jK=jK, H=H, Hs=Hs,
        max_iter=80, use_buckling=False, verbose=False
    )
    simp_wall_ms = (time.perf_counter() - t0) * 1000.0
    simp_density = simp_res['final_density']
    bin_simp = (simp_density >= 0.5).astype(float)

    # FEA & structural verification on SIMP
    stab_simp = check_structural_stability(
        pred_density=bin_simp, inp_np=inp_np, simp_density=simp_density,
        threshold=0.5, force_real_N=force_real_N, use_physics_binarize=False,
        bin_pred_override=bin_simp
    )
    c_star = float(stab_simp["c_pred"])
    res_simp_cached = stab_simp["res_simp_obj"]

    simp_record = {
        "method": "SIMP_80",
        "method_name": "Classical SIMP (80 iters)",
        "density": bin_simp,
        "compliance": float(stab_simp["c_pred"]),
        "c_star": c_star,
        "fea_ratio": 1.00,
        "dice": 1.000,
        "fos_yield": float(stab_simp["fos_yield"]),
        "lambda_1": float(stab_simp["lambda_1"]),
        "actual_vf": float(np.mean(bin_simp)),
        "vf_target": volfrac,
        "vf_err": abs(float(np.mean(bin_simp)) - volfrac),
        "is_connected": bool(stab_simp["is_connected"]),
        "stiff_pass": True,
        "yield_pass": bool(stab_simp["fos_yield"] >= 1.0),
        "buckle_pass": bool(stab_simp["lambda_1"] >= 1.0),
        "volume_pass": bool(abs(float(np.mean(bin_simp)) - volfrac) <= 0.02),
        "all_pass": bool(stab_simp["is_connected"] and stab_simp["fos_yield"] >= 1.0 and
                         stab_simp["lambda_1"] >= 1.0 and abs(float(np.mean(bin_simp)) - volfrac) <= 0.02),
        "time_gpu_ms": 0.0,
        "time_post_ms": 0.0,
        "time_total_ms": simp_wall_ms,
        "status_badge": "OPTIMAL (SIMP)",
        "badge_color": "#2E7D32"
    }

    # -------------------------------------------------------------------------
    # Neural Network Forward Passes
    # -------------------------------------------------------------------------
    x_tensor = torch.from_numpy(inp_np).unsqueeze(0).to(device)

    # Base U-Net Forward Pass
    if device.type == 'cuda':
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        pred_base_t = model_base(x_tensor)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    gpu_time_base_ms = (time.perf_counter() - t0) * 1000.0
    pred_base = pred_base_t.squeeze().cpu().numpy()

    # RL U-Net Forward Pass
    if device.type == 'cuda':
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        pred_rl_t = model_rl(x_tensor)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    gpu_time_rl_ms = (time.perf_counter() - t0) * 1000.0
    pred_rl = pred_rl_t.squeeze().cpu().numpy()

    # -------------------------------------------------------------------------
    # Evaluate a single predicted topology configuration
    # -------------------------------------------------------------------------
    def evaluate_pred_topology(method_key, method_name, bin_density, gpu_ms, post_ms):
        inter = np.sum(bin_density * bin_simp)
        dice = float((2.0 * inter + 1e-6) / (np.sum(bin_density) + np.sum(bin_simp) + 1e-6))
        actual_vf = float(np.mean(bin_density))
        vf_err = abs(actual_vf - volfrac)

        stab = check_structural_stability(
            pred_density=bin_density, inp_np=inp_np, simp_density=simp_density,
            threshold=0.35, force_real_N=force_real_N, use_physics_binarize=False,
            bin_pred_override=bin_density, c_target_cached=c_star,
            res_simp_cached=res_simp_cached
        )

        c_pred = float(stab["c_pred"])
        ratio = float(stab["fea_ratio"]) if (np.isfinite(c_pred) and c_pred > 0) else 999.0
        fos = float(stab["fos_yield"])
        lam = float(stab["lambda_1"])
        is_conn = bool(stab["is_connected"])

        stiff_pass = bool(stab["stiff_pass"])
        yield_pass = bool(stab["yield_pass"])
        buckle_pass = bool(stab["buckle_pass"])
        volume_pass = bool(vf_err <= 0.02)
        all_pass = bool(is_conn and stiff_pass and yield_pass and buckle_pass and volume_pass)

        # Status Badge
        if all_pass:
            if ratio <= 1.25 and fos >= 1.5 and lam >= 1.5:
                badge = "PASS (STABLE & ROBUST)"
                b_color = "#2E7D32"  # Dark green
            else:
                badge = "PASS (STABLE)"
                b_color = "#388E3C"  # Green
        else:
            reasons = []
            if not is_conn:
                reasons.append("Disconnected")
            if not stiff_pass:
                reasons.append(f"Hinge ({ratio:.1f}x)")
            if not yield_pass:
                reasons.append(f"Yield FoS={fos:.2f}")
            if not buckle_pass:
                reasons.append(f"Buckle λ₁={lam:.2f}")
            if not volume_pass:
                reasons.append(f"Vf Err={vf_err:.2f}")
            badge = "FAIL (" + ", ".join(reasons) + ")"
            b_color = "#D32F2F"  # Red

        return {
            "method": method_key,
            "method_name": method_name,
            "density": bin_density,
            "compliance": c_pred,
            "c_star": c_star,
            "fea_ratio": ratio,
            "dice": dice,
            "fos_yield": fos,
            "lambda_1": lam,
            "actual_vf": actual_vf,
            "vf_target": volfrac,
            "vf_err": vf_err,
            "is_connected": is_conn,
            "stiff_pass": stiff_pass,
            "yield_pass": yield_pass,
            "buckle_pass": buckle_pass,
            "volume_pass": volume_pass,
            "all_pass": all_pass,
            "time_gpu_ms": gpu_ms,
            "time_post_ms": post_ms,
            "time_total_ms": gpu_ms + post_ms,
            "status_badge": badge,
            "badge_color": b_color
        }

    # -------------------------------------------------------------------------
    # 2. Base_UNet_Naive (rho >= 0.35, 0 FEA calls)
    # -------------------------------------------------------------------------
    t0 = time.perf_counter()
    bin_base_naive = (pred_base >= 0.35).astype(float)
    post_base_naive_ms = (time.perf_counter() - t0) * 1000.0
    rec_base_naive = evaluate_pred_topology(
        "Base_UNet_Naive", "Base U-Net (Naive Binarization)",
        bin_base_naive, gpu_time_base_ms, post_base_naive_ms
    )

    # -------------------------------------------------------------------------
    # 3. Base_UNet_ConvPost (Conventional Morphological Post-Processing, 0 FEA calls)
    # -------------------------------------------------------------------------
    t0 = time.perf_counter()
    bin_base_conv = postprocess_base_convpost(pred_base, inp_np)
    post_base_conv_ms = (time.perf_counter() - t0) * 1000.0
    rec_base_conv = evaluate_pred_topology(
        "Base_UNet_ConvPost", "Base U-Net (Conv Post-Proc)",
        bin_base_conv, gpu_time_base_ms, post_base_conv_ms
    )

    # -------------------------------------------------------------------------
    # 4. RL_UNet_Pure_0FEA (RL U-Net + 0 FEA Polish Steps)
    # -------------------------------------------------------------------------
    t0 = time.perf_counter()
    bin_rl_0fea = physics_aware_binarize(pred_rl, inp_np, threshold=0.35, polish_steps=0)
    post_rl_0fea_ms = (time.perf_counter() - t0) * 1000.0
    rec_rl_0fea = evaluate_pred_topology(
        "RL_UNet_Pure_0FEA", "RL U-Net (Pure 0-FEA)",
        bin_rl_0fea, gpu_time_rl_ms, post_rl_0fea_ms
    )

    # -------------------------------------------------------------------------
    # 5. RL_UNet_OC2 (RL U-Net + 2 OC Polish Steps, 2 FEA calls)
    # -------------------------------------------------------------------------
    t0 = time.perf_counter()
    bin_rl_oc2 = physics_aware_binarize(pred_rl, inp_np, threshold=0.35, polish_steps=2)
    post_rl_oc2_ms = (time.perf_counter() - t0) * 1000.0
    rec_rl_oc2 = evaluate_pred_topology(
        "RL_UNet_OC2", "RL U-Net (OC-2 Steps)",
        bin_rl_oc2, gpu_time_rl_ms, post_rl_oc2_ms
    )

    # -------------------------------------------------------------------------
    # 6. RL_UNet_OC5 (RL U-Net + 5 OC Polish Steps, 5 FEA calls)
    # -------------------------------------------------------------------------
    t0 = time.perf_counter()
    bin_rl_oc5 = physics_aware_binarize(pred_rl, inp_np, threshold=0.35, polish_steps=5)
    post_rl_oc5_ms = (time.perf_counter() - t0) * 1000.0
    rec_rl_oc5 = evaluate_pred_topology(
        "RL_UNet_OC5", "RL U-Net (OC-5 Steps)",
        bin_rl_oc5, gpu_time_rl_ms, post_rl_oc5_ms
    )

    return {
        "case_id": case_id,
        "suite": case_info["suite"],
        "suite_key": case_info["suite_key"],
        "axis_label": case_info["axis_label"],
        "axis_val": case_info["axis_val"],
        "desc": case_info["desc"],
        "volfrac": volfrac,
        "inp_np": inp_np,
        "methods": {
            "SIMP_80": simp_record,
            "Base_UNet_Naive": rec_base_naive,
            "Base_UNet_ConvPost": rec_base_conv,
            "RL_UNet_Pure_0FEA": rec_rl_0fea,
            "RL_UNet_OC2": rec_rl_oc2,
            "RL_UNet_OC5": rec_rl_oc5
        }
    }


# =============================================================================
# 5. STATISTICAL AGGREGATION ENGINE
# =============================================================================

def compute_group_summary(case_results, method_keys):
    """
    Computes Mean, SD, Median, Worst-Case, Pass Rates (%), and Latencies for a group of cases.
    """
    n_cases = len(case_results)
    if n_cases == 0:
        return {}

    summary = {}

    for m_key in method_keys:
        ratios = [c["methods"][m_key]["fea_ratio"] for c in case_results]
        dices = [c["methods"][m_key]["dice"] for c in case_results]
        foses = [c["methods"][m_key]["fos_yield"] for c in case_results]
        lams = [c["methods"][m_key]["lambda_1"] for c in case_results]
        vfs = [c["methods"][m_key]["actual_vf"] for c in case_results]
        vf_errs = [c["methods"][m_key]["vf_err"] for c in case_results]

        conn_passes = [c["methods"][m_key]["is_connected"] for c in case_results]
        stiff_passes = [c["methods"][m_key]["stiff_pass"] for c in case_results]
        yield_passes = [c["methods"][m_key]["yield_pass"] for c in case_results]
        buckle_passes = [c["methods"][m_key]["buckle_pass"] for c in case_results]
        volume_passes = [c["methods"][m_key]["volume_pass"] for c in case_results]
        all_passes = [c["methods"][m_key]["all_pass"] for c in case_results]

        gpu_times = [c["methods"][m_key]["time_gpu_ms"] for c in case_results]
        post_times = [c["methods"][m_key]["time_post_ms"] for c in case_results]
        total_times = [c["methods"][m_key]["time_total_ms"] for c in case_results]

        # Filter finite values for statistics
        finite_ratios = [r for r in ratios if np.isfinite(r) and r < 100.0]
        finite_foses = [f for f in foses if np.isfinite(f) and f < 100.0]
        finite_lams = [l for l in lams if np.isfinite(l) and l < 100.0]

        summary[m_key] = {
            "num_cases": n_cases,
            "fea_ratio": {
                "mean": float(np.mean(finite_ratios)) if finite_ratios else 999.0,
                "sd": float(np.std(finite_ratios)) if len(finite_ratios) > 1 else 0.0,
                "median": float(np.median(finite_ratios)) if finite_ratios else 999.0,
                "worst_case_max": float(np.max(ratios)) if ratios else 999.0,
                "unstable_count": sum(1 for r in ratios if not (0 < r <= 2.5))
            },
            "dice": {
                "mean": float(np.mean(dices)) if dices else 0.0,
                "sd": float(np.std(dices)) if len(dices) > 1 else 0.0,
                "median": float(np.median(dices)) if dices else 0.0,
                "worst_case_min": float(np.min(dices)) if dices else 0.0
            },
            "fos_yield": {
                "mean": float(np.mean(finite_foses)) if finite_foses else 0.0,
                "sd": float(np.std(finite_foses)) if len(finite_foses) > 1 else 0.0,
                "median": float(np.median(finite_foses)) if finite_foses else 0.0,
                "worst_case_min": float(np.min(foses)) if foses else 0.0
            },
            "lambda_1": {
                "mean": float(np.mean(finite_lams)) if finite_lams else 0.0,
                "sd": float(np.std(finite_lams)) if len(finite_lams) > 1 else 0.0,
                "median": float(np.median(finite_lams)) if finite_lams else 0.0,
                "worst_case_min": float(np.min(lams)) if lams else 0.0
            },
            "volume": {
                "mean_actual_vf": float(np.mean(vfs)) if vfs else 0.0,
                "mean_abs_error": float(np.mean(vf_errs)) if vf_errs else 0.0,
                "max_abs_error": float(np.max(vf_errs)) if vf_errs else 0.0
            },
            "constraints_pass_pct": {
                "connectivity_pct": float(np.mean(conn_passes) * 100.0) if conn_passes else 0.0,
                "stiffness_pct": float(np.mean(stiff_passes) * 100.0) if stiff_passes else 0.0,
                "yield_pct": float(np.mean(yield_passes) * 100.0) if yield_passes else 0.0,
                "buckling_pct": float(np.mean(buckle_passes) * 100.0) if buckle_passes else 0.0,
                "volume_pct": float(np.mean(volume_passes) * 100.0) if volume_passes else 0.0,
                "all_constraints_pct": float(np.mean(all_passes) * 100.0) if all_passes else 0.0
            },
            "latency_ms": {
                "gpu_forward_mean": float(np.mean(gpu_times)) if gpu_times else 0.0,
                "postprocess_mean": float(np.mean(post_times)) if post_times else 0.0,
                "total_mean": float(np.mean(total_times)) if total_times else 0.0,
                "total_median": float(np.median(total_times)) if total_times else 0.0
            }
        }

    return summary


# =============================================================================
# 6. PUBLICATION FIGURE GENERATION
# =============================================================================

def plot_paper_fig3_parametric_sweeps(case_results, output_path="images/paper_fig3_parametric_sweeps.png"):
    """
    Generates publication Figure 3: 4-subplot multi-axis parametric sweep showing
    FEA Compliance Ratio (C / C*) across:
      (a) Suite 1: Loading Condition Variations
      (b) Suite 2: Support Position Variations
      (c) Suite 3: Load Angle Sweep theta in [-90, -75, -60, -45, -30, -115]
      (d) Suite 4: Target Volume Fraction Sweep Vf in [0.25..0.50]
    """
    suites = [
        ("suite_1_loads", "(a) Suite 1: Loading Condition Variations", "Case Name / Load Type"),
        ("suite_2_supports", "(b) Suite 2: Support Position Variations", "Support Boundary Condition"),
        ("suite_3_angles", r"(c) Suite 3: Load Angle Variations ($\theta$)", r"Load Angle $\theta$"),
        ("suite_4_vfs", r"(d) Suite 4: Target Volume Fraction ($V_f$)", r"Target Volume Fraction $V_f$")
    ]

    method_styles = {
        "Base_UNet_Naive": {
            "label": "Base U-Net (Naive 0-FEA)",
            "color": "#D32F2F", "marker": "x", "linestyle": ":", "linewidth": 1.8, "markersize": 7
        },
        "Base_UNet_ConvPost": {
            "label": "Base U-Net (Conv Post-Proc)",
            "color": "#E65100", "marker": "^", "linestyle": "--", "linewidth": 1.8, "markersize": 7
        },
        "RL_UNet_Pure_0FEA": {
            "label": "RL U-Net (Pure 0-FEA)",
            "color": "#1976D2", "marker": "s", "linestyle": "-", "linewidth": 2.0, "markersize": 6.5
        },
        "RL_UNet_OC2": {
            "label": "RL U-Net (OC-2 Fast)",
            "color": "#7B1FA2", "marker": "D", "linestyle": "-.", "linewidth": 2.1, "markersize": 6.5
        },
        "RL_UNet_OC5": {
            "label": "RL U-Net (OC-5 Proposed)",
            "color": "#2E7D32", "marker": "o", "linestyle": "-", "linewidth": 2.6, "markersize": 8
        }
    }

    fig, axes = plt.subplots(2, 2, figsize=(16, 11), dpi=200)
    axes = axes.flatten()

    for idx, (s_key, s_title, xlabel) in enumerate(suites):
        ax = axes[idx]
        s_cases = [c for c in case_results if c["suite_key"] == s_key]
        x_labels = [c["axis_val"] for c in s_cases]
        x_indices = np.arange(len(s_cases))

        # SIMP ground truth parity line (1.0x)
        ax.axhline(1.0, color="#212121", linestyle="--", linewidth=1.6, alpha=0.9, label="SIMP Ground Truth (1.00×)")
        # Structural stability failure threshold (2.5x)
        ax.axhline(2.5, color="#B71C1C", linestyle="-.", linewidth=1.5, alpha=0.85, label="Instability Limit (2.50×)")
        ax.axhspan(2.5, 250.0, color="#FFEBEE", alpha=0.4)
        ax.axhspan(0.8, 2.5, color="#E8F5E9", alpha=0.35)

        for m_key, style in method_styles.items():
            y_vals = []
            for c in s_cases:
                val = c["methods"][m_key]["fea_ratio"]
                val_clipped = min(val, 180.0) if np.isfinite(val) else 180.0
                y_vals.append(val_clipped)

            ax.plot(
                x_indices, y_vals,
                label=style["label"] if idx == 0 else "",
                color=style["color"],
                marker=style["marker"],
                linestyle=style["linestyle"],
                linewidth=style["linewidth"],
                markersize=style["markersize"],
                alpha=0.95
            )

        ax.set_yscale("log")
        ax.set_ylim(0.85, 230.0)
        ax.set_yticks([1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0, 180.0])
        ax.set_yticklabels(["1.0×", "2.5×", "5×", "10×", "25×", "50×", "100×", "≥180×"])
        ax.set_title(s_title, fontsize=12, fontweight="bold", pad=10)
        ax.set_xlabel(xlabel, fontsize=10.5, fontweight="bold")
        ax.set_ylabel(r"Compliance Ratio $C / C^*$ (Log Scale, Lower is Stiffer)", fontsize=10, fontweight="bold")
        ax.set_xticks(x_indices)
        ax.set_xticklabels(x_labels, rotation=18 if idx < 2 else 0, fontsize=9.5, ha="right" if idx < 2 else "center")
        ax.grid(True, which="both", linestyle=":", alpha=0.6)

    # Global master legend
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.985),
               ncol=4, fontsize=10, frameon=True, facecolor="#FAFAFA", edgecolor="#BDBDBD")

    fig.suptitle("Parametric Generalization & Structural Stability Sweeps across 24 Unseen Engineering Test Cases",
                 fontsize=14, fontweight="bold", y=1.01)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    print(f"[Saved Figure 3] {output_path}")


def plot_paper_fig4_parametric_gallery(case_results, output_path="images/paper_fig4_parametric_gallery.png"):
    """
    Generates publication Figure 4: Visual Topology Comparison Gallery across 4 representative
    unseen cases (1 per suite):
      Row 1: Suite 1 - L4_Bridge_Center_Point
      Row 2: Suite 2 - S5_Three_Pier_Arch
      Row 3: Suite 3 - A4_Angle_Minus45
      Row 4: Suite 4 - V1_Vf_0.25 (Slender lightweight truss)
    Columns (5 columns):
      1. Classical SIMP (80 iters) Ground Truth (C = C*, 1.00x)
      2. Baseline U-Net (Naive Threshold rho >= 0.35)
      3. Baseline U-Net + Conventional Morphological Post-Processing
      4. RL U-Net (Pure 0-FEA)
      5. RL U-Net + OC-5 Refinement
    """
    gallery_case_ids = [
        ("L4_Bridge_Center_Point", "Row 1 (Suite 1: Bridge Center Load)"),
        ("S5_Three_Pier_Arch", "Row 2 (Suite 2: 3-Pier Arch Dual-Load)"),
        ("A4_Angle_Minus45", "Row 3 (Suite 3: 45° Diagonal Tension Load)"),
        ("V1_Vf_0.25", "Row 4 (Suite 4: Slender Lightweight Truss Vf=0.25)")
    ]

    selected_cases = []
    case_dict = {c["case_id"]: c for c in case_results}
    for cid, row_title in gallery_case_ids:
        if cid in case_dict:
            selected_cases.append((case_dict[cid], row_title))
        elif len(case_results) > 0:
            # Fallback for partial test runs
            idx = min(len(selected_cases), len(case_results) - 1)
            selected_cases.append((case_results[idx], f"{row_title} (Fallback)"))

    col_methods = [
        ("SIMP_80", "1. Classical SIMP (80 iters)\nGround Truth Optimum"),
        ("Base_UNet_Naive", "2. Base U-Net (Naive)\n0 FEA Calls"),
        ("Base_UNet_ConvPost", "3. Base U-Net (Conv Post)\n0 FEA Calls"),
        ("RL_UNet_Pure_0FEA", "4. RL U-Net (Pure 0-FEA)\n0 FEA Calls"),
        ("RL_UNet_OC5", "5. RL U-Net (OC-5 Refinement)\n5 Fast FEA Steps")
    ]

    fig = plt.figure(figsize=(19, 12), dpi=220)
    gs = gridspec.GridSpec(4, 5, hspace=0.35, wspace=0.15)

    for r_idx, (c, row_title) in enumerate(selected_cases):
        for col_idx, (m_key, col_title) in enumerate(col_methods):
            ax = fig.add_subplot(gs[r_idx, col_idx])
            m_res = c["methods"][m_key]
            density = m_res["density"]

            # Inverted grayscale (1=black solid, 0=white void)
            ax.imshow(1.0 - density, cmap="gray", vmin=0, vmax=1, aspect="equal", interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])

            # Title on top row
            if r_idx == 0:
                ax.set_title(col_title, fontsize=10, fontweight="bold", pad=8)

            # Left row title
            if col_idx == 0:
                ax.set_ylabel(row_title, fontsize=9.5, fontweight="bold", labelpad=8)

            # Ratio & FoS & Badge Text
            ratio = m_res["fea_ratio"]
            fos = m_res["fos_yield"]
            lam = m_res["lambda_1"]
            is_pass = m_res["all_pass"]
            badge_text = m_res["status_badge"]

            # Concise sub-caption
            if m_key == "SIMP_80":
                caption = f"$C^*={m_res['compliance']:.1f}$ | FoS={fos:.2f} | λ₁={lam:.2f}\n[OPTIMAL GROUND TRUTH]"
                cap_color = "#1B5E20"
                box_bg = "#E8F5E9"
            else:
                ratio_str = f"{ratio:.2f}×" if ratio < 10.0 else f"{ratio:.0f}×"
                status_short = "PASS (STABLE)" if is_pass else "CAN BREAK"
                caption = f"$C/C^*={ratio_str}$ | FoS={fos:.2f} | λ₁={lam:.2f}\n[{status_short}]"
                cap_color = "#1B5E20" if is_pass else "#B71C1C"
                box_bg = "#E8F5E9" if is_pass else "#FFEBEE"

            ax.text(
                0.5, -0.15, caption, transform=ax.transAxes,
                fontsize=8.5, fontweight="bold", ha="center", va="top",
                color=cap_color,
                bbox=dict(boxstyle="round,pad=0.3", facecolor=box_bg, edgecolor=cap_color, lw=1.2)
            )

    fig.suptitle(
        "Publication Gallery: Structural Topology Optimization Comparison Across Unseen Parametric Test Cases\n"
        "(Green: STABLE Satisfying All 5 Structural Constraints | Red: FAIL Violating Mechanism/Hinge/Buckling)",
        fontsize=13.5, fontweight="bold", y=0.99
    )

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    print(f"[Saved Figure 4] {output_path}")


# =============================================================================
# 7. MAIN EXECUTION PIPELINE
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Evaluate 24 Parametric Variations across 6 Methods")
    parser.add_argument("--max_cases", type=int, default=None, help="Optional limit on number of cases to evaluate (for testing)")
    args = parser.parse_args()

    print("=" * 80)
    print("  PAPER PARAMETRIC VARIATIONS BENCHMARK: 24 UNSEEN ENGINEERING TEST CASES")
    print("  Comparing: SIMP_80 vs Base_UNet_Naive vs Base_UNet_ConvPost vs")
    print("             RL_UNet_Pure_0FEA vs RL_UNet_OC2 vs RL_UNet_OC5")
    print("=" * 80)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    # Load model checkpoints
    ckpt_base_path = "checkpoints/best_unet.pth"
    ckpt_rl_path = "checkpoints/best_unet_rl.pth"

    assert os.path.exists(ckpt_base_path), f"Checkpoint not found: {ckpt_base_path}"
    assert os.path.exists(ckpt_rl_path), f"Checkpoint not found: {ckpt_rl_path}"

    print(f"\n[Loading Base Model] {ckpt_base_path}")
    model_base = TopoUNet(in_channels=6, out_channels=1)
    ckpt_b = torch.load(ckpt_base_path, map_location=device)
    model_base.load_state_dict(ckpt_b['model_state_dict'] if 'model_state_dict' in ckpt_b else ckpt_b)
    model_base.to(device)
    model_base.eval()

    print(f"[Loading RL Model] {ckpt_rl_path}")
    model_rl = TopoUNet(in_channels=6, out_channels=1)
    ckpt_r = torch.load(ckpt_rl_path, map_location=device)
    model_rl.load_state_dict(ckpt_r['model_state_dict'] if 'model_state_dict' in ckpt_r else ckpt_r)
    model_rl.to(device)
    model_rl.eval()

    # Precompute FEA mesh and sensitivity filter once
    nelx, nely = 120, 60
    print("\n[Precomputing FEA Mesh & Bourdin Filter] nelx=120, nely=60, rmin=1.5...")
    edofMat, iK, jK, H, Hs = precompute_mesh_and_filter(nelx, nely, rmin=1.5)

    # 1. Define 24 Unseen Test Cases
    cases = define_24_parametric_cases(nelx=nelx, nely=nely)
    if args.max_cases is not None and args.max_cases > 0:
        cases = cases[:args.max_cases]
        print(f"[Smoke Test Mode] Restricting evaluation to first {len(cases)} cases.")
    print(f"[Generated Cases] Total defined: {len(cases)} test cases across 4 suites.")

    # 2. Confirm Independence from Training Dataset
    indep_results = verify_dataset_independence(cases, dataset_path="topo_dataset_3000.npz")

    # 3. Evaluate All Methods on All 24 Cases
    print("-" * 80)
    print("  RUNNING COMPREHENSIVE STRUCTURAL EVALUATION ACROSS ALL 24 CASES")
    print("-" * 80)

    evaluated_cases = []
    t_start_all = time.time()

    for idx, c in enumerate(cases, 1):
        t_case_0 = time.time()
        print(f"\n>>> [{idx:02d}/24] Evaluating: {c['case_id']} ({c['suite']})")
        print(f"    Description: {c['desc']}")
        print(f"    Target Vf: {c['volfrac']:.2f}")

        res = evaluate_case_all_methods(
            case_info=c,
            model_base=model_base,
            model_rl=model_rl,
            device=device,
            edofMat=edofMat, iK=iK, jK=jK, H=H, Hs=Hs,
            force_real_N=1500.0
        )
        evaluated_cases.append(res)
        t_case_elapsed = time.time() - t_case_0

        m_dict = res["methods"]
        print(f"    Results for {c['case_id']}:")
        print(f"      - SIMP_80:          C* = {m_dict['SIMP_80']['compliance']:.2f} | Time = {m_dict['SIMP_80']['time_total_ms']:.0f} ms | Status = {m_dict['SIMP_80']['status_badge']}")
        print(f"      - Base_UNet_Naive:  C/C* = {m_dict['Base_UNet_Naive']['fea_ratio']:.2f}x | Dice = {m_dict['Base_UNet_Naive']['dice']:.3f} | FoS = {m_dict['Base_UNet_Naive']['fos_yield']:.2f} | Status = {m_dict['Base_UNet_Naive']['status_badge']}")
        print(f"      - Base_UNet_Conv:   C/C* = {m_dict['Base_UNet_ConvPost']['fea_ratio']:.2f}x | Dice = {m_dict['Base_UNet_ConvPost']['dice']:.3f} | FoS = {m_dict['Base_UNet_ConvPost']['fos_yield']:.2f} | Status = {m_dict['Base_UNet_ConvPost']['status_badge']}")
        print(f"      - RL_UNet_0FEA:     C/C* = {m_dict['RL_UNet_Pure_0FEA']['fea_ratio']:.2f}x | Dice = {m_dict['RL_UNet_Pure_0FEA']['dice']:.3f} | FoS = {m_dict['RL_UNet_Pure_0FEA']['fos_yield']:.2f} | Status = {m_dict['RL_UNet_Pure_0FEA']['status_badge']}")
        print(f"      - RL_UNet_OC2:      C/C* = {m_dict['RL_UNet_OC2']['fea_ratio']:.2f}x | Dice = {m_dict['RL_UNet_OC2']['dice']:.3f} | FoS = {m_dict['RL_UNet_OC2']['fos_yield']:.2f} | Status = {m_dict['RL_UNet_OC2']['status_badge']}")
        print(f"      - RL_UNet_OC5:      C/C* = {m_dict['RL_UNet_OC5']['fea_ratio']:.2f}x | Dice = {m_dict['RL_UNet_OC5']['dice']:.3f} | FoS = {m_dict['RL_UNet_OC5']['fos_yield']:.2f} | Status = {m_dict['RL_UNet_OC5']['status_badge']}")
        print(f"    Case completed in {t_case_elapsed:.1f} s")

    total_eval_time_s = time.time() - t_start_all
    print(f"\n[Completed All 24 Cases] Total elapsed time: {total_eval_time_s / 60.0:.2f} minutes.")

    # 4. Compute Statistical Summaries (Per Suite & Overall)
    method_keys = ["SIMP_80", "Base_UNet_Naive", "Base_UNet_ConvPost", "RL_UNet_Pure_0FEA", "RL_UNet_OC2", "RL_UNet_OC5"]

    suites_info = [
        ("suite_1_loads", "Suite 1: Loading Condition Variations"),
        ("suite_2_supports", "Suite 2: Support Position Variations"),
        ("suite_3_angles", "Suite 3: Load Angle Variations"),
        ("suite_4_vfs", "Suite 4: Volume Fraction Variations")
    ]

    per_suite_summaries = {}
    for s_key, s_name in suites_info:
        s_cases = [c for c in evaluated_cases if c["suite_key"] == s_key]
        per_suite_summaries[s_key] = {
            "suite_name": s_name,
            "metrics": compute_group_summary(s_cases, method_keys)
        }

    overall_summary = compute_group_summary(evaluated_cases, method_keys)

    # 5. Build Clean JSON-Serializable Report
    json_report = {
        "metadata": {
            "title": "Comprehensive 24-Case Parametric Variation Structural Evaluation",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "device": str(device),
            "num_cases": len(evaluated_cases),
            "checkpoints": {
                "base_unet": ckpt_base_path,
                "rl_unet": ckpt_rl_path
            },
            "independence_check": indep_results,
            "total_elapsed_time_s": total_eval_time_s
        },
        "overall_summary": overall_summary,
        "per_suite_summary": per_suite_summaries,
        "per_case_records": []
    }

    for c in evaluated_cases:
        case_rec = {
            "case_id": c["case_id"],
            "suite": c["suite"],
            "suite_key": c["suite_key"],
            "axis_label": c["axis_label"],
            "axis_val": c["axis_val"],
            "desc": c["desc"],
            "volfrac": c["volfrac"],
            "methods": {}
        }
        for m_key in method_keys:
            m_res = c["methods"][m_key]
            case_rec["methods"][m_key] = {
                "compliance": float(m_res["compliance"]),
                "c_star": float(m_res["c_star"]),
                "fea_ratio": float(m_res["fea_ratio"]),
                "dice": float(m_res["dice"]),
                "fos_yield": float(m_res["fos_yield"]),
                "lambda_1": float(m_res["lambda_1"]),
                "actual_vf": float(m_res["actual_vf"]),
                "vf_err": float(m_res["vf_err"]),
                "is_connected": bool(m_res["is_connected"]),
                "stiff_pass": bool(m_res["stiff_pass"]),
                "yield_pass": bool(m_res["yield_pass"]),
                "buckle_pass": bool(m_res["buckle_pass"]),
                "volume_pass": bool(m_res["volume_pass"]),
                "all_pass": bool(m_res["all_pass"]),
                "status_badge": m_res["status_badge"],
                "time_gpu_ms": float(m_res["time_gpu_ms"]),
                "time_post_ms": float(m_res["time_post_ms"]),
                "time_total_ms": float(m_res["time_total_ms"])
            }
        json_report["per_case_records"].append(case_rec)

    json_path = "checkpoints/paper_parametric_24_report.json"
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, "w") as f:
        json.dump(json_report, f, indent=2)
    print(f"\n[Saved JSON Report] {json_path}")

    # 6. Generate Publication Figures
    plot_paper_fig3_parametric_sweeps(evaluated_cases, output_path="images/paper_fig3_parametric_sweeps.png")
    plot_paper_fig4_parametric_gallery(evaluated_cases, output_path="images/paper_fig4_parametric_gallery.png")

    # 7. Print Publication Summary Tables
    print("\n" + "=" * 105)
    print("  OVERALL STRUCTURAL PERFORMANCE SUMMARY ACROSS ALL 24 UNSEEN PARAMETRIC TEST CASES")
    print("=" * 105)
    headers = f"{'Method':<20} | {'Compliance Ratio (C/C*)':<23} | {'Dice (vs SIMP)':<15} | {'Yield FoS':<11} | {'Buckle Lam1':<11} | {'Pass Rate':<10} | {'Latency':<8}"
    subheaders = f"{'':<20} | {'Mean +/- SD':<14} {'Median':<8} | {'Mean +/- SD':<15} | {'Median':<11} | {'Median':<11} | {'All Pass %':<10} | {'Total ms':<8}"
    print(headers)
    print(subheaders)
    print("-" * 105)

    for m_key in method_keys:
        m_sum = overall_summary[m_key]
        r = m_sum["fea_ratio"]
        d = m_sum["dice"]
        f = m_sum["fos_yield"]
        l = m_sum["lambda_1"]
        p = m_sum["constraints_pass_pct"]
        t = m_sum["latency_ms"]

        r_str = f"{r['mean']:.2f} +/- {r['sd']:.2f}"
        d_str = f"{d['mean']:.3f} +/- {d['sd']:.3f}"
        line = f"{m_key:<20} | {r_str:<14} {r['median']:<8.2f} | {d_str:<15} | {f['median']:<11.2f} | {l['median']:<11.2f} | {p['all_constraints_pct']:<10.1f}% | {t['total_mean']:<8.1f}"
        print(line)

    print("=" * 105)
    print("\n[Done] All parametric variations evaluated, reports generated, figures saved cleanly.\n")


if __name__ == "__main__":
    main()
