"""
make_ppt.py
Builds a clean, spacious 15-slide presentation (1 clear idea per slide,
large readable typography, standalone equations, and full-size original visuals).

    pip install python-pptx matplotlib pillow numpy torch
    python make_ppt.py
"""

import os
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

import generate_ppt_visuals

BASE = os.path.dirname(os.path.abspath(__file__))

# Clean human typography (matching topo_opti_project.pdf)
TITLE_FONT = "Georgia"
BODY_FONT = "Calibri"

# Restrained, uncluttered palette
BG_CANVAS    = RGBColor(250, 251, 253)  # #FAFBFD crisp off-white
WHITE        = RGBColor(255, 255, 255)
INK          = RGBColor(17, 24, 39)     # #111827 navy charcoal
BODY_INK     = RGBColor(31, 41, 55)     # #1F2937 body text
MUTED        = RGBColor(100, 116, 139)  # #64748B captions
BLUE         = RGBColor(30, 64, 175)    # #1E40AF accent blue
BLUE_TINT    = RGBColor(239, 246, 255)  # #EFF6FF soft blue fill
SLATE_TINT   = RGBColor(243, 246, 250)  # #F3F6FA soft equation fill
BORDER       = RGBColor(224, 231, 240)  # #E0E7F0 subtle hairline border
GREEN        = RGBColor(22, 101, 52)    # #166534 pass accent
GREEN_TINT   = RGBColor(240, 253, 244)
RED          = RGBColor(153, 27, 27)    # #991B1B fail accent
RED_TINT     = RGBColor(254, 242, 242)

TOTAL_SLIDES = 15

# Generate standalone equations & diagrams only if missing
if not os.path.exists(os.path.join(BASE, "images", "ppt_assets", "eq_rl_total.png")):
    generate_ppt_visuals.build_all_visuals()

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]
slide_no = 0


def _zero_margins(tf):
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0


def _set_bg(slide, color=BG_CANVAS):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def style(run_or_par, size, color=BODY_INK, bold=False, italic=False, font_name=BODY_FONT):
    f = run_or_par.font
    f.name = font_name
    f.size = Pt(size)
    f.color.rgb = color
    f.bold = bold
    f.italic = italic


def add_card(s, left, top, width, height, fill=WHITE, border=BORDER, accent_left=None):
    """Flat, minimal container card (no heavy shadows) to frame content cleanly."""
    card = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
                              Inches(left), Inches(top), Inches(width), Inches(height))
    card.adjustments[0] = 0.02
    card.shadow.inherit = False
    card.fill.solid()
    card.fill.fore_color.rgb = fill
    if border:
        card.line.color.rgb = border
        card.line.width = Pt(0.9)
    else:
        card.line.fill.background()

    if accent_left:
        bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE,
                                 Inches(left), Inches(top + 0.06),
                                 Inches(0.055), Inches(max(0.1, height - 0.12)))
        bar.shadow.inherit = False
        bar.fill.solid()
        bar.fill.fore_color.rgb = accent_left
        bar.line.fill.background()
    return card


def new_slide(title, subtitle=None):
    global slide_no
    slide_no += 1
    s = prs.slides.add_slide(BLANK)
    _set_bg(s)

    tb = s.shapes.add_textbox(Inches(0.65), Inches(0.35), Inches(12.0), Inches(0.52))
    _zero_margins(tb.text_frame)
    p = tb.text_frame.paragraphs[0]
    p.text = title
    style(p, 25, INK, bold=True, font_name=TITLE_FONT)

    rule = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.65), Inches(0.92), Inches(0.9), Inches(0.045))
    rule.shadow.inherit = False
    rule.fill.solid()
    rule.fill.fore_color.rgb = BLUE
    rule.line.fill.background()

    if subtitle:
        sb = s.shapes.add_textbox(Inches(1.68), Inches(0.83), Inches(11.0), Inches(0.30))
        _zero_margins(sb.text_frame)
        sp = sb.text_frame.paragraphs[0]
        sp.text = subtitle
        style(sp, 13.5, MUTED, italic=True)

    ft = s.shapes.add_textbox(Inches(11.8), Inches(7.10), Inches(0.9), Inches(0.25))
    _zero_margins(ft.text_frame)
    fp = ft.text_frame.paragraphs[0]
    fp.text = f"{slide_no} / {TOTAL_SLIDES}"
    fp.alignment = PP_ALIGN.RIGHT
    style(fp, 11, MUTED)
    return s


def add_text(s, left, top, width, height, items, size=15, gap=10, default_color=BODY_INK):
    tb = s.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    _zero_margins(tf)
    tf.word_wrap = True

    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)

        if isinstance(item, tuple):
            lead, body = item[0], item[1]
            lead_col = item[2] if len(item) > 2 else INK
            r1 = p.add_run(); r1.text = lead
            style(r1, size, lead_col, bold=True)
            r2 = p.add_run(); r2.text = body
            style(r2, size, default_color)
        elif item.startswith("# "):
            r = p.add_run(); r.text = item[2:]
            style(r, size + 2, BLUE, bold=True)
            p.space_after = Pt(max(4, gap - 3))
        elif item.startswith("- "):
            r = p.add_run(); r.text = "•  " + item[2:]
            style(r, size, default_color)
        else:
            r = p.add_run(); r.text = item
            style(r, size, default_color)
    return tb


def add_picture(s, rel_path, left, top, max_w, max_h, caption=None, frame=True):
    pad = 0.10 if frame else 0.0
    cap_space = 0.36 if caption else 0.0
    if frame:
        add_card(s, left, top, max_w, max_h, fill=WHITE, border=BORDER)

    avail_w = max_w - 2 * pad
    avail_h = max_h - 2 * pad - cap_space
    full_path = os.path.join(BASE, rel_path)

    if os.path.exists(full_path):
        with Image.open(full_path) as im:
            iw, ih = im.size
        aspect = iw / max(ih, 1)
        w_in = avail_w
        h_in = w_in / aspect
        if h_in > avail_h:
            h_in = avail_h
            w_in = h_in * aspect

        px = left + pad + (avail_w - w_in) / 2.0
        py = top + pad + (avail_h - h_in) / 2.0
        s.shapes.add_picture(full_path, Inches(px), Inches(py), width=Inches(w_in), height=Inches(h_in))

    if caption:
        cb = s.shapes.add_textbox(Inches(left + 0.14), Inches(top + max_h - 0.34), Inches(max_w - 0.28), Inches(0.30))
        _zero_margins(cb.text_frame)
        cb.text_frame.word_wrap = True
        cp = cb.text_frame.paragraphs[0]
        cp.text = caption
        cp.alignment = PP_ALIGN.CENTER
        style(cp, 11.5, MUTED, italic=True)


def add_eq_row(s, left, top, width, height, title, eq_rel_path, explanation, accent=BLUE):
    """Wide, airy horizontal equation card: standalone equation on left, plain English on right."""
    add_card(s, left, top, width, height, fill=WHITE, border=BORDER, accent_left=accent)

    # Label top-left
    lb = s.shapes.add_textbox(Inches(left + 0.22), Inches(top + 0.12), Inches(width - 0.4), Inches(0.28))
    _zero_margins(lb.text_frame)
    lp = lb.text_frame.paragraphs[0]
    lp.text = title
    style(lp, 13.5, accent, bold=True)

    # Equation image on left ~58%
    eq_w = width * 0.56
    add_picture(s, eq_rel_path, left + 0.22, top + 0.44, eq_w, height - 0.56, frame=False)

    # Vertical hairline divider
    div = s.shapes.add_shape(MSO_SHAPE.RECTANGLE,
                             Inches(left + eq_w + 0.36), Inches(top + 0.44),
                             Inches(0.015), Inches(height - 0.58))
    div.shadow.inherit = False
    div.fill.solid(); div.fill.fore_color.rgb = BORDER; div.line.fill.background()

    # Plain-English explanation on right
    ex_left = left + eq_w + 0.54
    ex_w = width - eq_w - 0.72
    add_text(s, ex_left, top + 0.48, ex_w, height - 0.58, [explanation], size=13.5, gap=4)


def add_eq_box(s, left, top, width, height, title, eq_rel_path, note=None, accent=BLUE):
    """Compact standalone equation box with generous vertical spacing."""
    add_card(s, left, top, width, height, fill=SLATE_TINT, border=BORDER, accent_left=accent)
    lb = s.shapes.add_textbox(Inches(left + 0.18), Inches(top + 0.08), Inches(width - 0.28), Inches(0.26))
    _zero_margins(lb.text_frame)
    lp = lb.text_frame.paragraphs[0]
    lp.text = title
    style(lp, 12.0, accent, bold=True)

    note_h = 0.42 if note else 0.06
    add_picture(s, eq_rel_path, left + 0.16, top + 0.36, width - 0.28, height - 0.40 - note_h, frame=False)

    if note:
        nb = s.shapes.add_textbox(Inches(left + 0.18), Inches(top + height - 0.42), Inches(width - 0.28), Inches(0.38))
        _zero_margins(nb.text_frame)
        nb.text_frame.word_wrap = True
        np_ = nb.text_frame.paragraphs[0]
        np_.text = note
        style(np_, 11.2, MUTED)


def add_table(s, left, top, width, headers, rows, size=13, col_widths=None,
              highlight_rows=None, row_h=0.46):
    highlight_rows = set(highlight_rows or [])
    shape = s.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top),
                               Inches(width), Inches(row_h * (len(rows) + 1)))
    t = shape.table
    if col_widths:
        for i, w in enumerate(col_widths):
            t.columns[i].width = Inches(w)

    for c, h in enumerate(headers):
        cell = t.cell(0, c)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.10); cell.margin_right = Inches(0.10)
        cell.fill.solid(); cell.fill.fore_color.rgb = INK
        p = cell.text_frame.paragraphs[0]
        p.text = h
        style(p, size, WHITE, bold=True)

    for r, row in enumerate(rows, start=1):
        is_hi = r in highlight_rows
        for c, val in enumerate(row):
            cell = t.cell(r, c)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.10); cell.margin_right = Inches(0.10)
            cell.fill.solid()
            cell.fill.fore_color.rgb = GREEN_TINT if is_hi else (WHITE if r % 2 else SLATE_TINT)
            p = cell.text_frame.paragraphs[0]
            p.text = str(val)
            style(p, size, GREEN if (is_hi and c > 0) else (INK if is_hi else BODY_INK), bold=is_hi)


def notes(s, txt):
    s.notes_slide.notes_text_frame.text = txt


# ==============================================================================
# SLIDE 1: Clean, Spacious Title Slide (Zero Clutter — like topo_opti_project.pdf)
# ==============================================================================
slide_no += 1
s = prs.slides.add_slide(BLANK)
_set_bg(s)

tb = s.shapes.add_textbox(Inches(1.1), Inches(1.75), Inches(11.1), Inches(1.8))
_zero_margins(tb.text_frame)
tb.text_frame.word_wrap = True
p = tb.text_frame.paragraphs[0]
p.alignment = PP_ALIGN.CENTER
r1 = p.add_run(); r1.text = "Real-Time 2D Structural\n"
style(r1, 40, INK, bold=True, font_name=TITLE_FONT)
r2 = p.add_run(); r2.text = "Topology Optimization"
style(r2, 40, BLUE, bold=True, font_name=TITLE_FONT)

bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(6.05), Inches(3.75), Inches(1.2), Inches(0.06))
bar.shadow.inherit = False
bar.fill.solid(); bar.fill.fore_color.rgb = BLUE; bar.line.fill.background()

sb = s.shapes.add_textbox(Inches(1.8), Inches(4.02), Inches(9.7), Inches(0.85))
_zero_margins(sb.text_frame)
sb.text_frame.word_wrap = True
sp = sb.text_frame.paragraphs[0]
sp.alignment = PP_ALIGN.CENTER
sp.text = "Matching 80-Step Classical SIMP Accuracy in Milliseconds\nvia Physics-Induced U-Net & Online FEA Reinforcement Learning"
style(sp, 17, MUTED)

# Clean team block at bottom-left
add_text(s, 0.75, 5.45, 5.5, 1.55, [
    "Aditya Amodkar  (ce23btech11004)",
    "Ayush Dhakad  (ce23btech11010)",
    "Pushpraj Singh Khichi  (ce23btech11043)",
    "Vedant Gupta  (ce23btech11059)",
], size=13.5, gap=5, default_color=MUTED)
notes(s, "Clean opening slide: introduce the team and state our one-sentence goal — replacing 80 sequential FEA iterations with a single physics-induced neural forward pass.")


# ==============================================================================
# SLIDE 2: Why We Did This — The Bottleneck of Classical SIMP
# ==============================================================================
s = new_slide(
    "Why We Did This: Classical SIMP Is Too Slow",
    "Great mechanical accuracy, but 80 sequential FEA solves block interactive design."
)

# Left: 3 crisp bullets + 1 big highlight card
add_text(s, 0.65, 1.45, 4.9, 3.0, [
    ("The Problem: ", "Classical SIMP starts from a gray block and carves away low-stress material step by step."),
    ("The Bottleneck: ", "Every iteration solves a 14,762-DOF sparse matrix system (KU = F) — repeated 80 times in a row."),
    ("Our Objective: ", "Not to beat SIMP's optimality, but to match its mechanical safety orders of magnitude faster."),
], size=15.5, gap=16)

add_card(s, 0.65, 4.85, 4.9, 1.75, fill=BLUE_TINT, border=BORDER, accent_left=BLUE)
add_text(s, 0.90, 5.02, 4.45, 1.45, [
    ("Classical SIMP (80 iter):  ", "18 – 38 s  on 12-core CPU", RED),
    ("Our TopoUNet (0-FEA):  ", "10 – 28 ms  on GPU (>800×)", GREEN),
    ("Hybrid (+5 OC polish):  ", "4.17 s  (97% pass, 1.02× C*)", BLUE),
], size=14.5, gap=10)

# Right: ONE large, spacious workflow diagram
add_picture(
    s, "images/ppt_assets/fig_simp_vs_unet_loop.png",
    5.85, 1.35, 6.85, 5.30,
    caption="80 sequential FEA loops vs. 1 forward pass on GPU."
)
notes(s, "Keep this simple: SIMP is our gold-standard reference, but solving KU=F 80 times sequentially takes 18-38 seconds per beam. Our goal is comparable accuracy in milliseconds.")


# ==============================================================================
# SLIDE 3: The Core Physics Equations (Clean, Separate, Easy to Read)
# ==============================================================================
s = new_slide(
    "The Core Physics Behind SIMP (Ground Truth)",
    "Every equation shown separately with what it physically controls."
)

add_eq_row(
    s, 0.65, 1.30, 12.03, 1.25,
    "1. SIMP Material Penalization Law",
    "images/ppt_assets/eq_simp_law.png",
    "Each element has density ρ_e in [0, 1]. Setting p = 3 penalizes gray values so bars converge cleanly to solid (1) or void (0)."
)
add_eq_row(
    s, 0.65, 2.72, 12.03, 1.25,
    "2. Linear Elasticity Equilibrium (FEA Solve)",
    "images/ppt_assets/eq_simp_fea.png",
    "Solved 80 times per beam on a 120 × 60 Q4 mesh (7,200 elements, 14,762 DOFs) to compute nodal displacements U."
)
add_eq_row(
    s, 0.65, 4.14, 12.03, 1.25,
    "3. Minimum Compliance Objective",
    "images/ppt_assets/eq_simp_comp.png",
    "Minimizing compliance C maximizes overall stiffness while keeping total material equal to target volume fraction Vf."
)
add_eq_row(
    s, 0.65, 5.56, 12.03, 1.25,
    "4. In-Plane Euler Buckling Check",
    "images/ppt_assets/eq_buckling.png",
    "Eigenvalue check using geometric stiffness K_G: a critical buckling factor λ_1 ≥ 1.0 confirms the truss will not buckle.",
    accent=GREEN
)
notes(s, "Walk calmly through the four core physics equations: material law, KU=F solved 80 times, compliance minimization under volume budget Vf, and the buckling safety check lambda_1 >= 1.")


# ==============================================================================
# SLIDE 4: Phase 1 Dataset — 3,000 Verified Beams & 6-Channel Input
# ==============================================================================
s = new_slide(
    "Phase 1: Dataset of 3,000 Verified SIMP Beams",
    "Each beam is encoded as a 6-channel (60 × 120) tensor with strict zero train/test overlap."
)

# Top-Left: 3 clean short bullets
add_text(s, 0.65, 1.32, 6.0, 1.85, [
    ("3,000 Ground-Truth Beams: ", "40% canonical (Cantilever, MBB, Bridge) + 60% random supports & 1–3 angled point loads."),
    ("6 Input Channels: ", "Domain mask, X/Y supports, X/Y point loads, and target volume fraction Vf in [0.22, 0.55]."),
    ("Strict Splits: ", "2,550 train / 450 held-out test + 24 brand-new parametric cases (0 overlap)."),
], size=14.0, gap=9)

# Top-Right: Clean standalone Nodal-to-Element Averaging equation
add_eq_box(
    s, 6.90, 1.30, 5.78, 1.72,
    "Corner-Node Averaging: (61×121) Nodes → (60×120) Pixels",
    "images/ppt_assets/eq_nodal_avg.png",
    note="Each Q4 pixel averages its 4 corner nodes (weight 0.25) so boundary pins align with densities."
)

# Bottom: ONE large, clean original training pair image!
add_picture(
    s, "images/sample_000.png",
    0.65, 3.22, 12.03, 3.72,
    caption="Original training pair (Sample #000): boundary conditions & load specification → converged 80-iter SIMP target."
)
notes(s, "We generated 3,000 converged 80-step SIMP beams. Forces and pins live on corner nodes, so each element pixel averages its 4 corners into a 6-channel input tensor.")


# ==============================================================================
# SLIDE 5: What Is a U-Net & How Does Ours Look?
# ==============================================================================
s = new_slide(
    "What Is a U-Net, and How Does Ours Look?",
    "Encoder zooms out for global load paths; decoder zooms in; skip connections keep bar edges sharp."
)

# Full-slide clean, huge visual diagram!
add_picture(
    s, "images/ppt_assets/fig_what_is_unet_visual.png",
    0.65, 1.32, 12.03, 5.55,
    caption="Left: 4-scale TopoUNet (8.74M parameters) with 8×16 bottleneck self-attention. Right: Inside one ResFiLM block."
)
notes(s, "Use this single clean diagram to explain U-Net visually: left path zooms out to see global load paths, bottom 8x16 attention links distant loads to pins, right path rebuilds the grid, and red dashed skip connections copy crisp edges across.")


# ==============================================================================
# SLIDE 6: Adding Physics Inside TopoUNet — What φ, γ, β, and μ Do
# ==============================================================================
s = new_slide(
    "Adding Physics Inside the U-Net: What φ, γ, β & μ Do",
    "Plain image CNNs see 99.9% zeros on point loads — these three layers inject continuum mechanics."
)

add_eq_row(
    s, 0.65, 1.42, 12.03, 1.62,
    "1. Green's Potentials φ  (Physics Feature Stem: 6 → 12 Channels)",
    "images/ppt_assets/eq_greens.png",
    "Point loads touch only 1–2 pixels. Blurring supports & loads with Gaussian kernels (σ = 9, 21) spreads smooth distance fields so even shallow 3×3 filters see distant forces."
)
add_eq_row(
    s, 0.65, 3.24, 12.03, 1.62,
    "2. FiLM Conditioning γ & β  (Automatic Bar-Thickness Dials)",
    "images/ppt_assets/eq_film.png",
    "A small MLP reads [Vf, 1−Vf, ||F||] and predicts scale γ and shift β for every channel. For low Vf they slim every bar down; for high Vf they thicken them automatically.",
    accent=BLUE
)
add_eq_row(
    s, 0.65, 5.06, 12.03, 1.62,
    "3. Sigmund Filter + Newton Shift μ  (Exact Volume Conservation)",
    "images/ppt_assets/eq_vol_proj.png",
    "A fixed r_min = 1.5 conical filter removes checkerboards. Then 6 differentiable Newton steps solve for offset μ so mean predicted density equals Vf exactly (ΔVf = 0.000).",
    accent=GREEN
)
notes(s, "Explain each symbol clearly in plain English: phi spreads sparse point loads across the beam, gamma and beta act like volume dials for bar thickness, and mu shifts the sigmoid so total mass equals Vf exactly.")


# ==============================================================================
# SLIDE 7: Stage 1 Supervised Physics Training (~16 ms Inference)
# ==============================================================================
s = new_slide(
    "Stage 1 Training: Physics Loss & 16 ms Single-Pass Speed",
    "Trained 50 epochs on an RTX 3050 laptop GPU (4 GB VRAM) → 0.825 Validation Dice."
)

# Left: 2 clean separated equations + 3 short bullets
add_eq_box(
    s, 0.65, 1.35, 5.45, 1.55,
    "1. Mechanical Importance Weight Map (W_mech)",
    "images/ppt_assets/eq_w_mech.png",
    note="Upweights support/load anchors and high strain-energy paths e_e."
)
add_eq_box(
    s, 0.65, 3.10, 5.45, 1.55,
    "2. SIMP Cubic Stiffness, Edge & Volume Terms",
    "images/ppt_assets/eq_stage1_physics.png",
    note="Paired with weighted BCE + eroded Dice to match p=3 stiffness & crisp edges."
)
add_card(s, 0.65, 4.90, 5.45, 1.65, fill=BLUE_TINT, border=BORDER, accent_left=BLUE)
add_text(s, 0.88, 5.05, 5.05, 1.35, [
    ("Validation Dice: ", "0.825  (looks visually sharp on screen)"),
    ("GPU Speed: ", "~16 ms per beam (>1,000× faster than SIMP)"),
    ("Next Question: ", "Do these beams actually survive real FEA loads?"),
], size=14.0, gap=8)

# Right: ONE large original validation comparison
add_picture(
    s, "images/unet_vs_simp_summary.png",
    6.35, 1.35, 6.33, 5.20,
    caption="Held-out validation beams (#132 & #733): ~16 ms inference matching SIMP stiffness."
)
notes(s, "Stage 1 reached 0.825 Dice in 16 milliseconds. It looked solved visually — until we tested 100 unseen predictions under real FEA stress and buckling checks.")


# ==============================================================================
# SLIDE 8: What Went Wrong First — High Dice Still Broke 38% of Beams
# ==============================================================================
s = new_slide(
    "Diagnosis: Why 0.825 Pixel Accuracy Still Failed 38% of FEA",
    "Auditing 100 unseen beams under 1,500 N steel load showed pixel overlap ≠ structural safety."
)

# Top-Left: Simple crisp 4-row pass rate table
add_table(
    s, 0.65, 1.32, 5.75,
    ["100-Sample FEA Audit (1,500 N Steel)", "Baseline", "+ Fix 1"],
    [
        ["Load-to-support connected", "98%", "99%"],
        ["Stiffness parity (C / C* ≤ 2.5)", "63%", "84%"],
        ["Yield & Buckling safe (FoS, λ_1 ≥ 1)", "76% / 80%", "88% / 87%"],
        ["Overall Stable (All 4 checks)", "62%", "81%"],
    ],
    size=13.0, col_widths=[3.45, 1.15, 1.15], highlight_rows=[4], row_h=0.44
)

# Top-Right: Short plain-English diagnosis card
add_card(s, 6.68, 1.32, 6.00, 2.22, fill=WHITE, border=BORDER, accent_left=RED)
add_text(s, 6.92, 1.46, 5.55, 1.95, [
    ("Fix 1 — Physics Binarization (Zero Retraining): ", "Locking solid anchor pads, bridging corner hinges, and Top-K exact Vf raised stability 62% → 81%.", GREEN),
    ("Why 19% Still Failed: ", "Post-processing cannot invent missing thin internal web struts (#4 below) — the network itself must feel FEA stress.", RED),
], size=13.5, gap=12)

# Bottom: ONE clean, large 4-failure-modes visual!
add_picture(
    s, "images/ppt_assets/fig_failure_modes_visual.png",
    0.65, 3.82, 12.03, 3.05,
    caption="The 4 mechanical failure modes uncovered by FEA: Fix 1 resolves #1–#3; Stage 2 RL resolves #4."
)
notes(s, "This is our key scientific discovery. A single missing pixel at a load pad barely hurts Dice, but causes structural collapse. Fix 1 jumped stability from 62% to 81%, leaving missing internal bracing struts to solve in Stage 2.")


# ==============================================================================
# SLIDE 9: Stage 2 Fix — Putting a Live FEA Critic Inside Training (RL)
# ==============================================================================
s = new_slide(
    "Stage 2 Fix: Live Sparse FEA Critic Inside Training (RL)",
    "6 epochs of closed-loop fine-tuning so the U-Net learns to restore missing internal struts."
)

# Left: ONE large, clear RL closed-loop diagram
add_picture(
    s, "images/ppt_assets/fig_simp_judge_rl_loop.png",
    0.65, 1.35, 5.90, 5.45,
    caption="8 parallel CPU threads run Q4 FEA solves live during training (~850 MB VRAM)."
)

# Right: 2 clean separated equations + 1 short summary card
add_eq_box(
    s, 6.80, 1.35, 5.88, 1.68,
    "1. Virtual 0.06 Floor & Self-Adjoint FEA Gradient",
    "images/ppt_assets/eq_rl_grad.png",
    note="Clamping to 0.06 lets missing bars feel virtual strain so ∂C/∂ρ grows them back."
)
add_eq_box(
    s, 6.80, 3.22, 5.88, 1.68,
    "2. Compliance-Ratio Reward (R_i) & Advantage (A_i)",
    "images/ppt_assets/eq_rl_reward.png",
    note="Amplifies gradient updates up to 3.5× on weak/high-compliance beams."
)
add_card(s, 6.80, 5.10, 5.88, 1.70, fill=BLUE_TINT, border=BORDER, accent_left=BLUE)
add_text(s, 7.02, 5.24, 5.48, 1.45, [
    ("Online 1-Step OC Teacher: ", "Shows the network exactly where SIMP moves next."),
    ("3.5× Thin-Strut Mask + PPO Anchor: ", "Focuses on slender braces without forgetting already-stable topologies."),
], size=13.5, gap=10)
notes(s, "Explain Stage 2 simply: the 0.06 floor stops gradients from vanishing in empty gaps, the advantage A_i pushes harder on weak beams, and the 1-step OC teacher plus frozen Stage-1 anchor stabilize fine-tuning.")


# ==============================================================================
# SLIDE 10: Post-RL Stability Audit — 62% → 81% → 95% Stable
# ==============================================================================
s = new_slide(
    "Post-RL Engineering Audit: 95 / 100 Pass All FEA Checks",
    "100% connected, 96% stiffness, 97% yield safe, 96% buckling safe — at 1.01× median compliance."
)

# Clean single-line progression banner across top
add_card(s, 0.65, 1.28, 3.80, 0.68, fill=RED_TINT, border=BORDER, accent_left=RED)
add_text(s, 0.85, 1.43, 3.45, 0.42, [("1. Baseline Naive:  ", "62 / 100", RED)], size=15)

add_card(s, 4.76, 1.28, 3.80, 0.68, fill=BLUE_TINT, border=BORDER, accent_left=BLUE)
add_text(s, 4.96, 1.43, 3.45, 0.42, [("2. + Physics Binarize:  ", "81 / 100", BLUE)], size=15)

add_card(s, 8.88, 1.28, 3.80, 0.68, fill=GREEN_TINT, border=BORDER, accent_left=GREEN)
add_text(s, 9.08, 1.43, 3.45, 0.42, [("3. + SIMP-Judge RL:  ", "95 / 100", GREEN)], size=15)

# ONE huge, crystal-clear stability dashboard!
add_picture(
    s, "images/stability_100_rl_report.png",
    0.65, 2.12, 12.03, 4.82,
    caption="Full 100-sample post-RL audit: 95% overall stability with 1.01× median compliance ratio."
)
notes(s, "Giving this dashboard full slide width makes every bar chart and scatter point easy to read: 62% -> 81% -> 95% overall pass rate.")


# ==============================================================================
# SLIDE 11: Visual Proof 1 — Unseen Angled Cantilever (Full-Size!)
# ==============================================================================
s = new_slide(
    "Visual Proof 1: Unseen Cantilever Under 1,500 N Load",
    "Baseline U-Net misses internal X-bracing and yields (FoS = 0.43); RL U-Net restores it (FoS = 1.45)."
)

add_picture(
    s, "images/new_cantilever_4way.png",
    0.65, 1.32, 12.03, 5.55,
    caption="A36 Steel (250 MPa yield): Solid block (59.4×) → 80-iter SIMP (1.00×) → Baseline U-Net (6.97×, BREAKS) → RL U-Net (1.11×, STABLE)."
)
notes(s, "Point directly to column 3 vs. column 4: the baseline U-Net leaves an empty hole in the middle and yields, while our RL U-Net puts the X-bracing right back in.")


# ==============================================================================
# SLIDE 12: Visual Proof 2 — Unseen Multi-Support Bridge (Full-Size!)
# ==============================================================================
s = new_slide(
    "Visual Proof 2: Unseen Bridge Under 1,500 N Load",
    "Baseline U-Net omits the central diagonal strut (3.40×); RL U-Net restores it (1.37×, FoS = 4.36)."
)

add_picture(
    s, "images/new_bridge_beam_4way.png",
    0.65, 1.32, 12.03, 5.55,
    caption="A36 Steel (250 MPa yield): Solid block (56.7×) → 80-iter SIMP (1.00×) → Baseline U-Net (3.40×, WEAK) → RL U-Net (1.37×, STABLE)."
)
notes(s, "Same story on a completely different multi-support bridge: baseline drops the center strut, RL U-Net restores the load path and passes with a 4.36 Factor of Safety.")


# ==============================================================================
# SLIDE 13: Quantitative Results — 100-Sample Unseen Ablation
# ==============================================================================
s = new_slide(
    "Main Results: 100-Sample Unseen Ablation (5 Constraints)",
    "Strict audit: connectivity, stiffness (≤2.5×), yield (FoS ≥1), buckling (λ_1 ≥1), and volume (|ΔVf| ≤ 0.02)."
)

# Left: Clean spacious 5-row table + 2 short takeaway bullets
add_table(
    s, 0.65, 1.35, 6.25,
    ["Method", "FEA", "C/C*", "Pass", "Time", "Speedup"],
    [
        ["M0: SIMP (80 iter)", "80", "1.00×", "100%", "22.5 s", "1.0×"],
        ["M1: Base Naive", "0", "1.47×", "11%", "25.8 ms", "873×"],
        ["M4: RL Pure (Ours)", "0", "1.86×", "57%", "28.0 ms", "804×"],
        ["M6: RL + 2 OC", "2", "1.054×", "86%", "2.38 s", "9.4×"],
        ["M7: RL + 5 OC", "5", "1.020×", "97%", "4.17 s", "5.4×"],
    ],
    size=12.5, col_widths=[1.85, 0.55, 0.90, 0.80, 1.10, 1.05], highlight_rows=[3, 5], row_h=0.46
)

add_card(s, 0.65, 4.45, 6.25, 2.25, fill=WHITE, border=BORDER, accent_left=BLUE)
add_text(s, 0.90, 4.62, 5.80, 1.95, [
    ("Express Sketch Mode (M4, 0 FEA): ", "28 ms per beam (>800× faster than SIMP) with 100% exact volume."),
    ("Certified Mode (M7, +5 OC Steps): ", "97% pass across all 5 constraints at 1.020× compliance — 5.4× faster than 80-step SIMP."),
], size=14.0, gap=14)

# Right: ONE large publication ablation chart
add_picture(
    s, "images/paper_fig1_ablation_comparison.png",
    7.12, 1.35, 5.56, 5.35,
    caption="Pass rates, compliance distribution, and latency Pareto frontier."
)
notes(s, "Two clean operating modes: 28 ms pure neural sketching (804x speedup), or 4.17 s with 5 fast OC polish steps for 97% certified multi-constraint reliability.")


# ==============================================================================
# SLIDE 14: Out-of-Dataset Generalization — 24 Parametric Cases
# ==============================================================================
s = new_slide(
    "Generalization: 24 Brand-New Parametric Test Cases",
    "Zero overlap with our 3,000-sample dataset — 87.5% overall pass at 11.5× speedup over SIMP."
)

# Left: Clean 5-row suite table + 1 concise callout
add_table(
    s, 0.65, 1.40, 5.55,
    ["Unseen Test Suite (6 each)", "Passed", "Med. C/C*"],
    [
        ["1. Loading variations", "6 / 6 (100%)", "1.23×"],
        ["2. Support positions", "5 / 6 (83%)", "1.14×"],
        ["3. Load angles (−115° to −30°)", "6 / 6 (100%)", "1.11×"],
        ["4. Volume sweep (0.25 – 0.50)", "4 / 6 (67%*)", "1.15×"],
        ["Overall (RL U-Net + 5 OC)", "21 / 24 (87.5%)", "1.16×"],
    ],
    size=12.5, col_widths=[2.75, 1.55, 1.25], highlight_rows=[5], row_h=0.46
)

add_card(s, 0.65, 4.55, 5.55, 2.05, fill=GREEN_TINT, border=BORDER, accent_left=GREEN)
add_text(s, 0.90, 4.72, 5.10, 1.75, [
    ("11.5× Faster: ", "2.36 s average vs. 27.19 s for 80-step SIMP."),
    ("*100% Pass for Vf ≥ 0.35: ", "The only two volume failures occurred at ultra-thin Vf = 0.25 and 0.30."),
], size=14.0, gap=12)

# Right: ONE large visual gallery
add_picture(
    s, "images/paper_fig4_parametric_gallery.png",
    6.45, 1.40, 6.23, 5.20,
    caption="Side-by-side topologies across unseen load, support, angle, and volume sweeps."
)
notes(s, "Tested on 24 completely unseen parametric variations outside the dataset: 100% pass on load and angle sweeps, 100% for Vf >= 0.35, and 11.5x faster than SIMP.")


# ==============================================================================
# SLIDE 15: Clean Summary & Honest Limitations (2 Spacious Columns)
# ==============================================================================
s = new_slide(
    "Summary & Honest Engineering Trade-Offs",
    "What worked, what we achieved, and where classical polish is still needed."
)

# Left Column: What Worked & Results
add_card(s, 0.65, 1.45, 5.80, 5.15, fill=WHITE, border=BORDER, accent_left=GREEN)
add_text(s, 0.98, 1.68, 5.20, 4.70, [
    "# What We Achieved",
    ("Single-Pass Speed: ", "10–28 ms per beam on GPU (>800× faster than 80-iter SIMP) with exact volume projection."),
    ("Physics + RL Reliability: ", "Embedding φ, FiLM (γ, β), attention, and an online FEA RL critic raised stability from 62% → 95%–97%."),
    ("Near-Optimal Stiffness: ", "Hybrid +5 OC polish achieves 1.01×–1.02× compliance parity in 4.17 s (5.4×–11.5× faster)."),
], size=15.0, gap=16)

# Right Column: Honest Limitations & Next Steps
add_card(s, 6.88, 1.45, 5.80, 5.15, fill=WHITE, border=BORDER, accent_left=RED)
add_text(s, 7.21, 1.68, 5.20, 4.70, [
    "# Honest Limitations & Next Steps",
    ("Speed, Not Beating SIMP: ", "SIMP remains the 1.00× mathematical optimum; our value is interactive speed."),
    ("0-FEA Gap on Random Fixtures: ", "Pure 0-FEA passes 57% of strict 5-constraint random audits — 2–5 OC steps are still recommended for final parts."),
    ("Ultra-Thin Trusses (Vf < 0.35): ", "Very slender 1–2 px bars remain buckling-sensitive; extending to finer meshes & 3D grids is our next step."),
], size=15.0, gap=16)

notes(s, "End cleanly and honestly: highlight the 804x pure speedup, the 95-97% hybrid reliability, and be transparent about the 0-FEA gap and Vf < 0.35 limit.")


# ==============================================================================
# Save Presentation Safely
# ==============================================================================
out = os.path.join(BASE, "Topology_Optimization_Presentation_Final.pptx")
try:
    prs.save(out)
except PermissionError:
    i = 2
    while True:
        alt = os.path.join(BASE, f"Topology_Optimization_Presentation_Final_v{i}.pptx")
        try:
            prs.save(alt)
            out = alt
            break
        except PermissionError:
            i += 1

print("=" * 64)
print(f"SAVED {TOTAL_SLIDES}-SLIDE CLEAN PRESENTATION:", out)
print("=" * 64)
