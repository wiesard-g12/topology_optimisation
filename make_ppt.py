"""
make_ppt.py
Builds the 14-slide project presentation with standalone equations,
visual architecture/physics diagrams, and clean academic card framing.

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

# Typography (matching the team's original topo_opti_project.pdf aesthetic)
TITLE_FONT = "Georgia"
BODY_FONT = "Calibri"

# Restrained, human-made academic palette
BG_CANVAS   = RGBColor(248, 250, 252)  # #F8FAFC soft off-white
WHITE       = RGBColor(255, 255, 255)
INK         = RGBColor(17, 24, 39)     # #111827 dark charcoal navy
BODY_INK    = RGBColor(31, 41, 55)     # #1F2937 readable body text
MUTED       = RGBColor(100, 116, 139)  # #64748B subtle captions/notes
BLUE        = RGBColor(30, 64, 175)    # #1E40AF primary royal blue
BLUE_TINT   = RGBColor(239, 246, 255)  # #EFF6FF soft highlight fill
SLATE_TINT  = RGBColor(241, 245, 249)  # #F1F5F9 soft equation/table fill
BORDER      = RGBColor(218, 226, 236)  # #DAE2EC subtle card border
BLUE_BORDER  = RGBColor(147, 197, 253)  # #93C5FD highlighted card border
GREEN        = RGBColor(22, 101, 52)    # #166534 pass accent
GREEN_TINT   = RGBColor(240, 253, 244)  # #F0FDF4 soft green highlight
GREEN_BORDER = RGBColor(134, 239, 172)  # #86EFAC soft green border
RED          = RGBColor(153, 27, 27)    # #991B1B failure accent
RED_TINT     = RGBColor(254, 242, 242)  # #FEF2F2 soft red highlight
RED_BORDER   = RGBColor(252, 165, 165)  # #FCA5A5 soft red border

TOTAL_SLIDES = 14

# Ensure visual diagrams and standalone equation PNGs exist (regenerates only if missing)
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
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def style(run_or_par, size, color=BODY_INK, bold=False, italic=False, font_name=BODY_FONT):
    f = run_or_par.font
    f.name = font_name
    f.size = Pt(size)
    f.color.rgb = color
    f.bold = bold
    f.italic = italic


def add_card(s, left, top, width, height, fill=WHITE, border=BORDER, border_pt=1.0,
             accent_left=None, rounded=True):
    """Draws a clean white or tinted container card to frame slide components."""
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    card = s.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    if rounded:
        card.adjustments[0] = 0.025
    card.fill.solid()
    card.fill.fore_color.rgb = fill
    if border:
        card.line.color.rgb = border
        card.line.width = Pt(border_pt)
    else:
        card.line.fill.background()

    if accent_left:
        bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE,
                                 Inches(left), Inches(top + 0.06),
                                 Inches(0.055), Inches(max(0.1, height - 0.12)))
        bar.fill.solid()
        bar.fill.fore_color.rgb = accent_left
        bar.line.fill.background()
    return card


def new_slide(title, subtitle=None):
    global slide_no
    slide_no += 1
    s = prs.slides.add_slide(BLANK)
    _set_bg(s)

    # Title in Georgia (human academic feel)
    tb = s.shapes.add_textbox(Inches(0.55), Inches(0.28), Inches(11.6), Inches(0.48))
    _zero_margins(tb.text_frame)
    p = tb.text_frame.paragraphs[0]
    p.text = title
    style(p, 23, INK, bold=True, font_name=TITLE_FONT)

    # Short royal-blue accent rule
    rule = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(0.79), Inches(0.85), Inches(0.045))
    rule.fill.solid()
    rule.fill.fore_color.rgb = BLUE
    rule.line.fill.background()

    if subtitle:
        sb = s.shapes.add_textbox(Inches(1.52), Inches(0.70), Inches(11.2), Inches(0.28))
        _zero_margins(sb.text_frame)
        sp = sb.text_frame.paragraphs[0]
        sp.text = subtitle
        style(sp, 12.5, MUTED, italic=True)

    # Subtle slide number at bottom right
    ft = s.shapes.add_textbox(Inches(11.8), Inches(7.14), Inches(0.98), Inches(0.24))
    _zero_margins(ft.text_frame)
    fp = ft.text_frame.paragraphs[0]
    fp.text = f"{slide_no} / {TOTAL_SLIDES}"
    fp.alignment = PP_ALIGN.RIGHT
    style(fp, 10.5, MUTED)
    return s


def add_text(s, left, top, width, height, items, size=13.5, gap=5, default_color=BODY_INK):
    """
    Renders clean, natural paragraphs inside a region.
    Each item can be:
      - a string ("- bullet", "# Heading", or plain paragraph)
      - a tuple ("Bold Lead: ", "rest of sentence") for natural inline emphasis.
    """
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
            r1 = p.add_run()
            r1.text = lead
            style(r1, size, lead_col, bold=True)
            r2 = p.add_run()
            r2.text = body
            style(r2, size, default_color)
        elif item.startswith("# "):
            r = p.add_run()
            r.text = item[2:]
            style(r, size + 1.5, BLUE, bold=True)
            p.space_after = Pt(gap - 1 if gap > 2 else 2)
        elif item.startswith("- "):
            r = p.add_run()
            r.text = "•  " + item[2:]
            style(r, size, default_color)
        else:
            r = p.add_run()
            r.text = item
            style(r, size, default_color)
    return tb


def add_picture_fitted(s, rel_path, left, top, max_w, max_h, caption=None, frame_card=True):
    """Places an image aspect-fitted cleanly inside (left, top, max_w, max_h), optionally on a white card."""
    pad = 0.08 if frame_card else 0.0
    cap_space = 0.36 if caption else 0.0
    if frame_card:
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
    else:
        add_text(s, left + 0.1, top + 0.2, avail_w, 0.4, [f"[Missing image: {rel_path}]"], size=11, default_color=RED)

    if caption:
        cb = s.shapes.add_textbox(Inches(left + 0.10), Inches(top + max_h - 0.35), Inches(max_w - 0.20), Inches(0.32))
        _zero_margins(cb.text_frame)
        cb.text_frame.word_wrap = True
        cp = cb.text_frame.paragraphs[0]
        cp.text = caption
        cp.alignment = PP_ALIGN.CENTER
        style(cp, 9.8, MUTED, italic=True)


def add_equation_box(s, left, top, width, height, label, eq_rel_path, note=None,
                     accent=BLUE, fill=SLATE_TINT):
    """
    Renders a standalone equation inside its own highlighted box,
    completely separated from prose, with a human-readable label and optional symbol note.
    """
    add_card(s, left, top, width, height, fill=fill, border=BORDER, accent_left=accent, rounded=False)

    # Top small label
    lb = s.shapes.add_textbox(Inches(left + 0.14), Inches(top + 0.05), Inches(width - 0.22), Inches(0.22))
    _zero_margins(lb.text_frame)
    lp = lb.text_frame.paragraphs[0]
    lp.text = label
    style(lp, 10.5, accent, bold=True)

    note_h = 0.36 if note else 0.04
    eq_top = top + 0.27
    eq_h = max(0.26, height - 0.29 - note_h)
    add_picture_fitted(s, eq_rel_path, left + 0.12, eq_top, width - 0.20, eq_h, caption=None, frame_card=False)

    if note:
        nb = s.shapes.add_textbox(Inches(left + 0.14), Inches(top + height - 0.36), Inches(width - 0.22), Inches(0.33))
        _zero_margins(nb.text_frame)
        nb.text_frame.word_wrap = True
        np_ = nb.text_frame.paragraphs[0]
        np_.text = note
        style(np_, 9.6, MUTED)


def add_table(s, left, top, width, headers, rows, size=12, col_widths=None,
              highlight_rows=None, row_h=0.38):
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
        cell.margin_left = Inches(0.08)
        cell.margin_right = Inches(0.08)
        cell.margin_top = Inches(0.04)
        cell.margin_bottom = Inches(0.04)
        cell.fill.solid()
        cell.fill.fore_color.rgb = INK
        p = cell.text_frame.paragraphs[0]
        p.text = h
        style(p, size, WHITE, bold=True)

    for r, row in enumerate(rows, start=1):
        is_hi = r in highlight_rows
        for c, val in enumerate(row):
            cell = t.cell(r, c)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.08)
            cell.margin_top = Inches(0.04)
            cell.margin_bottom = Inches(0.04)
            cell.fill.solid()
            if is_hi:
                cell.fill.fore_color.rgb = GREEN_TINT
            else:
                cell.fill.fore_color.rgb = WHITE if r % 2 == 1 else SLATE_TINT
            p = cell.text_frame.paragraphs[0]
            p.text = str(val)
            txt_col = GREEN if (is_hi and c > 0) else (INK if is_hi else BODY_INK)
            style(p, size, txt_col, bold=is_hi)


def notes(s, txt):
    s.notes_slide.notes_text_frame.text = txt


# ==============================================================================
# SLIDE 1: Title Slide (Clean Team Layout + End-to-End Teaser)
# ==============================================================================
slide_no += 1
s = prs.slides.add_slide(BLANK)
_set_bg(s)

# Top Title Area (matching topo_opti_project.pdf)
tb1 = s.shapes.add_textbox(Inches(0.65), Inches(0.42), Inches(8.4), Inches(1.15))
_zero_margins(tb1.text_frame)
tb1.text_frame.word_wrap = True
p1 = tb1.text_frame.paragraphs[0]
r_a = p1.add_run(); r_a.text = "Real-Time 2D Structural\n"
style(r_a, 30, INK, bold=True, font_name=TITLE_FONT)
r_b = p1.add_run(); r_b.text = "Topology Optimization"
style(r_b, 30, BLUE, bold=True, font_name=TITLE_FONT)

bar1 = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.65), Inches(1.68), Inches(1.0), Inches(0.055))
bar1.fill.solid(); bar1.fill.fore_color.rgb = BLUE; bar1.line.fill.background()

add_text(s, 0.65, 1.84, 8.2, 0.65, [
    "Bypassing 80 sequential FEA iterations in a single forward pass using a Physics-Induced U-Net and an online FEA Reinforcement Learning critic."
], size=14.5, default_color=MUTED)

# Team Card on Top-Right
add_card(s, 9.15, 0.42, 3.60, 1.98, fill=WHITE, border=BORDER, accent_left=BLUE)
add_text(s, 9.35, 0.52, 3.25, 1.80, [
    "# Project Team",
    "Aditya Amodkar  (ce23btech11004)",
    "Ayush Dhakad  (ce23btech11010)",
    "Pushpraj Singh Khichi  (ce23btech11043)",
    "Vedant Gupta  (ce23btech11059)",
], size=12.0, gap=4)

# Hero Comparison Card across bottom
add_picture_fitted(
    s, "images/new_cantilever_4way.png",
    0.55, 2.58, 12.23, 4.52,
    caption="Preview on an unseen 1,500 N steel cantilever: Solid block → 80-step SIMP (1.00×) → Baseline U-Net (6.97×, yields) → Our RL U-Net (1.11×, stable)"
)
notes(s, "Welcome everyone. Our project tackles 2D structural topology optimization: getting SIMP-grade load-bearing trusses in milliseconds instead of waiting 20+ seconds for 80 FEA solves.")


# ==============================================================================
# SLIDE 2: Why We Did This — The Bottleneck of Classical SIMP
# ==============================================================================
s = new_slide(
    "Why We Did This: The Iterative Bottleneck of Classical SIMP",
    "SIMP gives accurate trusses, but it has to solve a 14,762-DOF linear system 80 times in a row."
)

# 3 Separate Equation Boxes on Left
add_equation_box(
    s, 0.55, 1.12, 5.65, 1.12,
    "1. SIMP Material Penalization Law",
    "images/ppt_assets/eq_simp_law.png",
    note="ρ_e in [0, 1] is element density (0 = void, 1 = solid); p = 3 pushes gray values toward 0 or 1."
)
add_equation_box(
    s, 0.55, 2.34, 5.65, 1.08,
    "2. Linear Elasticity Equilibrium (Solved Every Iteration)",
    "images/ppt_assets/eq_simp_fea.png",
    note="K = global stiffness matrix, U = nodal displacements, F = applied loads (14,762 DOFs on 120×60 mesh)."
)
add_equation_box(
    s, 0.55, 3.52, 5.65, 1.24,
    "3. Minimum Compliance Objective (Maximum Stiffness)",
    "images/ppt_assets/eq_simp_comp.png",
    note="Lower compliance C means a stiffer beam under target volume fraction Vf (Sigmund filter radius r_min = 1.5)."
)

# Runtime summary table below equations
add_table(
    s, 0.55, 4.92, 5.65,
    ["Classical SIMP Solver (120 × 60 Q4 Mesh)", "12-Core CPU Time"],
    [
        ["Pure compliance SIMP (50 iterations)", "8 – 9 s"],
        ["Pure compliance SIMP (80 iterations, dataset standard)", "18 – 27 s"],
        ["Buckling-aware SIMP (with eigenvalue solve)", "19 – 38 s"],
    ],
    size=11.5, col_widths=[4.05, 1.60], row_h=0.39
)

# Workflow comparison diagram on Right
add_picture_fitted(
    s, "images/ppt_assets/fig_simp_vs_unet_loop.png",
    6.42, 1.12, 6.36, 5.82,
    caption="Why a neural surrogate helps: replacing 80 sequential sparse matrix solves with one forward pass."
)
notes(s, "Walk through the three separated equations on the left: SIMP penalizes intermediate density by rho^3, solves KU=F, and minimizes compliance C. Doing that 80 times sequentially takes 18 to 38 seconds per beam.")


# ==============================================================================
# SLIDE 3: Research Goal & Phase 1 Verified Ground-Truth Solver
# ==============================================================================
s = new_slide(
    "Our Goal & Phase 1 Ground-Truth Solver Verification",
    "We do not claim to beat SIMP's mathematical optimum — we aim to match its mechanical accuracy much faster."
)

# Highlighted Objective Card (Left-Top) + Buckling Equation Box (Right-Top)
add_card(s, 0.55, 1.12, 6.05, 1.48, fill=BLUE_TINT, border=BLUE_BORDER, accent_left=BLUE)
add_text(s, 0.74, 1.20, 5.72, 1.32, [
    "# Clear Engineering Scope",
    ("Goal: ", "Match 80-iteration SIMP stiffness and safety in a single GPU pass (~10–28 ms), or within 2–5 fast polish steps (~2.4–4.2 s)."),
    ("Phase 1 Step: ", "Before training any network, we built and verified our own vectorized Q4 SIMP + buckling solver."),
], size=12.2, gap=5)

add_equation_box(
    s, 6.78, 1.12, 6.00, 1.48,
    "Linearized In-Plane Buckling Check (Phase 1 & Evaluation)",
    "images/ppt_assets/eq_buckling.png",
    note="K_G is the geometric stress-stiffness matrix; λ_1 ≥ 1.0 confirms the structure will not buckle under load."
)

# Two Phase-1 ground-truth verification plots side by side
add_picture_fitted(
    s, "images/exp3_comparison_sample1_mbb.png",
    0.55, 2.76, 5.85, 4.22,
    caption="MBB beam verification: pure compliance vs. buckling-aware mass redistribution"
)
add_picture_fitted(
    s, "images/exp2_with_buckling_sample2_bridge.png",
    6.58, 2.76, 6.20, 4.22,
    caption="Bridge benchmark: 93.6% compliance reduction and +122.1% buckling factor gain"
)
notes(s, "Be upfront about our goal: SIMP is our ground truth (1.00x). Phase 1 verified our Q4 FEA and buckling solver on canonical MBB and bridge benchmarks before generating training data.")


# ==============================================================================
# SLIDE 4: Phase 1 Dataset & What One Training Sample Looks Like
# ==============================================================================
s = new_slide(
    "How We Built the Dataset & What One Input Sample Looks Like",
    "3,000 converged 80-step SIMP structures encoded as 6-channel (60 × 120) tensors."
)

# Top-Left: Compact Dataset & 6-Channel Summary Table
add_table(
    s, 0.55, 1.08, 6.20,
    ["Input Channel (60 × 120)", "Physical Meaning (3,000 Samples, 0 Overlap)"],
    [
        ["Ch 0: Domain mask", "Active solid design region {0.0, 1.0}"],
        ["Ch 1 & 2: Supports (Ux, Uy)", "Fixed pin / roller masks averaged from 4 corners"],
        ["Ch 3 & 4: Loads (Fx, Fy)", "1–3 angled nodal forces distributed to elements"],
        ["Ch 5: Target volume Vf", "Uniform field N(0.42, 0.08) in [0.22, 0.55]"],
        ["Targets (2,550 / 450 split)", "80-iter SIMP density ρ* + strain energy e_e"],
    ],
    size=11.0, col_widths=[2.25, 3.95], row_h=0.35
)

# Top-Right: Separate Equation Box for Node-to-Element Mapping
add_equation_box(
    s, 6.93, 1.08, 5.85, 2.15,
    "Mapping (61 × 121) FEA Nodes onto (60 × 120) Element Pixels",
    "images/ppt_assets/eq_nodal_avg.png",
    note="Each Q4 element averages its 4 corner nodes (weight 0.25); mirror flips negate Fx (horiz.) or Fy (vert.)."
)

# Bottom Full-Width Original Repo Image: sample_000.png!
add_picture_fitted(
    s, "images/sample_000.png",
    0.55, 3.36, 12.23, 3.66,
    caption="Original training pair from topo_dataset_3000.npz (Sample #000): boundary conditions & load specification → converged 80-iter SIMP truss."
)
notes(s, "Here is an original training pair (Sample #000) from our 3,000-sample dataset, alongside the 6 input channels and the 4-corner nodal-to-element averaging equation.")


# ==============================================================================
# SLIDE 5: What Is a U-Net, and How Does Our TopoUNet Look?
# ==============================================================================
s = new_slide(
    "What Is a U-Net, and How Does Our TopoUNet Look?",
    "An encoder–decoder CNN where downsampling captures global load paths and skip connections keep bar edges sharp."
)

# 3 clean plain-English explanation cards across the top
add_card(s, 0.55, 1.10, 3.92, 1.25, fill=WHITE, border=BORDER, accent_left=BLUE)
add_text(s, 0.73, 1.17, 3.65, 1.10, [
    "# 1. Encoder (Left Side of U)",
    "Repeatedly pools the grid (64×128 → 8×16) so convolutions zoom out and see where forces travel across the whole beam.",
], size=11.6, gap=3)

add_card(s, 4.68, 1.10, 3.95, 1.25, fill=WHITE, border=BORDER, accent_left=INK)
add_text(s, 4.86, 1.17, 3.68, 1.10, [
    "# 2. Bottleneck + Attention (Bottom)",
    "At 8×16 (128 patches), 4-head self-attention lets a tip load at x=120 talk directly to wall pins at x=0 in one step.",
], size=11.6, gap=3)

add_card(s, 8.84, 1.10, 3.94, 1.25, fill=WHITE, border=BORDER, accent_left=GREEN)
add_text(s, 9.02, 1.17, 3.66, 1.10, [
    "# 3. Decoder + Skip Bridges (Right)",
    "Upsamples back to 60×120 while dashed skip connections copy fine spatial grids across, preventing blurry struts.",
], size=11.6, gap=3)

# Full visual diagram of U-Net + Zoomed inside 1 Unit!
add_picture_fitted(
    s, "images/ppt_assets/fig_what_is_unet_visual.png",
    0.55, 2.48, 12.23, 4.52,
    caption="Left: Full 4-scale TopoUNet layout (padded 60×120 → 64×128 for clean pooling). Right: Inside a single ResFiLM building block."
)
notes(s, "Explain U-Net visually: left path zooms out for global equilibrium, bottom attention connects loads and pins, right path zooms back in, and red dashed skip connections preserve thin 2-pixel truss edges. On the right is what sits inside every single block.")


# ==============================================================================
# SLIDE 6: Physics Inside TopoUNet (Potentials, gamma & beta, Shift mu)
# ==============================================================================
s = new_slide(
    "Adding Physics Inside TopoUNet: Potentials φ, FiLM (γ, β) & Shift μ",
    "Why raw sparse inputs need physics layers — and what each symbol does on a real validation beam."
)

# Top: Original Repo Image (comparison_sample_1550.png) showing exact Vf=0.350, continuous output & sharpness histogram!
add_picture_fitted(
    s, "images/comparison_sample_1550.png",
    0.55, 1.08, 12.23, 3.86,
    caption="Original TopoUNet evaluation (Sample #1550, 25.7 ms): exact volume enforcement (Pred Vf = 0.350), sharp bimodal histogram, and 1.08× compliance."
)

# Bottom Row: 3 Separate Equation Cards explaining phi, gamma/beta, and mu!
add_equation_box(
    s, 0.55, 5.08, 3.95, 1.90,
    "Green's Potentials φ (Physics Stem: 6 → 12 ch)",
    "images/ppt_assets/eq_greens.png",
    note="Blurs sparse 1-pixel pins/loads (σ = 9, 21) so shallow 3×3 filters immediately sense distant forces."
)
add_equation_box(
    s, 4.68, 5.08, 4.05, 1.90,
    "FiLM Scale γ & Shift β (Bar Thickness Dials)",
    "images/ppt_assets/eq_film.png",
    note="γ multiplies and β shifts feature maps from [Vf, 1−Vf, ||F||] to slim down or thicken bars."
)
add_equation_box(
    s, 8.91, 5.08, 3.87, 1.90,
    "Exact Volume Projection (Scalar Shift μ)",
    "images/ppt_assets/eq_vol_proj.png",
    note="Sigmund r_min=1.5 cone smooths logits z̃; 6 Newton steps find μ so mean density equals Vf."
)
notes(s, "The three separated equation boxes explain phi (Green's potentials for sparse loads), gamma & beta (FiLM scale and shift acting like thickness dials from Vf and force magnitude), and mu (the Newton shift that guarantees exact Pred Vf = 0.350 shown above).")


# ==============================================================================
# SLIDE 7: Stage 1 Supervised Physics Training & Separate Loss Equations
# ==============================================================================
s = new_slide(
    "Stage 1 Training: Physics-Guided Loss & Single-Pass Inference",
    "Weighting pixels by mechanical strain energy so critical joints and load paths matter more than empty background."
)

# 3 Separate Equation Cards on Left
add_equation_box(
    s, 0.55, 1.12, 5.75, 1.38,
    "1. Mechanical Importance Weight Map (W_mech)",
    "images/ppt_assets/eq_w_mech.png",
    note="Boosts loss weight by +1.5× around support/load anchors and +1.5× along high strain-energy paths e_e."
)
add_equation_box(
    s, 0.55, 2.62, 5.75, 1.38,
    "2. Weighted Overlap + Eroded Thin-Strut Dice Loss",
    "images/ppt_assets/eq_stage1_overlap.png",
    note="3×3 morphological erosion inside Dice keeps thin internal bars from being washed out by thick outer chords."
)
add_equation_box(
    s, 0.55, 4.12, 5.75, 1.42,
    "3. SIMP Cubic Stiffness + Edge + Volume Regularization",
    "images/ppt_assets/eq_stage1_physics.png",
    note="|ρ̂³ − (ρ*)³| matches SIMP p=3 physical stiffness; Sobel aligns bar edges; β(t) sharpens 0/1 contrast."
)

add_card(s, 0.55, 5.68, 5.75, 1.26, fill=WHITE, border=BORDER, accent_left=GREEN)
add_text(s, 0.74, 5.76, 5.45, 1.10, [
    ("Stage 1 Training Setup: ", "50 epochs on RTX 3050 Laptop GPU (4 GB VRAM, FP16, AdamW lr = 1e-3)."),
    ("Stage 1 Outcome: ", "0.825 Validation Dice and ~16 ms inference latency per beam."),
], size=12.0, gap=5)

# Right: Validation Head-to-Head Figure
add_picture_fitted(
    s, "images/unet_vs_simp_summary.png",
    6.48, 1.12, 6.30, 5.82,
    caption="Held-out validation beams (#132 and #733): ~16 ms single-pass predictions matching SIMP stiffness (1.01× & 1.08×)."
)
notes(s, "Every term in our Stage 1 loss is separated on the left. After 50 epochs on a 4 GB laptop GPU, we reached 0.825 Dice and 16 ms inference. On screen it looked solved — until we ran a strict 100-beam FEA stress audit.")


# ==============================================================================
# SLIDE 8: Diagnosis — Why 0.825 Dice Still Failed 38% of Real FEA Audits!
# ==============================================================================
s = new_slide(
    "What Went Wrong First: High Pixel Accuracy, Yet 38% Failed FEA",
    "A single missing pixel at a pin support barely changes Dice score, but causes real structural collapse."
)

# Top-Left: Audit Table showing the 62/100 surprise
add_table(
    s, 0.55, 1.10, 5.35,
    ["100-Sample FEA Audit (1,500 N, A36 Steel)", "Baseline", "+ Fix 1"],
    [
        ["1. Load-to-support path connected", "98%", "99%"],
        ["2. Stiffness parity (C_pred / C* ≤ 2.5)", "63%", "84%"],
        ["3. Von Mises yield safe (FoS ≥ 1.0)", "76%", "88%"],
        ["4. Euler buckling safe (λ_1 ≥ 1.0)", "80%", "87%"],
        ["Overall Stable (passes all 4 checks)", "62%", "81%"],
    ],
    size=11.3, col_widths=[3.35, 1.0, 1.0], highlight_rows=[5], row_h=0.35
)

# Top-Right: Connectivity Proof Figure (Fix 1 in action!)
add_picture_fitted(
    s, "images/case2_connectivity_proof.png",
    6.08, 1.10, 6.70, 2.22,
    caption="Fix 1 (zero retraining): physics-aware binarization reconnects severed gray bridges (6.11× → 1.06×) and lifts pass rate 62% → 81%."
)

# Text callout between top and bottom
add_card(s, 6.08, 3.40, 6.70, 0.62, fill=RED_TINT, border=RED_BORDER, accent_left=RED)
add_text(s, 6.26, 3.48, 6.40, 0.48, [
    ("Why 19% Still Failed After Fix 1: ", "Post-processing fixes thresholding defects (1–3 below), but cannot invent missing internal web bars (#4)!")
], size=11.6)

# Bottom Full-Width Visual Diagram of all 4 Failure Modes!
add_picture_fitted(
    s, "images/ppt_assets/fig_failure_modes_visual.png",
    0.55, 4.14, 12.23, 2.86,
    caption="Four mechanical root causes uncovered by FEA: Fix 1 solves boundary pads, corner hinges, and Vf drift; Stage 2 RL solves missing internal struts."
)
notes(s, "This was the turning point of our project. Pixel overlap of 0.825 hid 38% mechanical failures under a 1,500 N steel load. Fix 1 (locking anchor pads, bridging diagonal hinges, Top-K volume) jumped stability from 62% to 81% with zero retraining, leaving the 19% with missing internal web struts.")


# ==============================================================================
# SLIDE 9: Fix 2 — Closing the Loop with the SIMP-Judge RL Environment
# ==============================================================================
s = new_slide(
    "Stage 2 Fix: Putting a Live Sparse FEA Critic Inside Training",
    "Fine-tuning for 6 epochs with real FEA compliance sensitivities so the network learns to grow missing bracing."
)

# Left: Clean Academic Loop Diagram
add_picture_fitted(
    s, "images/ppt_assets/fig_simp_judge_rl_loop.png",
    0.55, 1.12, 5.95, 5.82,
    caption="8 parallel CPU threads run Q4 FEA solves on predicted topologies during training (~850 MB GPU VRAM)."
)

# Right: 3 Separate Equation Cards explaining each Stage 2 mechanism!
add_equation_box(
    s, 6.68, 1.12, 6.10, 1.80,
    "1. Virtual Density Floor (0.06) & Exact Self-Adjoint FEA Gradient",
    "images/ppt_assets/eq_rl_grad.png",
    note="Without the 0.06 floor, missing bars (ρ̂ ≈ 0) carry zero strain and get zero gradient. Filtered by Sigmund cone H."
)
add_equation_box(
    s, 6.68, 3.06, 6.10, 1.80,
    "2. Compliance-Ratio RL Reward (R_i) & Advantage Weight (A_i)",
    "images/ppt_assets/eq_rl_reward.png",
    note="Stable beams (C ≈ C*) get R_i ≈ 1; weak beams get amplified up to A_i = 3.5× so updates focus on failures."
)
add_equation_box(
    s, 6.68, 5.00, 6.10, 1.94,
    "3. Combined Stage 2 Policy Objective (OC Teacher + PPO Anchor)",
    "images/ppt_assets/eq_rl_total.png",
    note="Pairs FEA gradients (0.35) + 1-step OC teacher OC_1(ρ̂) (0.50) + 3.5× thin-strut mask M_thin + Stage-1 anchor (0.20)."
)
notes(s, "Explain Stage 2 using the diagram on the left and the three separated equations on the right. The key trick is the 0.06 virtual floor: even if the U-Net leaves an internal web bar blank, that region still carries virtual strain energy in FEA, so the self-adjoint gradient and 1-step OC teacher tell the network to put material back there.")


# ==============================================================================
# SLIDE 10: Training Convergence & Post-RL 100-Sample Stability Audit (95%)
# ==============================================================================
s = new_slide(
    "Two-Stage Training Curves & Post-RL Engineering Audit (95% Pass)",
    "Stability across 100 random held-out beams climbs from 62% (baseline) → 81% (Fix 1) → 95% (SIMP-Judge RL)."
)

# Top Progression Banner Cards (3 clean connected steps)
add_card(s, 0.55, 1.08, 3.85, 0.78, fill=RED_TINT, border=RED_BORDER, accent_left=RED)
add_text(s, 0.73, 1.16, 3.55, 0.62, [
    ("Step 1 — Naive Stage 1 U-Net: ", "62 / 100 Stable", RED),
    "38% fail due to pin erosion, corner hinges & missing struts."
], size=11.2, gap=2)

add_card(s, 4.74, 1.08, 3.85, 0.78, fill=BLUE_TINT, border=BLUE_BORDER, accent_left=BLUE)
add_text(s, 4.92, 1.16, 3.55, 0.62, [
    ("Step 2 — + Physics Binarization: ", "81 / 100 Stable", BLUE),
    "Fixes boundary pads, diagonal hinges & volume conservation."
], size=11.2, gap=2)

add_card(s, 8.93, 1.08, 3.85, 0.78, fill=GREEN_TINT, border= BORDER, accent_left=GREEN)
add_text(s, 9.11, 1.16, 3.55, 0.62, [
    ("Step 3 — + SIMP-Judge RL (+OC): ", "95 / 100 Stable", GREEN),
    "100% connected, 97% yield safe, 96% buckling safe, 1.01× C/C*."
], size=11.2, gap=2)

# Left: Training Curves | Right: 95/100 Stability Dashboard
add_picture_fitted(
    s, "TA_Submission_Package/Fig2_Training_Curves_Stage1_and_Stage2_RL.png",
    0.55, 2.00, 5.95, 5.00,
    caption="Stage 1 supervised pre-training (50 epochs) + Stage 2 online FEA RL fine-tuning (6 epochs)."
)
add_picture_fitted(
    s, "images/stability_100_rl_report.png",
    6.68, 2.00, 6.10, 5.00,
    caption="Post-RL 100-sample audit: 95% pass all 4 mechanical tests with 1.01× median compliance ratio."
)
notes(s, "Look at the three-step progression at the top: 62% -> 81% -> 95% overall stability, with 100% load-to-support connectivity and 1.01x median compliance parity with 80-iteration SIMP.")


# ==============================================================================
# SLIDE 11: Visual Proof on Brand-New Beams Under 1,500 N Load (Both 4-Way Comparisons)
# ==============================================================================
s = new_slide(
    "Visual Proof on Unseen Beams: Restoring Missing Internal Bracing",
    "Tested under 1,500 N on A36 structural steel (yield limit 250 MPa) — baseline breaks, RL U-Net holds."
)

add_picture_fitted(
    s, "images/new_cantilever_4way.png",
    0.55, 1.08, 12.23, 2.90,
    caption="Unseen Angled Cantilever (1,500 N): Baseline U-Net misses X-bracing (6.97×, FoS = 0.43 — breaks); RL U-Net restores it (1.11×, FoS = 1.45)."
)
add_picture_fitted(
    s, "images/new_bridge_beam_4way.png",
    0.55, 4.08, 12.23, 2.94,
    caption="Unseen Multi-Support Bridge (1,500 N): Baseline U-Net omits center strut (3.40×); RL U-Net restores it (1.37×, FoS = 4.36 — stable)."
)
notes(s, "Both unseen 4-way stress maps side by side under 1,500 N A36 steel loading: on both the angled cantilever and the multi-support bridge, the baseline U-Net misses internal bracing and fails, while our SIMP-Judge RL U-Net restores the struts and passes cleanly.")


# ==============================================================================
# SLIDE 12: Main Results — 100-Sample Unseen Ablation Study (M0 - M7)
# ==============================================================================
s = new_slide(
    "Main Results: 100-Sample Unseen Ablation Study (M0 – M7)",
    "Isolating the exact contribution of physics binarization, RL fine-tuning, and fast 2–5 step OC polish."
)

# Clean, readable Ablation Table on Left
add_table(
    s, 0.55, 1.12, 6.55,
    ["Method (N = 100 Unseen)", "FEA", "C/C* Med.", "All 5 Pass", "Total Time", "Speedup"],
    [
        ["M0: SIMP (80-iter ref.)", "80", "1.00×", "100.0%", "22.51 s", "1.0×"],
        ["M1: Base U-Net (Naive)", "0", "1.47×", "11.0%", "25.8 ms", "873×"],
        ["M3: Base + Physics Bin.", "0", "2.14×", "55.0%", "27.7 ms", "812×"],
        ["M4: RL U-Net Pure (Ours)", "0", "1.86×", "57.0%", "28.0 ms", "804×"],
        ["M6: RL + 2 OC Steps (Ours)", "2", "1.054×", "86.0%", "2.38 s", "9.4×"],
        ["M7: RL + 5 OC Steps (Ours)", "5", "1.020×", "97.0%", "4.17 s", "5.4×"],
    ],
    size=11.3, col_widths=[2.25, 0.55, 0.95, 0.95, 0.95, 0.90], highlight_rows=[4, 6], row_h=0.40
)

# Two clear human takeaway boxes below the table
add_card(s, 0.55, 4.10, 6.55, 1.32, fill=BLUE_TINT, border=BLUE_BORDER, accent_left=BLUE)
add_text(s, 0.74, 4.18, 6.25, 1.16, [
    "# Mode A — Interactive Design Sketching (0 FEA Calls, M4)",
    "Runs in 28.0 ms (>800× faster than SIMP) with 100% exact volume conservation. RL cuts pure-neural median compliance ratio from 2.14× down to 1.86×.",
], size=11.6, gap=4)

add_card(s, 0.55, 5.54, 6.55, 1.40, fill=GREEN_TINT, border=BORDER, accent_left=GREEN)
add_text(s, 0.74, 5.62, 6.25, 1.24, [
    "# Mode B — Verified Engineering Output (+5 OC Steps, M7)",
    "Using RL U-Net as a neural warm start for just 5 OC steps reaches 97.0% pass across all 5 constraints (connectivity, stiffness, yield, buckling, Vf) at 1.020× compliance in 4.17 s.",
], size=11.6, gap=4)

# Right: Publication Ablation Figure
add_picture_fitted(
    s, "TA_Submission_Package/Fig1_100_Sample_Ablation_Comparison.png",
    7.28, 1.12, 5.50, 5.82,
    caption="Pass rates, compliance boxplots, latency Pareto frontier, and per-constraint breakdown (N = 100)."
)
notes(s, "Here is the complete 5-constraint unseen ablation (adding strict |Delta Vf| <= 0.02). Pure 0-FEA RL runs in 28 ms (804x speedup), while adding 5 fast OC steps reaches 97% pass rate and 1.020x median compliance — 5.4x faster than 80-step SIMP.")


# ==============================================================================
# SLIDE 13: Out-of-Dataset Generalization — 24 Unseen Parametric Cases
# ==============================================================================
s = new_slide(
    "Generalization Beyond the Dataset: 24 Parametric Test Cases",
    "Zero overlap with our 3,000-sample dataset — sweeping loads, support positions, load angles, and volume fractions."
)

# Left-Top: Compact Table of the 4 Unseen Suites
add_table(
    s, 0.55, 1.10, 5.65,
    ["Unseen Parametric Suite (6 each)", "Pass Rate", "Med. C/C*", "Speedup"],
    [
        ["Suite 1: Load types & positions", "6 / 6 (100%)", "1.23×", "11.9×"],
        ["Suite 2: Support arrangements", "5 / 6 (83%)", "1.14×", "11.0×"],
        ["Suite 3: Load angles (−115° to −30°)", "6 / 6 (100%)", "1.11×", "11.7×"],
        ["Suite 4: Volume sweep (0.25 – 0.50)", "4 / 6 (67%*)", "1.15×", "11.5×"],
        ["Overall (RL U-Net + 5 OC Steps)", "21 / 24 (87.5%)", "1.16×", "11.5×"],
    ],
    size=11.2, col_widths=[2.55, 1.15, 1.00, 0.95], highlight_rows=[5], row_h=0.36
)

# Left-Bottom: Parametric Sweep Curves Figure!
add_picture_fitted(
    s, "TA_Submission_Package/Fig3_24_Case_Parametric_Sweeps.png",
    0.55, 3.42, 5.65, 3.56,
    caption="*100% pass rate for all Vf ≥ 0.35; only ultra-thin Vf = 0.25 & 0.30 dip below buckling threshold."
)

# Right: Visual Truss Gallery across the 4 Suites
add_picture_fitted(
    s, "TA_Submission_Package/Fig4_Parametric_Variations_Visual_Gallery.png",
    6.38, 1.10, 6.40, 5.88,
    caption="Side-by-side topologies on brand-new parametric beams (2.36 s vs. SIMP's 27.19 s = 11.5× speedup)."
)
notes(s, "We synthesized 24 completely new parametric variations outside the dataset. RL U-Net + OC5 passed 100% of load and angle sweeps and 100% of volume fractions >= 0.35, running 11.5x faster than 80-step SIMP.")


# ==============================================================================
# SLIDE 14: Summary — What We Did, Why It Worked & Honest Limitations
# ==============================================================================
s = new_slide(
    "Summary: What We Built, Key Results & Honest Limitations",
    "Bringing together continuum mechanics, U-Net inductive biases, and online FEA reinforcement learning."
)

# 4 clean balanced cards (2x2 grid) — natural human wrap-up!
add_card(s, 0.55, 1.18, 5.95, 2.72, fill=WHITE, border=BORDER, accent_left=INK)
add_text(s, 0.78, 1.30, 5.55, 2.48, [
    "# 1. Why We Started",
    "- Classical SIMP needs 80 sequential sparse FEA solves (~18–38 s per 2D beam), making interactive design slow.",
    "- Standard image-to-image U-Nets look sharp visually (0.825 Dice) yet fail 38% of real FEA stress & buckling checks.",
    "- Pixel overlap alone does not guarantee a connected, load-bearing truss.",
], size=12.6, gap=6)

add_card(s, 6.83, 1.18, 5.95, 2.72, fill=WHITE, border=BORDER, accent_left=BLUE)
add_text(s, 7.06, 1.30, 5.55, 2.48, [
    "# 2. What We Built",
    "- 3,000 verified 80-step SIMP ground-truth samples on a 120 × 60 Q4 mesh with 4-corner nodal-to-element encoding.",
    "- Physics-Induced TopoUNet (8.74M params): Green's potentials (φ), FiLM thickness dials (γ, β), 8×16 attention, and Newton volume shift (μ).",
    "- Stage 2 SIMP-Judge RL loop: live 8-thread FEA critic with a 0.06 virtual floor, 1-step OC teacher, and 3.5× thin-strut mask.",
], size=12.4, gap=6)

add_card(s, 0.55, 4.16, 5.95, 2.76, fill=GREEN_TINT, border=BORDER, accent_left=GREEN)
add_text(s, 0.78, 4.28, 5.55, 2.52, [
    "# 3. Headline Results",
    ("804× Single-Pass Speedup: ", "10–28 ms per beam on a laptop GPU with exact volume enforcement (ΔVf = 0.0000)."),
    ("95% – 97% Engineering Reliability: ", "With 5 fast OC polish steps (4.17 s, 5.4×–11.5× faster than SIMP), achieves 1.01×–1.02× median compliance parity."),
    ("Unseen Generalization: ", "87.5% pass across 24 out-of-dataset sweeps (100% for Vf ≥ 0.35)."),
], size=12.4, gap=6)

add_card(s, 6.83, 4.16, 5.95, 2.76, fill=SLATE_TINT, border=BORDER, accent_left=RED)
add_text(s, 7.06, 4.28, 5.55, 2.52, [
    "# 4. Honest Limitations & Future Work",
    ("Not Claiming to Beat SIMP: ", "SIMP remains the 1.00× mathematical optimum; our contribution is speed at comparable safety."),
    ("0-FEA Gap on Random Fixtures: ", "Pure 0-FEA inference (28 ms) passes 57% of strict 5-constraint random tests — 2–5 OC steps are still needed for safety-critical parts."),
    ("Ultra-Low Volume (Vf < 0.35): ", "Slender 1–2 px trusses remain sensitive to buckling; extending to finer meshes & 3D hex grids is our next step."),
], size=12.2, gap=6)

notes(s, "Close honestly and confidently: summarize why pixel CNNs failed, how embedding physics into both the U-Net and the RL critic fixed it, when to use 28 ms pure inference vs. 4 s hybrid polish, and where future work lies.")


# ==============================================================================
# Save Presentation Safely
# ==============================================================================
out = os.path.join(BASE, "Topology_Optimization_Presentation.pptx")
try:
    prs.save(out)
except PermissionError:
    i = 2
    while True:
        alt = os.path.join(BASE, f"Topology_Optimization_Presentation_v{i}.pptx")
        try:
            prs.save(alt)
            out = alt
            break
        except PermissionError:
            i += 1

print("=" * 64)
print(f"SAVED {TOTAL_SLIDES}-SLIDE PRESENTATION:", out)
print("=" * 64)
