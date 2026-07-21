#!/usr/bin/env python
"""
cx_schematic.py — neat, vector schematic of the crab central-complex wiring,
redrawn from Ben's hand sketch (PB — PCXN — CB, with a horizontal L/R midline).

This is a *diagram*, not a simulation: every neuropil is a column of glomeruli
and every projection class is a colour-coded bundle of arrows. All routing is
defined in plain tables at the top of `build()` so wires are trivial to correct.

Reading of the sketch (left→right = CB, PCXN, PB; top/bottom split = L/R hemis):
  * black  E-PG (→)  : PCXN column  →  PB, same glomerulus (rightward)
  * blue   contra    : PB → PCXN, crossing the midline (steep diagonals)
  * green  ipsi      : PB → PCXN, within hemisphere (shallow diagonals)
  * red    columnar  : PCXN → CB (and the recurrent hooks inside CB)
  * red ticks (far R): inputs onto PB

Run:  conda activate base && python cx_schematic.py
Out:  schematic/cx_schematic.png  and  .pdf  (vector)
"""
import pathlib

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, PathPatch
from matplotlib.path import Path
from matplotlib.transforms import Affine2D

plt.rcParams["svg.fonttype"] = "none"   # keep text as editable text in the SVG

ROTATE = True   # flip the whole diagram 90° (geometry rotates; text stays upright)

HERE = pathlib.Path(__file__).resolve().parent

# ----------------------------------------------------------------------------- palette
COL = dict(
    box_face="#f4f4f2", box_edge="#2b2b2b",
    cell="#d7d7d2", midline="#555555",
    epg="#1a1a1a",        # black  — E-PG, PCXN -> PB
    contra="#2f6fd0",     # blue   — PB -> PCXN crossing
    ipsi="#2ca05a",       # green  — PB -> PCXN ipsilateral
    columnar="#8a8a8a",   # grey   — PCXN <-> CB (undirected)
    intern="#7b3fb8",     # purple — PB-PB interneuron (Δ7) backbone + input
    inhib="#d1483f",      # red    — inhibitory output terminals
    label="#1a1a1a",
)

# the 7 Δ6 interneuron colours (Okabe–Ito), shared by both panels
PALETTE7 = ["#CC79A7", "#009E73", "#D55E00", "#E69F00", "#F0E442", "#56B4E9", "#0072B2"]

# --------------------------------------------------------------------------- geometry
N = 14                     # 7 columns per hemisphere (7 top L | 7 bottom R)
HALF = N // 2              # = 7
ROW_H = 1.0
GAP = 1.8                  # gap between the two halves (the two EBs)

# x centre and half-width of each neuropil column.
# The CB is TWO offset copies (one per hemisphere / EB), NOT one midline-straddling
# block: the LEFT copy (EB1) is offset toward the right, the RIGHT copy (EB2) toward
# the left, and they are vertically staggered so they read as two distinct copies.
CB_EB1 = dict(x=0.95, w=0.40, yshift=+0.85)   # left  copy — side by side, offset up
CB_EB2 = dict(x=0.15, w=0.40, yshift=-0.85)   # right copy — side by side, offset down
PCXN = dict(x=5.0, w=0.55)
PB = dict(x=10.0, w=0.50)
INPUT_X = 11.6             # far-right input ticks


def round_box(ax, x0, y0, w, h, r, **kw):
    """A rounded rectangle built from real Path geometry (data coords) so it
    rotates cleanly under an affine transform (unlike FancyBboxPatch)."""
    r = min(r, w / 2, h / 2)
    x1, y1 = x0 + w, y0 + h
    verts = [(x0 + r, y0), (x1 - r, y0), (x1, y0), (x1, y0 + r),
             (x1, y1 - r), (x1, y1), (x1 - r, y1),
             (x0 + r, y1), (x0, y1), (x0, y1 - r),
             (x0, y0 + r), (x0, y0), (x0 + r, y0)]
    codes = [Path.MOVETO, Path.LINETO, Path.CURVE3, Path.CURVE3,
             Path.LINETO, Path.CURVE3, Path.CURVE3,
             Path.LINETO, Path.CURVE3, Path.CURVE3,
             Path.LINETO, Path.CURVE3, Path.CURVE3]
    p = PathPatch(Path(verts, codes), **kw)
    ax.add_patch(p)
    return p


def y_of(row):
    """Vertical centre of a glomerulus row (0 = top). Midline gap inserted at HALF."""
    y = (N - 1 - row) * ROW_H
    if row >= HALF:
        y -= GAP
    return y + 0.5 * ROW_H


# --- anatomical (1-indexed) PB glomerulus labels; L1 & R1 sit next to the midline
#     top half  = Left  PB : L7 L6 L5 L4 L3 L2 L1   (row 0 -> L7 ... row 6 -> L1)
#     bottom    = Right PB : R1 R2 R3 R4 R5 R6 R7   (row 7 -> R1 ... row 13 -> R7)
def pb_label(row):
    return f"L{HALF - row}" if row < HALF else f"R{row - HALF + 1}"

def pb_row(label):
    side, k = label[0], int(label[1:])
    return HALF - k if side == "L" else HALF + k - 1

# One colour per Δ6 interneuron / heading (ColorBrewer Dark2 — print-friendly qualitative).
# Interneuron h pools the input pair L(h+1) & R(HALF-h), which share this colour.
PB_PALETTE = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02", "#a6761d"]

def wedge_of_row(row):
    """Which Δ6 interneuron (heading h) has its INPUT at this PB glomerulus."""
    lab = pb_label(row)
    side, k = lab[0], int(lab[1:])
    return (k - 1) if side == "L" else (HALF - k)

def wedge_color(row):
    return PB_PALETTE[wedge_of_row(row)]


def draw_neuropil(ax, col, label, sub="", half_labels=None):
    """Draw a neuropil as TWO separate half-boxes (top hemisphere | bottom
    hemisphere) with the midline gap between them."""
    x, w = col["x"], col["w"]
    for hi, rows in enumerate([range(0, HALF), range(HALF, N)]):
        rows = list(rows)
        top = y_of(rows[0]) + 0.5 * ROW_H
        bot = y_of(rows[-1]) - 0.5 * ROW_H
        round_box(ax, x - w, bot, 2 * w, top - bot, 0.28,
                  linewidth=1.6, edgecolor=COL["box_edge"],
                  facecolor=COL["box_face"], zorder=1)
        for row in rows[1:]:                        # cell dividers as lines
            yb = y_of(row) + 0.5 * ROW_H
            ax.plot([x - w, x + w], [yb, yb], color=COL["cell"], lw=0.6, zorder=2)
        if half_labels:
            ax.text(x, (top + bot) / 2, half_labels[hi], ha="center", va="center",
                    fontsize=8, color="#999999", rotation=90, zorder=3)
    # label to the LEFT of the diagram (row label), grey
    ax.text(x, y_of(0) + 1.5, label, ha="center", va="center",
            fontsize=15, fontweight="bold", color="#8a8a8a")


def cb_cell_y(k, yshift):
    """Vertical centre of CB copy cell k (0..HALF-1). Each CB copy is a full 7-wedge
    ring, centred on the figure midline and shifted by `yshift`."""
    center = (y_of(0) + y_of(N - 1)) / 2
    return center + ((HALF - 1) / 2 - k) * ROW_H + yshift


def cb_edge(cb, k, side):
    x = cb["x"] + (cb["w"] if side == "r" else -cb["w"])
    return (x, cb_cell_y(k, cb["yshift"]))


def draw_cb_copy(ax, cb, label):
    x, w, ys = cb["x"], cb["w"], cb["yshift"]
    top = cb_cell_y(0, ys) + 0.5 * ROW_H
    bot = cb_cell_y(HALF - 1, ys) - 0.5 * ROW_H
    round_box(ax, x - w, bot, 2 * w, top - bot, 0.28,
              linewidth=1.6, edgecolor=COL["box_edge"],
              facecolor=COL["box_face"], zorder=1)
    for k in range(1, HALF):                        # cell dividers as lines
        yb = cb_cell_y(k, ys) + 0.5 * ROW_H
        ax.plot([x - w, x + w], [yb, yb], color=COL["cell"], lw=0.6, zorder=2)
    ax.text(x, bot - 0.35, label, ha="center", va="top", fontsize=8.5,
            color="#666666")


def arrow(ax, p0, p1, color, rad=0.0, lw=1.4, alpha=0.9, head=6, zorder=4, ls="-",
          shrinkB=1.5):
    a = FancyArrowPatch(p0, p1, connectionstyle=f"arc3,rad={rad}",
                        arrowstyle=f"-|>,head_length={head},head_width={head*0.6}",
                        mutation_scale=1.0, linewidth=lw, color=color, linestyle=ls,
                        alpha=alpha, zorder=zorder, shrinkA=1.5, shrinkB=shrinkB)
    ax.add_patch(a)


def edge(col, row, side):
    """(x, y) on the left/right face of a neuropil column, at a given row."""
    x = col["x"] + (col["w"] if side == "r" else -col["w"])
    return (x, y_of(row))


def draw_delta6(ax):
    """PB–PB (Δ6) interneuron connectivity panel (colour-coded), from delta6_plot.py:
    inputs (top PB) -> interneurons -> outputs (bottom PB)."""
    from matplotlib.patches import Rectangle, Ellipse
    H, BOX_W, BOX_H = 975, 92, 64
    fy = lambda y: H - y
    boxes = [
        (184, 470, "#92278f", "R7", 230), (290, 470, "#3aa935", "R6", 336),
        (396, 470, "#ed1c24", "R5", 442), (502, 470, "#f7941e", "R4", 548),
        (608, 470, "#ec008c", "R3", 654), (714, 470, "#c6cf1e", "R2", 760),
        (820, 470, "#27aae1", "R1", 866), (1000, 470, "#92278f", "L1", 1046),
        (1106, 470, "#3aa935", "L2", 1152), (1212, 470, "#ed1c24", "L3", 1258),
        (1318, 470, "#f7941e", "L4", 1364), (1424, 470, "#ec008c", "L5", 1470),
        (1530, 470, "#c6cf1e", "L6", 1576), (1636, 470, "#27aae1", "L7", 1682),
        (184, 860, "#92278f", "R7", 230), (290, 860, "#3aa935", "R6", 336),
        (396, 860, "#ed1c24", "R5", 442), (502, 860, "#f7941e", "R4", 548),
        (608, 860, "#ec008c", "R3", 654), (714, 860, "#c6cf1e", "R2", 760),
        (820, 860, "#27aae1", "R1", 866), (1000, 860, "#92278f", "L1", 1046),
        (1106, 860, "#3aa935", "L2", 1152), (1212, 860, "#ed1c24", "L3", 1258),
        (1318, 860, "#f7941e", "L4", 1364), (1424, 860, "#ec008c", "L5", 1470),
        (1530, 860, "#c6cf1e", "L6", 1576), (1636, 860, "#27aae1", "L7", 1682),
    ]
    cells = [
        (500, 250, "#92278f", "R7 L1"), (652, 250, "#3aa935", "R6 L2"),
        (804, 250, "#ed1c24", "R5 L3"), (956, 250, "#f7941e", "R4 L4"),
        (1108, 250, "#ec008c", "R3 L5"), (1260, 250, "#c6cf1e", "R2 L6"),
        (1412, 250, "#27aae1", "R1 L7"), (500, 640, "#92278f", "R7 L1"),
        (652, 640, "#3aa935", "R6 L2"), (804, 640, "#ed1c24", "R5 L3"),
        (956, 640, "#f7941e", "R4 L4"), (1108, 640, "#ec008c", "R3 L5"),
        (1260, 640, "#c6cf1e", "R2 L6"), (1412, 640, "#27aae1", "R1 L7"),
    ]
    input_arrows = [
        (230, 470, 487, 267, "#92278f"), (1046, 470, 513, 267, "#92278f"),
        (336, 470, 639, 267, "#3aa935"), (1152, 470, 665, 267, "#3aa935"),
        (442, 470, 791, 267, "#ed1c24"), (1258, 470, 817, 267, "#ed1c24"),
        (548, 470, 943, 267, "#f7941e"), (1364, 470, 969, 267, "#f7941e"),
        (654, 470, 1095, 267, "#ec008c"), (1470, 470, 1121, 267, "#ec008c"),
        (760, 470, 1247, 267, "#c6cf1e"), (1576, 470, 1273, 267, "#c6cf1e"),
        (866, 470, 1399, 267, "#27aae1"), (1682, 470, 1425, 267, "#27aae1"),
    ]
    output_arrows = [
        (500, 656, 442, 858, "#92278f"), (500, 656, 1258, 858, "#92278f"),
        (500, 656, 548, 858, "#92278f"), (500, 656, 1364, 858, "#92278f"),
        (500, 656, 654, 858, "#92278f"), (500, 656, 1470, 858, "#92278f"),
        (500, 656, 760, 858, "#92278f"), (500, 656, 1576, 858, "#92278f"),
        (652, 656, 548, 858, "#3aa935"), (652, 656, 1364, 858, "#3aa935"),
        (652, 656, 654, 858, "#3aa935"), (652, 656, 1470, 858, "#3aa935"),
        (652, 656, 760, 858, "#3aa935"), (652, 656, 1576, 858, "#3aa935"),
        (652, 656, 866, 858, "#3aa935"), (652, 656, 1682, 858, "#3aa935"),
        (804, 656, 654, 858, "#ed1c24"), (804, 656, 1470, 858, "#ed1c24"),
        (804, 656, 760, 858, "#ed1c24"), (804, 656, 1576, 858, "#ed1c24"),
        (804, 656, 866, 858, "#ed1c24"), (804, 656, 1682, 858, "#ed1c24"),
        (804, 656, 230, 858, "#ed1c24"), (804, 656, 1046, 858, "#ed1c24"),
        (956, 656, 760, 858, "#f7941e"), (956, 656, 1576, 858, "#f7941e"),
        (956, 656, 866, 858, "#f7941e"), (956, 656, 1682, 858, "#f7941e"),
        (956, 656, 230, 858, "#f7941e"), (956, 656, 1046, 858, "#f7941e"),
        (956, 656, 336, 858, "#f7941e"), (956, 656, 1152, 858, "#f7941e"),
        (1108, 656, 866, 858, "#ec008c"), (1108, 656, 1682, 858, "#ec008c"),
        (1108, 656, 230, 858, "#ec008c"), (1108, 656, 1046, 858, "#ec008c"),
        (1108, 656, 336, 858, "#ec008c"), (1108, 656, 1152, 858, "#ec008c"),
        (1108, 656, 442, 858, "#ec008c"), (1108, 656, 1258, 858, "#ec008c"),
        (1260, 656, 230, 858, "#c6cf1e"), (1260, 656, 1046, 858, "#c6cf1e"),
        (1260, 656, 336, 858, "#c6cf1e"), (1260, 656, 1152, 858, "#c6cf1e"),
        (1260, 656, 442, 858, "#c6cf1e"), (1260, 656, 1258, 858, "#c6cf1e"),
        (1260, 656, 548, 858, "#c6cf1e"), (1260, 656, 1364, 858, "#c6cf1e"),
        (1412, 656, 336, 858, "#27aae1"), (1412, 656, 1152, 858, "#27aae1"),
        (1412, 656, 442, 858, "#27aae1"), (1412, 656, 1258, 858, "#27aae1"),
        (1412, 656, 548, 858, "#27aae1"), (1412, 656, 1364, 858, "#27aae1"),
        (1412, 656, 654, 858, "#27aae1"), (1412, 656, 1470, 858, "#27aae1"),
    ]
    # compress PB glomerulus spacing (106 -> 70) but KEEP the R1<->L1 midline gap.
    # remap each box-centre x; apply the same remap to arrow endpoints on the boxes.
    XMAP = {230: 446, 336: 516, 442: 586, 548: 656, 654: 726, 760: 796, 866: 866,
            1046: 1046, 1152: 1116, 1258: 1186, 1364: 1256, 1470: 1326,
            1576: 1396, 1682: 1466}
    rx = lambda x: XMAP.get(x, x)

    import matplotlib.patheffects as pe
    GREY = "#cfcfcf"
    # recolour the 7 columns with the Okabe–Ito colour-blind-safe palette
    CMAP = {"#92278f": "#CC79A7", "#3aa935": "#009E73", "#ed1c24": "#D55E00",
            "#f7941e": "#E69F00", "#ec008c": "#F0E442", "#c6cf1e": "#56B4E9",
            "#27aae1": "#0072B2"}
    recol = lambda c: CMAP.get(c, c)
    mx = lambda x: 1912 - x                     # mirror so L reads on the LEFT, R on the RIGHT
    swap = lambda lab: " ".join(reversed(lab.split()))   # "R7 L1" -> "L1 R7" (L-then-R)

    bw, bh = BOX_W * 0.7, BOX_H * 0.7          # PB boxes reduced 30% (kept centred)
    for x, ty, col, lab, cx in boxes:
        cx = mx(rx(cx))
        vc = ty + BOX_H / 2
        ax.add_patch(Rectangle((cx - bw / 2, fy(vc + bh / 2)), bw, bh,
                     facecolor="white", edgecolor=recol(col), linewidth=2.5, zorder=5))
        ax.text(cx, fy(vc), lab, ha="center", va="center",
                fontsize=13, fontweight="bold", zorder=6)
    for cx0, cy, col, lab in cells:
        cx = mx(cx0)
        greyed = (cy == 640 and lab != "R4 L4")     # outputs: only R4 L4 stays coloured
        c = GREY if greyed else recol(col)
        ax.add_patch(Ellipse((cx, fy(cy)), 56, 30, facecolor="white",
                     edgecolor=c, linewidth=2.5, zorder=5))
        ax.text(cx, fy(cy - 24), swap(lab), ha="center", va="center",
                fontsize=13, fontweight="bold", zorder=6)
    for sx, sy, tx, ty, col in input_arrows:      # top INPUT diagram: plain solid arrows
        p0 = (mx(rx(sx)), fy(sy)); p1 = (mx(tx), fy(ty))
        ax.annotate("", xy=p1, xytext=p0,
                    arrowprops=dict(arrowstyle="-|>", color=recol(col), linewidth=2.4,
                                    mutation_scale=16, shrinkA=0, shrinkB=0))
    for sx, sy, tx, ty, col in output_arrows:
        greyed = sx != 956                          # 956 = L4 R4 output cell
        c = GREY if greyed else recol(col)
        p0 = (mx(sx), fy(sy)); p1 = (mx(rx(tx)), fy(ty))
        ann = ax.annotate("", xy=p1, xytext=p0,
                    arrowprops=dict(arrowstyle="-|>", color=c,
                                    linewidth=1.2 if greyed else 2.6,
                                    mutation_scale=13 if greyed else 19,
                                    alpha=0.92, shrinkA=0, shrinkB=0))
        ann.arrow_patch.set_zorder(2 if greyed else 9)   # colour always in front of grey
        if not greyed:                              # L4 R4 orange: white outline
            ann.arrow_patch.set_path_effects([pe.withStroke(linewidth=5.5, foreground="white")])

    # dashed INPUT arrows for the highlighted L4 R4 neuron, shown in the output diagram:
    # from the L4 and R4 boxes UP into the L4 R4 interneuron.
    l4r4 = recol("#f7941e")
    cellpt = (956, fy(655))                          # bottom of the L4 R4 output cell
    for boxc in (656, 1256):                          # L4 (left) and R4 (right) boxes
        p0 = (boxc, fy(869.6)); p1 = cellpt
        ann = ax.annotate("", xy=p1, xytext=p0,
                    arrowprops=dict(arrowstyle="-|>", color=l4r4, linewidth=2.6,
                                    mutation_scale=18, shrinkA=0, shrinkB=0,
                                    linestyle=(0, (4, 2))))
        ann.arrow_patch.set_zorder(9)
        ann.arrow_patch.set_path_effects([pe.withStroke(linewidth=5.0, foreground="white")])
        ang = np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
        ax.text((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2, "input", fontsize=10,
                fontweight="bold", color=l4r4, rotation=ang, rotation_mode="anchor",
                ha="center", va="bottom", zorder=12,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.92, pad=1.5))
    ax.set_xlim(360, 1550)
    ax.set_ylim(0, 812)                        # trim empty top so the title hugs the diagram
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Proposed PB–PB (Δ6) interneuron connectivity",
                 fontsize=17, fontweight="bold", pad=6)
    # subheading beneath the title
    ax.text(956, 808, "in phase driven, opposite phase inhibition", fontsize=12.5,
            fontweight="bold", style="italic", color="#333333", ha="center", va="top")


def build():
    if ROTATE:
        fig, (ax, ax2) = plt.subplots(1, 2, figsize=(20, 9.2),
                                      gridspec_kw=dict(width_ratios=[1.0, 1.0]))
    else:
        fig, ax = plt.subplots(figsize=(19, 9))
        ax2 = None

    # ---- neuropils
    # enclosing rounded "CB" container: its left/right edges COINCIDE with the
    # outside edges of the left & right CB copies, and it is EXTENDED vertically.
    cb_left = CB_EB2["x"] - CB_EB2["w"]        # outside (left) edge of the left copy
    cb_right = CB_EB1["x"] + CB_EB1["w"]       # outside (right) edge of the right copy
    cb_top = cb_cell_y(0, CB_EB1["yshift"]) + 0.5 * ROW_H
    cb_bot = cb_cell_y(HALF - 1, CB_EB2["yshift"]) - 0.5 * ROW_H
    vext = 2.6                                 # vertical extension, both directions
    round_box(ax, cb_left, cb_bot - vext, cb_right - cb_left,
              (cb_top - cb_bot) + 2 * vext, 0.6, linewidth=1.8,
              edgecolor=COL["box_edge"], facecolor="none", zorder=0.6)

    draw_cb_copy(ax, CB_EB1, "")     # left copy, offset toward the right
    draw_cb_copy(ax, CB_EB2, "")     # right copy, offset toward the left
    ax.text((CB_EB1["x"] + CB_EB2["x"]) / 2, y_of(0) + 1.5, "CB",
            ha="center", va="center", fontsize=15, fontweight="bold", color="#8a8a8a")
    draw_neuropil(ax, PCXN, "PCXN")
    draw_neuropil(ax, PB, "PB")
    # anatomical glomerulus labels centred in each PB cell (L7..L1 | R1..R7),
    # matching the bold black style of the Δ6 panel's glomerulus boxes
    for row in range(N):
        ax.text(PB["x"], y_of(row), pb_label(row),
                fontsize=13, fontweight="bold", color="black",
                va="center", ha="center", zorder=3)
    # midline value (used to centre labels); line + L|R label intentionally omitted
    ymid = (y_of(HALF - 1) + y_of(HALF)) / 2

    # ======================================================================= wiring
    # green — PPC (E-PG): PCXN[g] -> PB[g] (same glomerulus, rightward)
    for g in range(N):
        arrow(ax, edge(PCXN, g, "r"), edge(PB, g, "l"),
              COL["ipsi"], rad=0.0, lw=1.9, alpha=0.9, head=5)

    FW = 0.35     # ~one font width (offsets are along y = the rotated horizontal)

    # green — ipsilateral: PB[g] -> PCXN[g], SAME glomerulus. Whole arrow shifted
    # one font width to the LEFT (rotated view) so it clears the black E-PG arrow.
    for g in range(N):
        p0 = edge(PB, g, "l"); p1 = edge(PCXN, g, "r")
        arrow(ax, (p0[0], p0[1] + FW), (p1[0], p1[1] + FW),
              COL["ipsi"], rad=0.12, lw=1.9, alpha=0.85, head=5, shrinkB=0)

    # blue — contralateral: bidirectional, each hemisphere into the other with a
    # fixed offset (HALF). Two parallel families (L->R and R->L), NOT a mirror.
    # The ARROWHEAD (PCXN end) is shifted one font width to the RIGHT.
    for g in range(HALF):                       # L PB -> R PCXN
        p1 = edge(PCXN, g + HALF, "r")
        arrow(ax, edge(PB, g, "l"), (p1[0], p1[1] - FW),
              COL["contra"], rad=0.0, lw=1.9, alpha=0.75, head=5, shrinkB=0)
    for g in range(HALF, N):                     # R PB -> L PCXN
        p1 = edge(PCXN, g - HALF, "r")
        arrow(ax, edge(PB, g, "l"), (p1[0], p1[1] - FW),
              COL["contra"], rad=0.0, lw=1.9, alpha=0.75, head=5, shrinkB=0)

    # columnar PCXN <-> CB, CONTRALATERAL (crossed). THREE arbours at each wedge
    # position — one blue, one green, one black — slightly offset so all show.
    #   left EB (rows 0..6) <-> right CB (CB_EB2) ; right EB (rows 7..13) <-> left CB (CB_EB1)
    CB_COLS = [COL["contra"], COL["ipsi"]]     # blue, green (black arbour removed)
    CB_OFF = [-0.12, 0.12]
    for k in range(HALF):
        for c, off in zip(CB_COLS, CB_OFF):
            p0 = edge(PCXN, k, "l"); p1 = cb_edge(CB_EB2, k, "r")
            ax.plot([p0[0], p1[0]], [p0[1] + off, p1[1] + off], color=c,
                    lw=1.6, alpha=0.9, zorder=4, ls=(0, (5, 3)))
            p0 = edge(PCXN, HALF + k, "l"); p1 = cb_edge(CB_EB1, k, "r")
            ax.plot([p0[0], p1[0]], [p0[1] + off, p1[1] + off], color=c,
                    lw=1.6, alpha=0.9, zorder=4, ls=(0, (5, 3)))
    # label on the PCXN -> CB projections
    cb_mid_x = (PCXN["x"] + (cb_left + cb_right) / 2) / 2
    ax.text(cb_mid_x, ymid, "PPCP + PPC tertiary CB projection",
            fontsize=11, fontweight="bold", color="black", ha="center", va="center",
            zorder=8, bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.5))

    # BLUE DASHED arrow — the contralateral cP-EG neuron ALSO sends an IPSILATERAL
    # projection (same-hemisphere EB). Drawn PB[g] -> PCXN[g], directed.
    for g in range(N):
        arrow(ax, edge(PB, g, "l"), edge(PCXN, g, "r"), COL["contra"],
              rad=-0.12, lw=1.7, alpha=0.9, head=5, ls=(0, (4, 2)), shrinkB=0)

    # ---- PB-PB (Δ6) interneurons shown as colour-coded circles above the PB
    # (copies of the interneuron nodes in the right panel; no names). One thick
    # arrow from each PB hemisphere points up into the row, marking the PB input.
    pb_r = PB["x"] + PB["w"]
    cxr = pb_r + 1.0                             # radial position of the interneuron row
    circ_ys = [y_of(0) - (i + 0.5) * (y_of(0) - y_of(N - 1)) / 7 for i in range(7)]
    _t = np.linspace(0, 2 * np.pi, 60)          # ovals as polygons (rotate cleanly)
    for yi, ccol in zip(circ_ys, PALETTE7):
        v = np.column_stack([cxr + 0.21 * np.cos(_t), yi + 0.37 * np.sin(_t)])
        ax.add_patch(PathPatch(Path(v), facecolor="white", edgecolor=ccol,
                               linewidth=2.6, zorder=6))
    for yh in (y_of(3), y_of(HALF + 3)):        # per hemisphere: one arrow IN, one OUT
        arrow(ax, (pb_r + 0.05, yh + 0.17), (cxr - 0.42, yh + 0.17), "black",
              rad=0.0, lw=2.8, head=9, zorder=5)      # PB -> interneurons (input)
        arrow(ax, (cxr - 0.42, yh - 0.17), (pb_r + 0.05, yh - 0.17), "black",
              rad=0.0, lw=2.8, head=9, zorder=5)      # interneurons -> PB (output)
    # row label (left, grey), matching the neuropil labels
    ax.text(cxr, y_of(0) + 1.5, "delta 6\ninterneurons", ha="center", va="center",
            fontsize=13, fontweight="bold", color="#8a8a8a")

    # inline projection labels next to the leftmost PB<->PCXN arrows (no legend)
    ax.text(8.4, y_of(0) + 0.9, "PPC", color=COL["ipsi"], fontsize=12, fontweight="bold",
            ha="center", va="center")
    ax.text(6.6, y_of(0) + 0.9, "PPCP", color=COL["contra"], fontsize=12, fontweight="bold",
            ha="center", va="center")

    if ROTATE:
        # STEP 1+2: rotate every data-coord artist 90° (glyphs stay upright).
        rot = Affine2D().rotate_deg(90)
        for a in ax.get_children():
            if a in (ax.patch, ax.title, ax.xaxis, ax.yaxis):
                continue
            try:
                a.set_transform(rot + a.get_transform())
            except Exception:
                pass
        # limits under (x, y) -> (-y, x); trimmed to the content
        xlo, xhi = CB_EB2["x"] - CB_EB2["w"] - 0.4, PB["x"] + PB["w"] + 1.0
        ylo, yhi = y_of(N - 1) - 2.6, y_of(0) + 2.2
        ax.set_xlim(-yhi, -ylo)
        ax.set_ylim(xlo, xhi + 2.8)          # headroom for the title
        cx_mid = (-yhi + -ylo) / 2
        # title placed just above the content (no floating axes title -> no gap)
        ax.text(cx_mid, xhi + 2.6, "Putative crab head direction circuit",
                fontsize=17, fontweight="bold", ha="center", va="top")
    else:
        ax.set_title("Putative crab head direction circuit",
                     fontsize=16, fontweight="bold", pad=14)
        # legend inline (data coords), far right
        lx, ly = 16.5, y_of(0) + 1.0
        ax.text(lx, ly + 0.55, "projection classes", fontsize=10, fontweight="bold")
        for i, (txt, c, s) in enumerate(key):
            yy = ly - i * 0.5
            ax.plot([lx, lx + 0.7], [yy, yy], color=c, lw=2.2, ls=s)
            ax.text(lx + 0.85, yy, txt, fontsize=8.5, va="center")
        ax.set_xlim(CB_EB2["x"] - CB_EB2["w"] - 0.6, 24.0)
        ax.set_ylim(y_of(N - 1) - 2.6, y_of(0) + 3.0)

    ax.set_aspect("equal")
    ax.axis("off")
    if ax2 is not None:
        draw_delta6(ax2)              # PB–PB (Δ6) connectivity panel on the right
        # FIXED layout: explicit margins, no tight_layout / no auto-crop, so adding
        # text never rebalances the panels.
        fig.subplots_adjust(left=0.005, right=0.995, top=0.926, bottom=0.095, wspace=0.0)
        ax.set_anchor("E")                     # push both panels toward the shared midline
        ax2.set_anchor("W")
        savekw = dict(dpi=200)
    else:
        fig.tight_layout()
        savekw = dict(dpi=200, bbox_inches="tight", pad_inches=0.15)
    for ext in ("png", "pdf", "svg"):
        out = HERE / f"cx_schematic.{ext}"
        fig.savefig(out, **savekw)
        print("saved ->", out)


if __name__ == "__main__":
    build()
