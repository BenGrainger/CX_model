#!/usr/bin/env python
"""
cx_schematic_insect.py — the INSECT (Drosophila) REDUCED central-complex circuit,
drawn in the same visual grammar as cx_schematic.py (the crab) so the two can be
compared side by side.

This is "Figure 1": the reduced circuit = E-PG <-> P-EG recurrence + Δ7 global
inhibition, with P-EN removed. Two neuropils only — a single EB (one ring) and the
PB. No fan-shaped body, and no toroidal wrap drawn (connections shown linearly).

Key contrasts vs the crab (cx_schematic.py):
  * ONE EB (single ring)                    — crab has two EBs (+ two offset CB copies)
  * E-PG <-> P-EG are IPSILATERAL loops     — crab adds a contralateral cP-EG crossing
  * Δ7 is BROAD / GLOBAL inhibition         — crab's Δ6 is structured (2 in, distal out)

Run:  conda activate base && python cx_schematic_insect.py
Out:  cx_schematic_insect.{png,pdf,svg}
"""
import pathlib

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from cx_schematic import COL, arrow          # reuse the crab palette + arrow helper

plt.rcParams["svg.fonttype"] = "none"
HERE = pathlib.Path(__file__).resolve().parent

# --------------------------------------------------------------------------- geometry
N_EB = 8                    # EB wedges (single ring)
N_PB = 16                   # PB glomeruli: 8 Left | 8 Right
HALF = N_PB // 2            # = 8
ROW_H = 1.0
GAP = 1.8                   # midline gap in the PB (L | R)

EB = dict(x=5.0, w=0.55)    # same x as the crab's PCXN, for overlay comparison
PB = dict(x=10.0, w=0.50)


def y_of(row):
    """PB glomerulus row centre (0 = top). Midline gap inserted at HALF."""
    y = (N_PB - 1 - row) * ROW_H
    if row >= HALF:
        y -= GAP
    return y + 0.5 * ROW_H


_PB_TOP = y_of(0) + 0.5 * ROW_H
_PB_BOT = y_of(N_PB - 1) - 0.5 * ROW_H
EB_H = (_PB_TOP - _PB_BOT) / N_EB          # EB cell height (spans full PB height)


def eb_y(w):
    return _PB_TOP - (w + 0.5) * EB_H


def pb_label(row):
    return "L%d" % (HALF - row) if row < HALF else "R%d" % (row - HALF + 1)

def pb_row(lab):
    s, k = lab[0], int(lab[1:])
    return HALF - k if s == "L" else HALF + k - 1


def pb_edge(row, side):
    return (PB["x"] + (PB["w"] if side == "r" else -PB["w"]), y_of(row))

def eb_edge(w, side):
    return (EB["x"] + (EB["w"] if side == "r" else -EB["w"]), eb_y(w))


def draw_pb(ax):
    """PB as two half-boxes (L | R) with the midline gap, anatomical labels inside."""
    x, w = PB["x"], PB["w"]
    for rows in [range(0, HALF), range(HALF, N_PB)]:
        rows = list(rows)
        top = y_of(rows[0]) + 0.5 * ROW_H
        bot = y_of(rows[-1]) - 0.5 * ROW_H
        ax.add_patch(FancyBboxPatch((x - w, bot), 2 * w, top - bot,
                     boxstyle="round,pad=0.02,rounding_size=0.28", linewidth=1.6,
                     edgecolor=COL["box_edge"], facecolor=COL["box_face"], zorder=1))
        for r in rows:
            yc = y_of(r)
            ax.add_patch(plt.Rectangle((x - w, yc - 0.5 * ROW_H), 2 * w, ROW_H,
                         fill=False, edgecolor=COL["cell"], linewidth=0.6, zorder=2))
            ax.text(x - w + 0.12, yc, pb_label(r), fontsize=7, color="#777777",
                    va="center", ha="left", zorder=3)
    ax.text(x, _PB_BOT - 0.7, "PB", ha="center", va="top", fontsize=15,
            fontweight="bold", color=COL["label"])


def draw_eb(ax):
    """EB as a single ring (drawn linearly — no toroidal wrap)."""
    x, w = EB["x"], EB["w"]
    ax.add_patch(FancyBboxPatch((x - w, _PB_BOT), 2 * w, _PB_TOP - _PB_BOT,
                 boxstyle="round,pad=0.02,rounding_size=0.28", linewidth=1.6,
                 edgecolor=COL["box_edge"], facecolor=COL["box_face"], zorder=1))
    for w_i in range(N_EB):
        yc = eb_y(w_i)
        ax.add_patch(plt.Rectangle((x - w, yc - 0.5 * EB_H), 2 * w, EB_H,
                     fill=False, edgecolor=COL["cell"], linewidth=0.6, zorder=2))
        ax.text(x, yc, "%d" % (w_i + 1), fontsize=7, color="#999999",
                va="center", ha="center", zorder=3)
    ax.text(x, _PB_BOT - 0.7, "EB", ha="center", va="top", fontsize=15,
            fontweight="bold", color=COL["label"])
    ax.text(x, _PB_BOT - 1.4, "single ring (one bump)", ha="center", va="top",
            fontsize=8.5, color="#666666")


def build():
    fig, ax = plt.subplots(figsize=(12, 9))

    draw_eb(ax)
    draw_pb(ax)

    # midline (L | R) across the PB
    ymid = (y_of(HALF - 1) + y_of(HALF)) / 2
    ax.plot([EB["x"] - EB["w"] - 0.3, PB["x"] + PB["w"] + 0.3], [ymid, ymid],
            ls=(0, (6, 4)), color=COL["midline"], lw=1.1, zorder=0.5)
    ax.text(PB["x"] + PB["w"] + 0.45, ymid, "L | R", fontsize=8,
            color=COL["midline"], va="center")

    # ===================================================================== wiring
    # each EB wedge w is represented TWICE in the PB (once per half). L runs in the
    # SAME direction as the EB: wedge w -> L(8-w) and R(w+1) (no mirror flip on L).
    for w in range(N_EB):
        rL, rR = pb_row("L%d" % (N_EB - w)), pb_row("R%d" % (w + 1))
        # black — E-PG : EB -> PB (both halves)
        arrow(ax, eb_edge(w, "r"), pb_edge(rL, "l"), COL["epg"], rad=0.0,
              lw=1.0, alpha=0.85, head=5)
        arrow(ax, eb_edge(w, "r"), pb_edge(rR, "l"), COL["epg"], rad=0.0,
              lw=1.0, alpha=0.85, head=5)
        # green — P-EG : PB -> EB, IPSILATERAL (same wedge, no crossing)
        arrow(ax, pb_edge(rL, "l"), eb_edge(w, "r"), COL["ipsi"], rad=0.12,
              lw=1.0, alpha=0.8, head=5)
        arrow(ax, pb_edge(rR, "l"), eb_edge(w, "r"), COL["ipsi"], rad=-0.12,
              lw=1.0, alpha=0.8, head=5)

    # ---- Δ7 : BROAD / GLOBAL inhibition. One representative cell that pools from
    # the WHOLE PB (all glomeruli) and inhibits the WHOLE PB (unstructured).
    cin, cout = COL["intern"], COL["inhib"]
    xb = PB["x"] + PB["w"] + 0.95
    pb_r = PB["x"] + PB["w"]
    ax.plot([xb, xb], [y_of(N_PB - 1), y_of(0)], color=cin, lw=2.2, zorder=5)  # backbone
    for r in range(N_PB):
        yt = y_of(r)
        # input: every E-PG -> Δ7  (arrow into backbone)
        arrow(ax, (pb_r + 0.02, yt), (xb, yt), cin, rad=0.0, lw=0.7, alpha=0.7,
              head=3, zorder=6)
        # inhibition: Δ7 -> every P-EG  (line out, dot terminal), slightly offset
        ax.plot([xb + 0.18, pb_r + 0.02], [yt - 0.18, yt - 0.18], color=cout,
                lw=0.7, alpha=0.7, zorder=5)
        ax.plot([pb_r + 0.04], [yt - 0.18], marker="o", ms=3, mfc=cout, mec=cout,
                zorder=7)
    ax.plot([xb + 0.18, xb + 0.18], [y_of(N_PB - 1) - 0.18, y_of(0) - 0.18],
            color=cout, lw=2.0, zorder=5)                                   # output rail
    ax.text(xb + 0.45, (y_of(0) + y_of(N_PB - 1)) / 2, "one Δ7 (of several)\n"
            "BROAD / GLOBAL:\npools ALL E-PG,\ninhibits ALL P-EG\n(unstructured)",
            color=cin, fontsize=8.5, va="center", ha="left", fontweight="bold")

    # ===================================================================== legend
    lx, ly = 0.2, y_of(0) + 1.2
    ax.text(lx, ly + 0.55, "projection classes", fontsize=10, fontweight="bold")
    key = [("E-PG  (EB → PB)", COL["epg"]),
           ("P-EG  (PB → EB, ipsilateral)", COL["ipsi"]),
           ("Δ7 input (E-PG → Δ7, broad)", COL["intern"]),
           ("Δ7 inhibition (Δ7 → P-EG, broad) ●", COL["inhib"])]
    for i, (txt, c) in enumerate(key):
        yy = ly - i * 0.5
        ax.plot([lx, lx + 0.7], [yy, yy], color=c, lw=2.2)
        ax.text(lx + 0.85, yy, txt, fontsize=8.5, va="center")

    ax.set_title("Insect (Drosophila) reduced central-complex circuit  —  Figure 1",
                 fontsize=16, fontweight="bold", pad=14)
    ax.text((EB["x"] + PB["x"]) / 2, _PB_BOT - 2.4,
            "reduced circuit: E-PG ↔ P-EG (ipsilateral) + Δ7 global inhibition   (P-EN removed)",
            ha="center", va="top", fontsize=9, color="#333333")

    ax.set_xlim(-0.6, xb + 2.6)
    ax.set_ylim(_PB_BOT - 3.0, y_of(0) + 2.2)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        out = HERE / f"cx_schematic_insect.{ext}"
        fig.savefig(out, dpi=200, bbox_inches="tight")
        print("saved ->", out)


if __name__ == "__main__":
    build()
