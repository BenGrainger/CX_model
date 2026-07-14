#!/usr/bin/env python
"""
dual_eb_figure.py  —  double-EB (mirror) variant of the Drosophila reduced circuit.

Proposition: keep the reduced fly circuit (P-EG <-> E-PG recurrence + Δ7 global
inhibition, P-EN removed, existing weights) but give it TWO ellipsoid bodies, the
second a mirror of the first. Only the EB recurrent limb (P-EG -> E-PG, the synapse
that physically lives in the EB) gains a second projection — to the MIRROR wedge:

    mir(w) = (8 - w) % 8     # top (0) and bottom (4) fixed; left<->right swapped
                             #   0->0  1->7  2->6  3->5  4->4  5->3  6->2  7->1

No new neurons — the same E-PG/P-EG cells simply gain a 2nd EB projection, i.e. new
edges in the P-EG -> E-PG block. The PB limb (E-PG -> P-EG), Δ7 and the (removed)
P-EN are untouched. Weights are copied from the home-wedge edge, so the two fixed
wedges (0, 4) — which map to themselves in both EBs — receive a doubled projection.

Model resolution note: the fly EB has 16 tiles (2 per wedge); this model runs at
8-wedge resolution, so the within-wedge segment flip is NOT represented — the mirror
acts on whole wedges only.

Because there are no separate EB2 neurons, "EB2" is the mirror-coordinate view of the
same E-PG population: EB1 and EB2 are mirror images, identical whenever the bump is
itself symmetric. The signal to watch is a GHOST bump at mir(w) inside the single
E-PG population (already visible in EB1).

Run (base env has matplotlib; knossos does not):
    conda activate base
    python dual_eb_figure.py
"""
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# reuse the 8-wedge compute helpers (which register the cx_model package + cx)
import reduced_8wedge as base
from cx_model.PBMultiPanelPlot import _MOLASPASS

cx = base.cx
FIG_DIR = base.FIG_DIR

# 8-wedge EB mirror: top (0) and bottom (4) fixed, left<->right swapped
MIR8 = np.array([(8 - w) % 8 for w in range(8)])        # [0 7 6 5 4 3 2 1]


def _epg_mirror_perm():
    """Mirror permutation over the 18 E-PG local indices (matrix cols 32:50).

    Layout: L = 0:8 (wedges 0..7), extra = 8,9 (no clean wedge -> kept in place),
    R = 10:18 (wedges 0..7). Mirror is applied per hemisphere on the wedge index.
    """
    perm = np.arange(18)
    for w in range(8):
        perm[w] = MIR8[w]                 # left hemisphere
        perm[10 + w] = 10 + MIR8[w]       # right hemisphere
    return perm


def _peg_mirror_perm():
    """Mirror permutation over the 16 P-EG local indices (matrix cols 16:32).

    Layout: L = 0:8 (wedges 0..7), R = 8:16 (wedges 0..7). Mirror per hemisphere.
    """
    perm = np.arange(16)
    for w in range(8):
        perm[w] = MIR8[w]                 # left hemisphere
        perm[8 + w] = 8 + MIR8[w]         # right hemisphere
    return perm


def _add_mirror_block(Con, pre, post, target_perm, gain):
    """Add a mirror copy of the Con[pre, post] block, with target columns permuted."""
    block = Con[pre[0]:pre[1], post[0]:post[1]].copy()
    mirror = np.zeros_like(block)
    mirror[:, target_perm] = block            # redirect each target col to its mirror wedge
    Con[pre[0]:pre[1], post[0]:post[1]] = block + gain * mirror


def mirror_eb(Con, gain=1.0, mirror_pb=False):
    """Add the mirror-EB projection(s), scaled by `gain` (gain=1 → equal to the home
    edge; gain=0 → single-EB).

    EB limb (always):  P-EG[wedge w] -> E-PG[wedge w]  gets a copy to E-PG[wedge mir(w)]
                       — the synapse that physically lives in the EB.
    PB limb (mirror_pb): E-PG[wedge w] -> P-EG[wedge w] gets a copy to P-EG[wedge mir(w)]
                       — the return limb; anatomically a PB synapse, so this assumes the
                       mirrored representation exists on the PB side too, not just a 2nd EB.

    Note: scaling `gain` weakens the mirror coupling but does NOT break the w<->mir(w)
    symmetry of the wiring — the fixed wedges (0,4) survive. Genuine symmetry breaking
    needs an asymmetric input/bias (see break_symmetry.py).
    """
    Con = np.array(Con, float)
    _add_mirror_block(Con, (16, 32), (32, 50), _epg_mirror_perm(), gain)   # EB limb P-EG->E-PG
    if mirror_pb:
        _add_mirror_block(Con, (32, 50), (16, 32), _peg_mirror_perm(), gain)  # PB limb E-PG->P-EG
    return Con


def bump_pos(eb, t, w0, w1):
    """Circular bump centroid (wedge units) of an 8xN EB readout over [w0, w1)."""
    theta = 2 * np.pi * np.arange(8) / 8
    m = (t >= w0) & (t < w1)
    prof = eb[:, m].mean(1)
    c = (prof * np.cos(theta)).sum(); s = (prof * np.sin(theta)).sum()
    return (np.arctan2(s, c) % (2 * np.pi)) / (2 * np.pi) * 8


def make_figure(Con, r, out_png, title_suffix="", mirror_pb=False):
    """reduced+mirrored connectivity | cue rate | spikes | E-PG raster | EB1 | EB2."""
    t, N, dt = r["t"], r["N"], r["dt"]
    onset, spikes = r["onset"], r["spikes"]
    eb1 = r["epg_eb"]                 # E-PG in home wedge coordinates
    eb2 = eb1[MIR8]                   # EB2 = mirror-coordinate view of the same cells

    fig = plt.figure(figsize=(16, 10), constrained_layout=True)
    subL, subR = fig.subfigures(1, 2, width_ratios=[1.0, 1.4])

    # ── left: mirrored reduced connectivity ──
    axC = subL.subplots()
    vmax = np.abs(Con).max()
    imC = axC.imshow(Con, cmap="RdBu_r", vmin=-vmax, vmax=vmax, interpolation="nearest")
    centers = [(lo + hi - 1) / 2 for _, lo, hi in base.BLOCKS]
    for _, lo, hi in base.BLOCKS:
        if lo > 0:
            axC.axhline(lo - 0.5, color="k", lw=0.8); axC.axvline(lo - 0.5, color="k", lw=0.8)
    axC.set_xticks(centers); axC.set_xticklabels([b[0] for b in base.BLOCKS])
    axC.set_yticks(centers); axC.set_yticklabels([b[0] for b in base.BLOCKS])
    axC.set_xlabel("postsynaptic"); axC.set_ylabel("presynaptic")
    axC.set_title("reduced + dual-EB (mirror) connectivity" + title_suffix, fontsize=11)
    # highlight the block that changed
    axC.add_patch(plt.Rectangle((32 - 0.5, 16 - 0.5), 18, 16, fill=False,
                                edgecolor="lime", lw=1.6))
    axC.annotate("P-EG→E-PG\n(mirror added)", xy=(41, 15.5), color="green",
                 fontsize=7, ha="center", va="bottom")
    cbC = subL.colorbar(imC, ax=axC, fraction=0.046, pad=0.04); cbC.set_label("synaptic weight")
    axC.text(0.0, -0.14, base.ei_summary(Con), transform=axC.transAxes,
             fontsize=8, family="monospace", va="top")

    # ── right: cue rate | spikes | raster | EB1 | EB2 ──
    axS, axP, axA, axE1, axE2 = subR.subplots(
        5, 1, sharex=True, gridspec_kw=dict(height_ratios=[0.4, 0.7, 0.9, 0.9, 0.9]))
    subR.suptitle("dual-EB (mirror):  dark → cue w3 → dark → competing cues w1,w5 → dark",
                  fontsize=11)

    axS.imshow(r["stim_eb"], aspect="auto", cmap="magma", vmin=0,
               extent=[0, N * dt, 8, 0], interpolation="nearest")
    axS.set_yticks([]); axS.set_ylabel("cue rate\n(wedge)")

    for c in range(8):
        ts = t[spikes[:, c] | spikes[:, c + 8]]
        axP.vlines(ts, c + 0.1, c + 0.9, color="k", lw=0.3)
    axP.set_ylim(8, 0); axP.set_yticks([]); axP.set_ylabel("input spikes\n(wedge)")

    for c in range(8):
        axA.vlines(t[1:][onset[1:, 32 + c] > 0], c + 0.10, c + 0.55, color="firebrick", lw=0.5)
        axA.vlines(t[1:][onset[1:, 42 + c] > 0], c + 0.45, c + 0.90, color="seagreen", lw=0.5)
    axA.set_ylim(8, 0); axA.set_yticks([]); axA.set_ylabel("E-PG raster\n(wedge)")

    for ax, img, name in [(axE1, eb1, "EB1 (home)"), (axE2, eb2, "EB2 (mirror)")]:
        im = ax.imshow(img, aspect="auto", cmap=_MOLASPASS, vmin=0, vmax=147,
                       extent=[0, N * dt, 8, 0], interpolation="nearest")
        ax.set_yticks(np.arange(8) + 0.5); ax.set_yticklabels(range(8), fontsize=7)
        ax.set_ylabel(name + "\nE-PG wedge")
    axE2.set_xlabel("time (s)"); axE2.set_xlim(0, N * dt)
    cb = subR.colorbar(im, ax=[axS, axP, axA, axE1, axE2], fraction=0.02, pad=0.02)
    cb.set_label("firing rate (spikes/s)")

    for ax in (axS, axP, axA, axE1, axE2):
        for xb in (0.5, 1.5, 2.5, 3.5):
            ax.axvline(xb, color="0.7", lw=0.6, ls="--")
    for x0, x1, lab in [(0, 0.5, "dark"), (0.5, 1.5, "cue w3"), (1.5, 2.5, "dark"),
                        (2.5, 3.5, "cues w1,w5"), (3.5, 4.0, "dark")]:
        axS.annotate(lab, xy=((x0 + x1) / 2, 1.08), xycoords=("data", "axes fraction"),
                     ha="center", va="bottom", fontsize=8)

    fig.savefig(out_png, dpi=150)
    print(f"\nsaved figure -> {out_png}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", default="runs/search1")
    ap.add_argument("--out", default=str(FIG_DIR / "dualeb_8wedge.png"))
    ap.add_argument("--rng-seed", type=int, default=0)
    args = ap.parse_args()

    d = base.load_best(args.run_dir, require_pass=True)
    Con = d["Con"]
    print("loaded best realization  idx=%d score=%.3f seed=%d"
          % (int(d["idx"]), float(d["score"]), int(d["seed"])))

    Con_r = base.reduce_connectivity(Con)          # remove P-EN
    Con_m = mirror_eb(Con_r)                        # add the mirror-EB projection
    nnz_before = np.count_nonzero(Con_r[16:32, 32:50])
    nnz_after = np.count_nonzero(Con_m[16:32, 32:50])
    print("reduced:      " + base.ei_summary(Con_r))
    print("dual-EB:      " + base.ei_summary(Con_m))
    print("P-EG→E-PG edges: %d -> %d  (mirror projection added)" % (nnz_before, nnz_after))

    r = base.run_cue_experiment(Con_m, rng_seed=args.rng_seed)

    # readout: bump position in EB1 (home) per epoch + the mirror-ghost location
    eb1 = r["epg_eb"]; t = r["t"]
    print("\nEB1 bump centroid (home wedge)  [mirror of cue wedge in brackets]:")
    for lab, (w0, w1), cue in [("cue w3 ", (0.6, 1.4), 3), ("dark   ", (1.6, 2.4), 3),
                               ("compete", (2.6, 3.4), None), ("dark   ", (3.6, 4.0), None)]:
        p = bump_pos(eb1, t, w0, w1)
        extra = f"  mir(cue={cue})={MIR8[cue]}" if cue is not None else ""
        print("  %s | bump@wedge %.1f  rate %5.1f Hz%s"
              % (lab, p, eb1[:, (t >= w0) & (t < w1)].mean(), extra))

    make_figure(Con_m, r, args.out,
                title_suffix=f"  (idx={int(d['idx'])}, score={float(d['score']):.3f})")


if __name__ == "__main__":
    main()
