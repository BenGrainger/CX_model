#!/usr/bin/env python
"""
break_symmetry.py  —  can an input bias pull the dual-EB bump off the fixed axis?

The full-strength mirror EB collapses the bump into a broad, mirror-symmetric hump
locked on the fixed wedge 4 (see dual_eb_figure.py). Weakening the mirror weight
shrinks that attractor's basin but does NOT break the w<->mir(w) symmetry; only an
asymmetric input does. So here we apply a TONIC BIAS current (the flyLIF2 / TRP path)
to E-PG wedge 3 (both hemispheres) throughout the standard cue protocol, and sweep it
against mirror strength — asking whether a trackable bump re-emerges at the biased
wedge (3) instead of the symmetric wedge (4).

Output: a grid of EB1 heatmaps (rows = mirror gain, cols = bias nA) + a summary of
final-epoch bump position vs bias.

Run:  conda activate base && python break_symmetry.py
"""
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import reduced_8wedge as base
import dualeb_8wedge as de
from cx_model.PBMultiPanelPlot import _MOLASPASS

cx = base.cx
FIG_DIR = base.FIG_DIR

BIAS_WEDGE = 3                      # cue wedge — bias aligned with the single cue
FIXED_WEDGE = 4                     # the symmetric attractor's centre (bottom fixed wedge)


def wedge_bias(wedge, nA):
    """Tonic per-neuron current (60,) in amps: inject `nA` into E-PG `wedge`, both PB hemispheres."""
    inj = np.zeros(60)
    inj[32 + wedge] = nA * 1e-9     # E-PG left hemisphere
    inj[42 + wedge] = nA * 1e-9     # E-PG right hemisphere
    return inj


def final_bump(eb1, t):
    """(centroid wedge, peak wedge, mean Hz) over the final dark epoch [3.6, 4.0)."""
    m = (t >= 3.6) & (t < 4.0)
    prof = eb1[:, m].mean(1)
    theta = 2 * np.pi * np.arange(8) / 8
    c = (prof * np.cos(theta)).sum(); s = (prof * np.sin(theta)).sum()
    centroid = (np.arctan2(s, c) % (2 * np.pi)) / (2 * np.pi) * 8
    return centroid, int(np.argmax(prof)), prof.mean()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", default="runs/search1")
    ap.add_argument("--out", default=str(FIG_DIR / "breaksym_8wedge_biassweep.png"))
    ap.add_argument("--gains", type=float, nargs="+", default=[1.0, 0.5])
    ap.add_argument("--bias", type=float, nargs="+", default=[0, 10, 20, 40])
    args = ap.parse_args()

    d = base.load_best(args.run_dir)
    Con0 = base.reduce_connectivity(d["Con"])          # reduced (P-EN removed), pre-mirror
    gains, biases = args.gains, args.bias

    # compute grid: results[gi][bi] = experiment dict
    results = [[None] * len(biases) for _ in gains]
    print("final-epoch bump (biasing E-PG wedge %d; symmetric wedge = %d):"
          % (BIAS_WEDGE, FIXED_WEDGE))
    for gi, g in enumerate(gains):
        Con = de.mirror_eb(Con0, gain=g)
        for bi, nA in enumerate(biases):
            r = base.run_cue_experiment(Con, injected_current=wedge_bias(BIAS_WEDGE, nA))
            results[gi][bi] = r
            cen, pk, hz = final_bump(r["epg_eb"], r["t"])
            print("  mirror gain %.2f | bias %4.0f nA -> centroid wedge %.1f  peak w%d  %5.1f Hz"
                  % (g, nA, cen, pk, hz))

    # ── figure: heatmap grid + summary ──
    fig = plt.figure(figsize=(3.0 * len(biases) + 1, 2.4 * len(gains) + 3),
                     constrained_layout=True)
    subT, subB = fig.subfigures(2, 1, height_ratios=[1.5 * len(gains), 1.3])
    axes = subT.subplots(len(gains), len(biases), sharex=True, sharey=True, squeeze=False)
    subT.suptitle("EB1 (home) — rows: mirror gain   cols: tonic bias to E-PG wedge %d"
                  % BIAS_WEDGE, fontsize=11)
    N, dt = results[0][0]["N"], results[0][0]["dt"]
    for gi, g in enumerate(gains):
        for bi, nA in enumerate(biases):
            ax = axes[gi][bi]
            im = ax.imshow(results[gi][bi]["epg_eb"], aspect="auto", cmap=_MOLASPASS,
                           vmin=0, vmax=147, extent=[0, N * dt, 8, 0], interpolation="nearest")
            ax.axhline(BIAS_WEDGE + 0.5, color="cyan", lw=0.8, ls=":")     # biased wedge
            ax.axhline(FIXED_WEDGE + 0.5, color="w", lw=0.8, ls="--")      # symmetric wedge
            if gi == 0:
                ax.set_title("bias %.0f nA" % nA, fontsize=9)
            if bi == 0:
                ax.set_ylabel("gain %.2f\nE-PG wedge" % g, fontsize=9)
                ax.set_yticks(np.arange(8) + 0.5); ax.set_yticklabels(range(8), fontsize=6)
            if gi == len(gains) - 1:
                ax.set_xlabel("time (s)", fontsize=8)
    subT.colorbar(im, ax=axes.ravel().tolist(), fraction=0.015, pad=0.02,
                  label="firing rate (Hz)")

    # summary: final bump centroid vs bias, one line per gain
    axS = subB.subplots()
    for gi, g in enumerate(gains):
        cen = [final_bump(results[gi][bi]["epg_eb"], results[gi][bi]["t"])[0]
               for bi in range(len(biases))]
        axS.plot(biases, cen, "-o", label="mirror gain %.2f" % g)
    axS.axhline(FIXED_WEDGE, color="0.5", ls="--", lw=1, label="symmetric wedge %d" % FIXED_WEDGE)
    axS.axhline(BIAS_WEDGE, color="cyan", ls=":", lw=1.2, label="biased wedge %d" % BIAS_WEDGE)
    axS.set_xlabel("tonic bias current to E-PG wedge %d (nA)" % BIAS_WEDGE)
    axS.set_ylabel("final bump\ncentroid (wedge)")
    axS.set_ylim(-0.3, 7.3); axS.set_yticks(range(8))
    axS.legend(fontsize=8, loc="best"); axS.set_title("does the bias pull the bump off the fixed axis?")

    fig.savefig(args.out, dpi=150)
    print(f"\nsaved figure -> {args.out}")


if __name__ == "__main__":
    main()
