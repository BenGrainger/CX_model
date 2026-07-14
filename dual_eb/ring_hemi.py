#!/usr/bin/env python
"""
ring_hemi.py  —  hemisphere-resolved rewiring, population 1: two UNLINKED ipsilateral rings.

New wiring phase (2026-07-13). Instead of one collapsed ring with a bilateral EB limb, we
split into two independent PB<->EB loops — a left ring and a right ring — that share NO
connections. Each is the ipsilateral holding circuit, preserving columnar (same-wedge) info:

    E-PG_h[w] -> P-EG_h[w]      (PB limb, same wedge, same hemisphere)      +26.6
    P-EG_h[w] -> E-PG_h[w]      (EB limb, IPSILATERAL, same wedge)          +23.2
    E-PG_h    -> Δ7_h  (broad)  within-hemisphere global inhibition          +22.5
    Δ7_h      -> Δ7_h  (mutual)                                             -15.9
    Δ7_h      -> P-EG_h[w]      within-hemisphere                           -20.2

No cross-hemisphere edges of any kind (broad inhibition kept, but PER hemisphere so the two
sides stay totally unlinked). Magnitudes matched to realization idx2342, same as ring_model.

Layout (cols = N, total 6N):
    P-EG_L 0:N   P-EG_R N:2N   E-PG_L 2N:3N   E-PG_R 3N:4N   Δ7_L 4N:5N   Δ7_R 5N:6N

Cue each PB (side) independently and read out both EBs (E-PG_L and E-PG_R separately).

Run:  conda activate base && python ring_hemi.py            # cue L@2, R@5
      python ring_hemi.py --cue-l 3 --cue-r 3               # same wedge both sides
"""
import argparse
import pathlib

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

from cx_setup import cx                 # registers the cx_model package
from cx_model.stimulus import BASELINE_RATE, SWEEP_RATE, poisson_sample
from cx_model.lif import simulate_lif
from cx_model.PBMultiPanelPlot import _MOLASPASS

FIG_DIR = pathlib.Path(__file__).resolve().parent / "figures"

# magnitudes matched to realization idx2342 (same as ring_model.py)
W_EPG_PEG = 26.6
W_PEG_EPG = 23.2
W_EPG_D7 = 22.5
W_D7_D7 = -15.9
W_D7_PEG = -20.2


def layout(cols):
    N = cols
    L = dict(pegL=lambda w: w, pegR=lambda w: N + w,
             epgL=lambda w: 2 * N + w, epgR=lambda w: 3 * N + w,
             d7L=lambda k: 4 * N + k, d7R=lambda k: 5 * N + k,
             N=N, total=6 * N,
             epg_idx=list(range(2 * N, 4 * N)))
    L["blocks"] = [("P-EG", 0, 2 * N, N), ("E-PG", 2 * N, 4 * N, 3 * N), ("Δ7", 4 * N, 6 * N, 5 * N)]
    return L


def build_hemi_ring(cols=7):
    """Two independent ipsilateral rings (left + right), no cross-hemisphere edges."""
    N = cols
    Lo = layout(cols)
    C = np.zeros((Lo["total"], Lo["total"]))
    for peg, epg, d7 in [(Lo["pegL"], Lo["epgL"], Lo["d7L"]),
                         (Lo["pegR"], Lo["epgR"], Lo["d7R"])]:
        for w in range(N):
            C[epg(w), peg(w)] = W_EPG_PEG          # PB limb (same wedge)
            C[peg(w), epg(w)] = W_PEG_EPG          # EB limb (ipsilateral, same wedge)
            C[d7(w), peg(w)] = W_D7_PEG            # Δ7 -> P-EG (same wedge)
            for k in range(N):
                C[epg(w), d7(k)] = W_EPG_D7        # broad E-PG -> Δ7 (within hemisphere)
        for a in range(N):
            for b in range(N):
                if a != b:
                    C[d7(a), d7(b)] = W_D7_D7      # mutual Δ7 (within hemisphere)
    return C


def run_hemi_cue(Con, cols, cue_l=2, cue_r=5, cue_win=(0.5, 1.5),
                 time=4.0, dt=1e-4, rng_seed=0):
    """Cue the left PB at wedge cue_l and the right PB at wedge cue_r (None = no cue),
    then dark; return per-hemisphere EB readouts. Cue drives E-PG on the given side."""
    N = cols
    Lo = layout(cols)
    p = cx.Params(time=time, dt=dt)
    Nt = p.n_steps
    t = np.arange(Nt) * dt
    win = (t >= cue_win[0]) & (t < cue_win[1])

    inputs = np.array(Lo["epg_idx"])              # 2N E-PG neurons: col w = L[w], col N+w = R[w]
    stim = np.zeros((Nt, 2 * N))
    if cue_l is not None:
        stim[win, cue_l] = 1
    if cue_r is not None:
        stim[win, N + cue_r] = 1
    spikes = poisson_sample(stim, BASELINE_RATE, dt, np.random.default_rng(rng_seed),
                            sweepRate=SWEEP_RATE)

    out = simulate_lif(p, Con, inputs, spikes)
    V = out["V"][:Nt]
    onset = np.zeros((Nt, Lo["total"]))
    onset[1:] = (V[1:] > 0) & (V[:-1] <= 0)
    rate = gaussian_filter1d(onset.T, sigma=(120 * (1e-3 / dt)) / 5, axis=1, truncate=2.5) / dt

    return dict(t=t, N=Nt, dt=dt, cols=N, onset=onset, stim=stim, cue_win=cue_win,
                cue_l=cue_l, cue_r=cue_r,
                eb_l=rate[2 * N:3 * N], eb_r=rate[3 * N:4 * N],
                cue_l_eb=(stim[:, :N] * SWEEP_RATE + BASELINE_RATE).T,
                cue_r_eb=(stim[:, N:2 * N] * SWEEP_RATE + BASELINE_RATE).T)


def ei_summary(Con):
    pos, neg = Con[Con > 0], Con[Con < 0]
    r = pos.sum() / (-neg.sum()) if neg.size else float("inf")
    return "exc: %d syn (sum %+.0f)   inh: %d (sum %+.0f)   E/I %.2f" % (
        pos.size, pos.sum(), neg.size, neg.sum(), r)


def readout(r):
    N, t = r["cols"], r["t"]
    theta = 2 * np.pi * np.arange(N) / N
    for name, eb in [("EB_L", r["eb_l"]), ("EB_R", r["eb_r"])]:
        print("\n%s bump (per epoch):" % name)
        for lab, (w0, w1) in [("cue ", (0.6, 1.4)), ("dark", (1.6, 3.9))]:
            m = (t >= w0) & (t < w1)
            prof = eb[:, m].mean(1)
            c = (prof * np.cos(theta)).sum(); s = (prof * np.sin(theta)).sum()
            pos = (np.arctan2(s, c) % (2 * np.pi)) / (2 * np.pi) * N
            print("  %s | bump@wedge %.1f  peak w%d  rate %5.1f Hz  |  %s" %
                  (lab, pos, int(np.argmax(prof)), prof.mean(),
                   " ".join("%3.0f" % x for x in prof)))


def make_figure(Con, r, out_png):
    N = r["cols"]; t = r["t"]; Nt = r["N"]; dt = r["dt"]
    Lo = layout(N)
    fig = plt.figure(figsize=(15, 8.5), constrained_layout=True)
    subL, subR = fig.subfigures(1, 2, width_ratios=[1.0, 1.3])

    axC = subL.subplots()
    vmax = np.abs(Con).max()
    imC = axC.imshow(Con, cmap="RdBu_r", vmin=-vmax, vmax=vmax, interpolation="nearest")
    for _, lo, hi, mid in Lo["blocks"]:
        if lo > 0:
            axC.axhline(lo - 0.5, color="k", lw=0.9); axC.axvline(lo - 0.5, color="k", lw=0.9)
        if mid is not None:
            axC.axhline(mid - 0.5, color="0.5", lw=0.5, ls="--")
            axC.axvline(mid - 0.5, color="0.5", lw=0.5, ls="--")
    centers = [(lo + hi - 1) / 2 for _, lo, hi, _ in Lo["blocks"]]
    axC.set_xticks(centers); axC.set_xticklabels([b[0] for b in Lo["blocks"]])
    axC.set_yticks(centers); axC.set_yticklabels([b[0] for b in Lo["blocks"]])
    axC.set_xlabel("postsynaptic"); axC.set_ylabel("presynaptic")
    axC.set_title("two unlinked ipsilateral rings  (%d wedges, %d neurons)\n"
                  "dashed = L | R split within each block" % (N, Lo["total"]), fontsize=11)
    subL.colorbar(imC, ax=axC, fraction=0.046, pad=0.04).set_label("synaptic weight")
    axC.text(0.0, -0.13, ei_summary(Con), transform=axC.transAxes,
             fontsize=8, family="monospace", va="top")

    axSL, axSR, axL, axR = subR.subplots(
        4, 1, sharex=True, gridspec_kw=dict(height_ratios=[0.35, 0.35, 1.0, 1.0]))
    subR.suptitle("cue each PB independently → read out both EBs  "
                  "(L@%s, R@%s)" % (r["cue_l"], r["cue_r"]), fontsize=11)
    for ax, img, lab in [(axSL, r["cue_l_eb"], "cue L\n(wedge)"), (axSR, r["cue_r_eb"], "cue R\n(wedge)")]:
        ax.imshow(img, aspect="auto", cmap="magma", vmin=0, extent=[0, Nt * dt, N, 0],
                  interpolation="nearest")
        ax.set_yticks([]); ax.set_ylabel(lab)
    for ax, eb, lab in [(axL, r["eb_l"], "EB_L\nE-PG wedge"), (axR, r["eb_r"], "EB_R\nE-PG wedge")]:
        im = ax.imshow(eb, aspect="auto", cmap=_MOLASPASS, vmin=0, vmax=147,
                       extent=[0, Nt * dt, N, 0], interpolation="nearest")
        ax.set_yticks(np.arange(N) + 0.5); ax.set_yticklabels(range(N), fontsize=7)
        ax.set_ylabel(lab)
    axR.set_xlabel("time (s)"); axR.set_xlim(0, Nt * dt)
    subR.colorbar(im, ax=[axSL, axSR, axL, axR], fraction=0.02, pad=0.02).set_label("firing rate (Hz)")
    for ax in (axSL, axSR, axL, axR):
        for xb in r["cue_win"]:
            ax.axvline(xb, color="0.7", lw=0.6, ls="--")

    fig.savefig(out_png, dpi=150)
    print(f"\nsaved figure -> {out_png}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cols", type=int, default=7)
    ap.add_argument("--cue-l", type=int, default=2, help="left-PB cue wedge (-1 = none)")
    ap.add_argument("--cue-r", type=int, default=5, help="right-PB cue wedge (-1 = none)")
    ap.add_argument("--rng-seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cue_l = None if args.cue_l < 0 else args.cue_l
    cue_r = None if args.cue_r < 0 else args.cue_r
    Con = build_hemi_ring(args.cols)
    print("built two unlinked ipsilateral rings:  %s" % ei_summary(Con))
    r = run_hemi_cue(Con, args.cols, cue_l=cue_l, cue_r=cue_r, rng_seed=args.rng_seed)
    readout(r)
    out = args.out or str(FIG_DIR / f"ring_{args.cols}wedge_hemi.png")
    make_figure(Con, r, out)


if __name__ == "__main__":
    main()
