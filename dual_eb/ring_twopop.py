#!/usr/bin/env python
"""
ring_twopop.py  —  hemisphere-resolved rewiring, populations 1 + 2.

Builds on ring_hemi.py (two unlinked ipsilateral rings) by adding a SECOND, separate
neuron type — a contralateral P-EG-like relay (`cP-EG`) that crosses PB glomeruli to the
OPPOSITE EB. Unlike the old dual-EB neuron (which fanned to both EBs and caused within-ring
doubling), each cP-EG projects to only ONE EB — the contralateral one.

  population 1 (ipsilateral rings, per hemisphere h):
    E-PG_h[w] -> P-EG_h[w]        PB limb (same wedge)                +26.6
    P-EG_h[w] -> E-PG_h[w]        EB limb (ipsilateral, same wedge)   +23.2
    E-PG_h -> Δ7_h (broad) ; Δ7_h -> Δ7_h (mutual) ; Δ7_h -> P-EG_h   (per-hemisphere)

  population 2 (contralateral crossing, cP-EG):
    E-PG_L[w]  -> cP-EG_L[w]                 read PB_L glomerulus w    +26.6
    cP-EG_L[w] -> E-PG_R[mir(w)]             write EB_R at mirror wedge +23.2
    E-PG_R[w]  -> cP-EG_R[w] ; cP-EG_R[w] -> E-PG_L[mir(w)]           (R->L, symmetric)

  mir(w) = N-1-w        # reflection pairing 1<->7, 2<->6, 3<->5, 4 fixed (1-indexed);
                        # fixed wedge = the middle, (N-1)/2 = 3 for N=7.

So each EB now integrates its own PB half (ipsilateral, same wedge) and the opposite PB half
(contralateral, mirror wedge). The two rings are LINKED: cue one side and the other lights up
at the mirror wedge — the copy lives in the contralateral EB (distinct population), not doubled
within one ring. Magnitudes matched to realization idx2342.

Δ7 is a single heading-indexed inhibitory pool of N cells (no L/R split): Δ7[h] pools heading
h from both EBs and, in structured mode, inhibits distal headings on both the ipsi driver
(P-EG) and the crossing relay (cP-EG).

Layout (cols = N, total 7N):
  P-EG_L 0:N  P-EG_R N:2N  E-PG_L 2N:3N  E-PG_R 3N:4N  Δ7 4N:5N  cP-EG_L 5N:6N  cP-EG_R 6N:7N

Run:  conda activate base && python ring_twopop.py            # cue left @2 only
      python ring_twopop.py --cue-l 2 --cue-r 5              # cue both sides
"""
import argparse
import pathlib

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

from cx_setup import cx
from cx_model.stimulus import BASELINE_RATE, SWEEP_RATE, poisson_sample
from cx_model.lif import simulate_lif
from cx_model.PBMultiPanelPlot import _MOLASPASS

FIG_DIR = pathlib.Path(__file__).resolve().parent / "figures"

# magnitudes matched to realization idx2342 (same as ring_model.py / ring_hemi.py)
W_EPG_PEG = 26.6
W_PEG_EPG = 23.2
W_EPG_D7 = 22.5
W_D7_D7 = -15.9
W_D7_PEG = -20.2


def layout(cols, relay="cpeg"):
    N = cols
    # Δ7 is a single heading-indexed pool of N cells (one per heading) — no L/R split.
    L = dict(pegL=lambda w: w, pegR=lambda w: N + w,
             epgL=lambda w: 2 * N + w, epgR=lambda w: 3 * N + w,
             d7=lambda h: 4 * N + h,
             cpegL=lambda w: 5 * N + w, cpegR=lambda w: 6 * N + w,
             mir=lambda w: N - 1 - w, N=N, total=7 * N,
             epg_idx=list(range(2 * N, 4 * N)))
    xlab = {"cepg": "cE-PG", "both": "cE-PG+cP-EG"}.get(relay, "cP-EG")
    L["blocks"] = [("P-EG", 0, 2 * N, N), ("E-PG", 2 * N, 4 * N, 3 * N),
                   ("Δ7", 4 * N, 5 * N, None), (xlab, 5 * N, 7 * N, 6 * N)]
    L["relay"] = relay
    return L


def build_two_pop(cols=7, cross=True, d7_mode="structured", hole=1, w_inh_struct=20.0,
                  crossing="mirror", relay="cpeg", interlace=0):
    """Two ipsilateral rings (population 1) + optional contralateral crossing (population 2),
    with a single heading-indexed Δ7 pool of N cells.

    d7_mode:
      'structured' (default) — heading-space Mexican-hat: Δ7[h] pools heading h (E-PG_L[h] +
                     E-PG_R[mir(h)]) and inhibits BOTH the ipsi driver (P-EG) and the crossing
                     relay (cP-EG) at every heading h' with circular distance > `hole` (spares
                     itself + neighbours). Self-sparing + reaching the crossing = cross-coupled
                     WTA → uniqueness.
      'global'    — flat pool: every E-PG → every Δ7, Δ7 all-to-all, Δ7[h] -> P-EG same wedge.
                     Uniform inhibition (multi-stable; kept for comparison).
    """
    N = cols
    Lo = layout(cols)
    mir = Lo["mir"]
    # L<->R pairing used by the crossing + Δ7: mirror (reflection, L_k↔R_k) or symmetric (identity)
    cm = mir if crossing == "mirror" else (lambda w: w)
    pegL, pegR, epgL, epgR = Lo["pegL"], Lo["pegR"], Lo["epgL"], Lo["epgR"]
    d7, cpegL, cpegR = Lo["d7"], Lo["cpegL"], Lo["cpegR"]
    C = np.zeros((Lo["total"], Lo["total"]))

    # ── population 1: recurrent loops (both rings) ──
    for peg, epg in [(pegL, epgL), (pegR, epgR)]:
        for w in range(N):
            C[epg(w), peg(w)] = W_EPG_PEG          # PB limb
            C[peg(w), epg(w)] = W_PEG_EPG          # EB limb (ipsilateral)

    # ── Δ7 inhibition (single heading-indexed pool) ──
    if d7_mode == "structured":
        cd = lambda a, b: min((a - b) % N, (b - a) % N)   # circular distance on N headings
        for h in range(N):
            dh = d7(h)                             # Δ7 cell for heading h
            C[epgL(h), dh] = W_EPG_D7              # pool heading h: left ring (EB_L@h)
            C[epgR(cm(h)), dh] = W_EPG_D7          #   and right ring (partner via cm)
            for hp in range(N):
                if cd(h, hp) > hole:               # inhibit distal headings, spare self + neighbours
                    C[dh, pegL(hp)] = -w_inh_struct        # ipsi driver, both rings
                    C[dh, pegR(cm(hp))] = -w_inh_struct
                    C[dh, cpegL(hp)] = -w_inh_struct       # crossing relay, both rings
                    C[dh, cpegR(cm(hp))] = -w_inh_struct
    else:  # 'global' flat pool
        for h in range(N):
            C[d7(h), pegL(h)] = W_D7_PEG
            C[d7(h), pegR(h)] = W_D7_PEG
        for e in [epgL(w) for w in range(N)] + [epgR(w) for w in range(N)]:
            for h in range(N):
                C[e, d7(h)] = W_EPG_D7
        for a in range(N):
            for b in range(N):
                if a != b:
                    C[d7(a), d7(b)] = W_D7_D7

    # ── population 2: contralateral crossing relay (reads the EB one side) ──
    #   relay="cpeg" (default): cP-EG — writes the opposite EB   (EB_L -> EB_R): double EB copy
    #   relay="cepg":           cE-PG — writes the opposite PB   (EB_L -> PB_R): double PB copy
    #                                    (E-PG-type crossing; the fly-style double representation)
    if cross:
        for w in range(N):
            C[epgL(w), cpegL(w)] = W_EPG_PEG        # read EB_L glom w
            C[epgR(w), cpegR(w)] = W_EPG_PEG        # read EB_R glom w
            wt = (cm(w) + interlace) % N            # interlace: shift the cE-PG target k columns
            if relay in ("cepg", "both"):           # cE-PG: EB -> contralateral PB (interlaced)
                C[cpegL(w), pegR(wt)] = W_EPG_PEG
                C[cpegR(w), pegL(wt)] = W_EPG_PEG
            if relay in ("cpeg", "both"):           # cP-EG: EB -> contralateral EB (non-offset anchor)
                C[cpegL(w), epgR(cm(w))] = W_PEG_EPG
                C[cpegR(w), epgL(cm(w))] = W_PEG_EPG
    return C


def run_cue(Con, cols, cue_l=2, cue_r=None, cue_win=(0.5, 1.5),
            time=4.0, dt=1e-4, rng_seed=0):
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

    return dict(t=t, N=Nt, dt=dt, cols=N, cue_win=cue_win, cue_l=cue_l, cue_r=cue_r,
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
    mir = layout(N)["mir"]
    theta = 2 * np.pi * np.arange(N) / N
    if r["cue_l"] is not None:
        print("cue L@%d -> expect EB_R at mir=%d" % (r["cue_l"], mir(r["cue_l"])))
    if r["cue_r"] is not None:
        print("cue R@%d -> expect EB_L at mir=%d" % (r["cue_r"], mir(r["cue_r"])))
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


def make_figure(Con, r, out_png, relay="cpeg"):
    N = r["cols"]; t = r["t"]; Nt = r["N"]; dt = r["dt"]
    Lo = layout(N, relay)
    fig = plt.figure(figsize=(15, 9), constrained_layout=True)
    subL, subR = fig.subfigures(1, 2, width_ratios=[1.05, 1.3])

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
    axC.set_xticks(centers); axC.set_xticklabels([b[0] for b in Lo["blocks"]], fontsize=8)
    axC.set_yticks(centers); axC.set_yticklabels([b[0] for b in Lo["blocks"]], fontsize=8)
    axC.set_xlabel("postsynaptic"); axC.set_ylabel("presynaptic")
    axC.set_title("pop1 (ipsi rings) + pop2 (contra crossing, mir=N-1-w)\n"
                  "%d wedges, %d neurons" % (N, Lo["total"]), fontsize=11)
    subL.colorbar(imC, ax=axC, fraction=0.046, pad=0.04).set_label("synaptic weight")
    axC.text(0.0, -0.13, ei_summary(Con), transform=axC.transAxes,
             fontsize=8, family="monospace", va="top")

    axSL, axSR, axL, axR = subR.subplots(
        4, 1, sharex=True, gridspec_kw=dict(height_ratios=[0.35, 0.35, 1.0, 1.0]))
    subR.suptitle("cue L@%s, R@%s  →  read out both EBs" % (r["cue_l"], r["cue_r"]), fontsize=11)
    for ax, img, lab in [(axSL, r["cue_l_eb"], "cue L\n(wedge)"), (axSR, r["cue_r_eb"], "cue R\n(wedge)")]:
        ax.imshow(img, aspect="auto", cmap="magma", vmin=0, vmax=BASELINE_RATE + SWEEP_RATE,
                  extent=[0, Nt * dt, N, 0], interpolation="nearest")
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


def run_protocol(Con, cols, events, time=4.0, dt=1e-4, rng_seed=0):
    """Run an arbitrary multi-epoch cue protocol. `events` = list of
    (t_start, t_end, [(side, wedge), ...]) with side in {'L','R'}. Returns full rates,
    onsets and input spikes for a whole-circuit figure."""
    N = cols
    Lo = layout(cols)
    p = cx.Params(time=time, dt=dt)
    Nt = p.n_steps
    t = np.arange(Nt) * dt

    inputs = np.array(Lo["epg_idx"])              # 2N E-PG neurons: col w = L[w], col N+w = R[w]
    stim = np.zeros((Nt, 2 * N))
    for (t0, t1, cues) in events:
        win = (t >= t0) & (t < t1)
        for side, w in cues:
            stim[win, w if side == "L" else N + w] = 1
    spikes = poisson_sample(stim, BASELINE_RATE, dt, np.random.default_rng(rng_seed),
                            sweepRate=SWEEP_RATE)

    out = simulate_lif(p, Con, inputs, spikes)
    V = out["V"][:Nt]
    onset = np.zeros((Nt, Lo["total"]))
    onset[1:] = (V[1:] > 0) & (V[:-1] <= 0)
    rate = gaussian_filter1d(onset.T, sigma=(120 * (1e-3 / dt)) / 5, axis=1, truncate=2.5) / dt
    return dict(t=t, N=Nt, dt=dt, cols=N, onset=onset, spikes=spikes, stim=stim,
                rate=rate, events=events)


def make_full_figure(Con, r, out_png, epoch_labels=None, relay="cpeg"):
    """004-style whole-circuit figure: connectivity | cues | input spikes | E-PG raster (L/R)
    | cP-EG/cE-PG raster (L/R) | rate heatmaps of every cell type."""
    N = r["cols"]; t = r["t"]; Nt = r["N"]; dt = r["dt"]
    xlab = {"cepg": "cE-PG", "both": "cE-PG+cP-EG"}.get(relay, "cP-EG")   # crossing block label
    Lo = layout(N, relay)
    rate, onset, spikes, stim = r["rate"], r["onset"], r["spikes"], r["stim"]

    fig = plt.figure(figsize=(17, 11), constrained_layout=True)
    subL, subR = fig.subfigures(1, 2, width_ratios=[0.85, 1.55])

    # ── connectivity ──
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
    axC.set_xticks(centers); axC.set_xticklabels([b[0] for b in Lo["blocks"]], fontsize=8)
    axC.set_yticks(centers); axC.set_yticklabels([b[0] for b in Lo["blocks"]], fontsize=8)
    axC.set_xlabel("postsynaptic"); axC.set_ylabel("presynaptic")
    axC.set_title("pop1 (ipsi rings) + pop2 (contra crossing)\n%d wedges, %d neurons"
                  % (N, Lo["total"]), fontsize=11)
    subL.colorbar(imC, ax=axC, fraction=0.046, pad=0.04).set_label("synaptic weight")
    axC.text(0.0, -0.12, ei_summary(Con), transform=axC.transAxes,
             fontsize=8, family="monospace", va="top")

    # ── right: cue(s) | input spikes | E-PG raster | cP-EG raster | heatmaps ──
    # If the L and R cue drives are identical (e.g. the symmetric crab wiring, where a heading
    # drives the same column on both sides) show a single cue panel; otherwise show L and R.
    combine_cues = np.array_equal(stim[:, :N], stim[:, N:2 * N])
    if combine_cues:
        axCue, axIn, axE, axCp, axB = subR.subplots(
            5, 1, sharex=True, gridspec_kw=dict(height_ratios=[0.30, 0.9, 1.4, 1.4, 2.0]))
        cue_axes = [axCue]
        cue_panels = [(axCue, stim[:, :N], "cue\n(wedge)")]
    else:
        axCL, axCR, axIn, axE, axCp, axB = subR.subplots(
            6, 1, sharex=True, gridspec_kw=dict(height_ratios=[0.22, 0.22, 0.9, 1.4, 1.4, 2.0]))
        cue_axes = [axCL, axCR]
        cue_panels = [(axCL, stim[:, :N], "cue L\n(wedge)"), (axCR, stim[:, N:2 * N], "cue R\n(wedge)")]
    subR.suptitle("two-population circuit — single cue → dark → double cue", fontsize=11)

    for ax, s, lab in cue_panels:
        img = (s * SWEEP_RATE + BASELINE_RATE).T
        ax.imshow(img, aspect="auto", cmap="magma", vmin=0, vmax=BASELINE_RATE + SWEEP_RATE,
                  extent=[0, Nt * dt, N, 0], interpolation="nearest")
        ax.set_yticks([]); ax.set_ylabel(lab, fontsize=8)

    # input spikes (Poisson drive to E-PG): L block (wedges 0..N-1) then R block, separated
    for c in range(N):
        axIn.vlines(t[spikes[:, c] > 0], c + 0.1, c + 0.9, color="firebrick", lw=0.3)
        axIn.vlines(t[spikes[:, N + c] > 0], N + c + 0.1, N + c + 0.9, color="seagreen", lw=0.3)
    axIn.set_ylim(2 * N, 0); axIn.axhline(N, color="k", lw=0.8)
    axIn.set_yticks([N / 2, N + N / 2]); axIn.set_yticklabels(["L", "R"], fontsize=7)
    axIn.set_ylabel("input\nspikes", fontsize=8)

    # rasters: E-PG (pop1) and cP-EG (pop2), each with L wedges then R wedges (separated blocks)
    def raster(ax, loL, loR, name):
        for c in range(N):
            ax.vlines(t[1:][onset[1:, loL + c] > 0], c + 0.1, c + 0.9, color="firebrick", lw=0.4)
            ax.vlines(t[1:][onset[1:, loR + c] > 0], N + c + 0.1, N + c + 0.9, color="seagreen", lw=0.4)
        ax.set_ylim(2 * N, 0); ax.axhline(N, color="k", lw=0.8)
        ax.set_yticks([N / 2, N + N / 2]); ax.set_yticklabels(["L", "R"], fontsize=7)
        ax.set_ylabel(name, fontsize=8)
    raster(axE, 2 * N, 3 * N, "E-PG")
    raster(axCp, 5 * N, 6 * N, xlab)

    # heatmaps of every cell type (Δ7 is a single N-cell heading pool)
    groups = [("E-PG_L", 2 * N), ("E-PG_R", 3 * N), ("P-EG_L", 0), ("P-EG_R", N),
              (xlab + "_L", 5 * N), (xlab + "_R", 6 * N), ("Δ7", 4 * N)]
    Bimg = np.vstack([rate[lo:lo + N] for _, lo in groups])
    imB = axB.imshow(Bimg, aspect="auto", cmap=_MOLASPASS, vmin=0, vmax=147,
                     extent=[0, Nt * dt, len(groups) * N, 0], interpolation="nearest")
    label_cols = {"E-PG_L", "E-PG_R", xlab + "_L", xlab + "_R"}   # show wedge numbers for these
    yt, yl = [], []
    for i, (name, _) in enumerate(groups):
        if i:
            axB.axhline(i * N, color="w", lw=1.0)
        axB.annotate(name, xy=(-0.055, (i + 0.5) * N), xycoords=("axes fraction", "data"),
                     ha="right", va="center", fontsize=8)
        if name in label_cols:
            for w in range(N):
                yt.append(i * N + w + 0.5); yl.append(str(w))
    axB.set_yticks(yt); axB.set_yticklabels(yl, fontsize=5)
    axB.set_ylabel("wedge / column #", fontsize=8)
    axB.set_xlabel("time (s)"); axB.set_xlim(0, Nt * dt)
    panel_axes = cue_axes + [axIn, axE, axCp, axB]
    subR.colorbar(imB, ax=panel_axes, fraction=0.015, pad=0.02).set_label("firing rate (Hz)")

    # epoch boundaries + labels
    for ax in panel_axes:
        for (t0, t1, _) in r["events"]:
            ax.axvline(t0, color="0.7", lw=0.6, ls="--"); ax.axvline(t1, color="0.7", lw=0.6, ls="--")
    for (t0, t1, _), lab in zip(r["events"], epoch_labels or []):
        cue_axes[0].annotate(lab, xy=((t0 + t1) / 2, 1.15), xycoords=("data", "axes fraction"),
                             ha="center", va="bottom", fontsize=8)

    fig.savefig(out_png, dpi=150)
    print(f"\nsaved figure -> {out_png}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cols", type=int, default=7)
    ap.add_argument("--heading", type=int, default=None,
                    help="cue a single heading mirror-symmetrically: L@h, R@mir(h)")
    ap.add_argument("--cue-l", type=int, default=2, help="left-PB cue wedge (-1 = none)")
    ap.add_argument("--cue-r", type=int, default=-1, help="right-PB cue wedge (-1 = none)")
    ap.add_argument("--no-cross", action="store_true", help="disable population 2 (unlinked)")
    ap.add_argument("--global-d7", action="store_true",
                    help="use flat global Δ7 (comparison) instead of the default structured Δ7")
    ap.add_argument("--symmetric", action="store_true",
                    help="symmetric (identity, L_k↔R_(8-k)) crossing instead of the default mirror")
    ap.add_argument("--cepg", action="store_true",
                    help="crossing relay is cE-PG (EB->contralateral PB) instead of cP-EG "
                         "(EB->contralateral EB): fly-style double representation in the PB")
    ap.add_argument("--interlace", type=int, default=0,
                    help="offset the cE-PG contralateral target by k columns (fly-style ~1-glom "
                         "interleaving of the two copies)")
    ap.add_argument("--add-cpeg", action="store_true",
                    help="with --cepg: ALSO add the non-offset cP-EG crossing (anchor) -> relay='both'")
    ap.add_argument("--hole", type=int, default=1, help="structured-Δ7 spared neighbourhood radius")
    ap.add_argument("--w-inh", type=float, default=20.0, help="structured-Δ7 inhibition weight")
    ap.add_argument("--full", action="store_true",
                    help="single->dark->double cue protocol with the whole-circuit (004-style) figure")
    ap.add_argument("--single-heading", type=int, default=2)
    ap.add_argument("--double-headings", type=int, nargs=2, default=[0, 5])
    ap.add_argument("--rng-seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    mir = layout(args.cols)["mir"]
    crossing = "symmetric" if args.symmetric else "mirror"
    cm = (lambda w: w) if args.symmetric else mir     # L<->R partner used to place the cues
    d7_mode = "global" if args.global_d7 else "structured"
    relay = "both" if (args.cepg and args.add_cpeg) else ("cepg" if args.cepg else "cpeg")
    build_kw = dict(cross=not args.no_cross, d7_mode=d7_mode, hole=args.hole,
                    w_inh_struct=args.w_inh, crossing=crossing,
                    relay=relay, interlace=args.interlace)

    if args.full:                                  # single cue -> dark -> double cue, full figure
        Con = build_two_pop(args.cols, **build_kw)
        print("built pop1 + pop2:  %s" % ei_summary(Con))
        sh, (da, db) = args.single_heading, args.double_headings
        events = [(0.5, 1.5, [("L", sh), ("R", cm(sh))]),
                  (2.5, 3.5, [("L", da), ("R", cm(da)), ("L", db), ("R", cm(db))])]
        ev_labels = ["heading %d (L%d,R%d) — %s" % (sh, sh, cm(sh), crossing),
                     "headings %d,%d" % (da, db)]
        r = run_protocol(Con, args.cols, events, rng_seed=args.rng_seed)
        out = args.out or str(FIG_DIR / f"ring_{args.cols}wedge_twopop_singledouble.png")
        make_full_figure(Con, r, out, epoch_labels=ev_labels, relay=build_kw["relay"])
        return

    if args.heading is not None:                   # coherent single-heading cue (partner via cm)
        cue_l, cue_r = args.heading, cm(args.heading)
    else:
        cue_l = None if args.cue_l < 0 else args.cue_l
        cue_r = None if args.cue_r < 0 else args.cue_r
    Con = build_two_pop(args.cols, **build_kw)
    print("built pop1%s:  %s" % ("" if args.no_cross else " + pop2 (contra crossing)", ei_summary(Con)))
    r = run_cue(Con, args.cols, cue_l=cue_l, cue_r=cue_r, rng_seed=args.rng_seed)
    readout(r)
    out = args.out or str(FIG_DIR / f"ring_{args.cols}wedge_twopop.png")
    make_figure(Con, r, out, relay=build_kw["relay"])


if __name__ == "__main__":
    main()
