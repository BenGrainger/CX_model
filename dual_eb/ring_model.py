#!/usr/bin/env python
"""
reduced_ring.py  —  the Drosophila reduced circuit, rebuilt programmatically for an
arbitrary wedge count (so the EB can have 7 wedges instead of 8).

The loaded fly weights are intrinsically 8-wedge (16 glomeruli / hemisphere baked into
the label matrix), so an N-wedge EB has to be constructed from the motif rather than
derived from that matrix. This builds the same reduced motif — E-PG <-> P-EG same-wedge
recurrence + Δ7 broad/global inhibition — using the CHARACTERISTIC MAGNITUDES read off
the current 8-wedge realization (idx 2342):

    E-PG -> P-EG  (PB limb, same wedge/hemisphere)          +26.6
    P-EG -> E-PG  (EB limb, P-EG wedge -> both E-PG hemis)  +23.2
    E-PG -> Δ7    (broad: every E-PG -> every Δ7)           +22.5
    Δ7   -> Δ7    (mutual: all-to-all minus self)           -15.9
    Δ7   -> P-EG  (same wedge, both hemispheres)            -20.2
    (no Δ7 -> E-PG — E-PG is spared)

Layout for `cols = N`  (total 5N neurons):
    P-EG_L 0:N   P-EG_R N:2N   E-PG_L 2N:3N   E-PG_R 3N:4N   Δ7 4N:5N

The cue drives E-PG (as INPUT_LIST does in the fly). Readout collapses L/R hemispheres
onto the N-wedge ring, exactly like the 8-wedge figures.

Run:  conda activate base && python ring_model.py            # 7 wedges (default)
      conda activate base && python ring_model.py --cols 8   # 8-wedge sanity check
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

# characteristic magnitudes matched to the 8-wedge realization idx 2342
W_EPG_PEG = 26.6      # E-PG -> P-EG  (PB limb)
W_PEG_EPG = 23.2      # P-EG -> E-PG  (EB limb)
W_EPG_D7 = 22.5       # E-PG -> Δ7    (broad)
W_D7_D7 = -15.9       # Δ7 -> Δ7      (mutual)
W_D7_PEG = -20.2      # Δ7 -> P-EG    (global inhibition)


def layout(cols):
    """Index helpers + block table for an N-wedge reduced circuit (5N neurons)."""
    N = cols
    L = dict(pegL=lambda w: w, pegR=lambda w: N + w,
             epgL=lambda w: 2 * N + w, epgR=lambda w: 3 * N + w,
             d7=lambda k: 4 * N + k, N=N, total=5 * N)
    L["blocks"] = [("P-EG", 0, 2 * N, N), ("E-PG", 2 * N, 4 * N, 3 * N), ("Δ7", 4 * N, 5 * N, None)]
    L["epg_idx"] = list(range(2 * N, 4 * N))     # cue targets / input neurons
    return L


def build_reduced(cols=7):
    """Assemble the N-wedge reduced connectivity C[pre, post] with matched magnitudes."""
    N = cols
    Lo = layout(cols)
    pegL, pegR, epgL, epgR, d7 = (Lo["pegL"], Lo["pegR"], Lo["epgL"], Lo["epgR"], Lo["d7"])
    C = np.zeros((Lo["total"], Lo["total"]))
    for w in range(N):
        # PB limb: E-PG[w,h] -> P-EG[w,h]
        C[epgL(w), pegL(w)] = W_EPG_PEG
        C[epgR(w), pegR(w)] = W_EPG_PEG
        # EB limb: P-EG[w] (both hemis) -> E-PG[w] (both hemis)
        for ph in (pegL(w), pegR(w)):
            C[ph, epgL(w)] = W_PEG_EPG
            C[ph, epgR(w)] = W_PEG_EPG
        # Δ7 -> P-EG global inhibition (same wedge, both hemis)
        C[d7(w), pegL(w)] = W_D7_PEG
        C[d7(w), pegR(w)] = W_D7_PEG
    # E-PG -> Δ7 broad (every E-PG -> every Δ7)
    for w in range(N):
        for e in (epgL(w), epgR(w)):
            for k in range(N):
                C[e, d7(k)] = W_EPG_D7
    # Δ7 -> Δ7 mutual (all-to-all minus self)
    for a in range(N):
        for b in range(N):
            if a != b:
                C[d7(a), d7(b)] = W_D7_D7
    return C


def mir_perm(cols, offset=0):
    """N-wedge mirror with a rotation of the mirror ring: map(w) = (offset - w) % N.

    offset=0 reflects about wedge 0; increasing offset rotates the mirror EB relative to
    the home EB, moving the reflection axis / fixed wedge (for odd N, exactly one fixed
    wedge at (offset * inverse(2)) % N).
    """
    return np.array([(offset - w) % cols for w in range(cols)])


def mirror_eb_ring(Con, cols, gain=1.0, offset=0):
    """Add the mirror-EB projection to the EB limb (P-EG -> E-PG) of an N-wedge circuit.

    Each P-EG[wedge w] -> E-PG[wedge w] edge gets a copy to E-PG[wedge map(w)] scaled by
    `gain`, in both hemispheres — so each E-PG reads its home wedge (EB1) and the mapped
    wedge (EB2). `offset` rotates the mirror ring (see mir_perm). Only the P-EG(0:2N) x
    E-PG(2N:4N) block is touched; the PB limb, Δ7 and the (absent) P-EN are unchanged.
    """
    Con = np.array(Con, float)
    m = mir_perm(cols, offset)
    perm = np.arange(2 * cols)
    for w in range(cols):
        perm[w] = m[w]                 # E-PG left hemisphere
        perm[cols + w] = cols + m[w]   # E-PG right hemisphere
    block = Con[0:2 * cols, 2 * cols:4 * cols].copy()     # P-EG (pre) x E-PG (post)
    mirror = np.zeros_like(block)
    mirror[:, perm] = block
    Con[0:2 * cols, 2 * cols:4 * cols] = block + gain * mirror
    return Con


def _event_label(wedges):
    wedges = tuple(wedges)
    return f"cue w{wedges[0]}" if len(wedges) == 1 else "cues w" + ",".join(map(str, wedges))


def _protocol_desc(events):
    return "dark → " + _event_label(events[0][2]) + " → dark → " + _event_label(events[1][2]) + " → dark"


def add_pairwise_inhibition(Con, cols, offset=None, w_inh=20.0, bidirectional=True):
    """Add pairwise 'opposite-column' inhibition: each E-PG[w] inhibits the recurrent
    driver P-EG[(w±offset)%N], within each hemisphere.

    offset defaults to N//2 (anti-phase / 'opposite columns' — the Δ7-style long-range
    inhibition). bidirectional=True inhibits both (w+offset) and (w-offset), so every wedge
    suppresses activity ~half a ring away in both directions. Intended to test whether this
    long-range inhibition suppresses the mirror reflection.
    """
    N = cols
    if offset is None:
        offset = N // 2
    Con = np.array(Con, float)
    Lo = layout(cols)
    ks = [offset, -offset] if bidirectional else [offset]
    for w in range(N):
        for k in ks:
            tw = (w + k) % N
            Con[Lo["epgL"](w), Lo["pegL"](tw)] = -w_inh
            Con[Lo["epgR"](w), Lo["pegR"](tw)] = -w_inh
    return Con


def add_reflection_inhibition(Con, cols, offset=0, w_inh=20.0):
    """Reflection-matched inhibition: each E-PG[w] inhibits P-EG at its MIRROR partner
    mir(w) = (offset - w) % N (both hemispheres) — exactly where the reflection copy forms.

    Unlike fixed-offset pairwise inhibition (which only hits reflections that happen to land
    opposite), this tracks the reflection for EVERY heading, using the SAME mirror map as the
    dual-EB projection. The fixed wedge (mir(w)==w) is skipped so the home loop isn't
    self-inhibited.
    """
    N = cols
    Con = np.array(Con, float)
    m = mir_perm(cols, offset)
    Lo = layout(cols)
    for w in range(N):
        if m[w] == w:                          # fixed wedge: reflection == home, don't inhibit
            continue
        Con[Lo["epgL"](w), Lo["pegL"](m[w])] = -w_inh
        Con[Lo["epgR"](w), Lo["pegR"](m[w])] = -w_inh
    return Con


def run_cue(Con, cols, time=4.0, dt=1e-4, rng_seed=0,
            single_cue=3, compete=(1, 5), injected_current=None, competing_first=False,
            cue_side="both"):
    """Two-epoch cue protocol on an N-wedge reduced circuit; returns readouts collapsed
    onto the N-wedge ring.

    Default order:      dark -> single cue -> dark -> competing cues -> dark
    competing_first:    dark -> competing cues -> dark -> single cue -> dark
    cue_side:           'both' (default) drives both PB hemispheres; 'left'/'right' drives
                        only one side of the PB.
    """
    N = cols
    Lo = layout(cols)
    p = cx.Params(time=time, dt=dt)
    Nt = p.n_steps
    t = np.arange(Nt) * dt
    # two stimulus windows at 0.5-1.5 and 2.5-3.5; order set by competing_first
    if competing_first:
        events = [(0.5, 1.5, tuple(compete)), (2.5, 3.5, (single_cue,))]
    else:
        events = [(0.5, 1.5, (single_cue,)), (2.5, 3.5, tuple(compete))]

    inputs = np.array(Lo["epg_idx"])              # 2N E-PG neurons receive the cue
    stim = np.zeros((Nt, 2 * N))                  # col w = E-PG_L[w], col N+w = E-PG_R[w]
    side_cols = {"both": lambda w: [w, N + w], "left": lambda w: [w],
                 "right": lambda w: [N + w]}[cue_side]
    for (t0, t1, wedges) in events:
        win = (t >= t0) & (t < t1)
        for w in wedges:
            stim[np.ix_(win, side_cols(w))] = 1
    spikes = poisson_sample(stim, BASELINE_RATE, dt, np.random.default_rng(rng_seed),
                            sweepRate=SWEEP_RATE)

    out = simulate_lif(p, Con, inputs, spikes, injected_current=injected_current)
    V = out["V"][:Nt]
    onset = np.zeros((Nt, Lo["total"]))
    onset[1:] = (V[1:] > 0) & (V[:-1] <= 0)
    rate = gaussian_filter1d(onset.T, sigma=(120 * (1e-3 / dt)) / 5, axis=1, truncate=2.5) / dt

    epg = 0.5 * (rate[2 * N:3 * N] + rate[3 * N:4 * N])
    peg = 0.5 * (rate[0:N] + rate[N:2 * N])
    d7 = rate[4 * N:5 * N]
    return dict(t=t, N=Nt, dt=dt, cols=N, onset=onset, stim=stim, spikes=spikes,
                epg=epg, peg=peg, d7=d7,
                stim_eb=(np.maximum(stim[:, :N], stim[:, N:2 * N]) * SWEEP_RATE + BASELINE_RATE).T,
                events=events)


def ei_summary(Con):
    pos, neg = Con[Con > 0], Con[Con < 0]
    r = pos.sum() / (-neg.sum()) if neg.size else float("inf")
    return "exc: %d syn (sum %+.0f)   inh: %d (sum %+.0f)   E/I %.2f" % (
        pos.size, pos.sum(), neg.size, neg.sum(), r)


def make_figure(Con, r, out_png, title=""):
    N = r["cols"]; t = r["t"]; Nt = r["N"]; dt = r["dt"]
    Lo = layout(N)
    fig = plt.figure(figsize=(15, 8.5), constrained_layout=True)
    subL, subR = fig.subfigures(1, 2, width_ratios=[1.0, 1.35])

    # connectivity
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
    names = [b[0] for b in Lo["blocks"]]
    axC.set_xticks(centers); axC.set_xticklabels(names)
    axC.set_yticks(centers); axC.set_yticklabels(names)
    axC.set_xlabel("postsynaptic"); axC.set_ylabel("presynaptic")
    axC.set_title(title + f"  ({N} wedges, {Lo['total']} neurons)", fontsize=11)
    subL.colorbar(imC, ax=axC, fraction=0.046, pad=0.04).set_label("synaptic weight")
    axC.text(0.0, -0.13, ei_summary(Con), transform=axC.transAxes,
             fontsize=8, family="monospace", va="top")

    # experiment
    axS, axP, axA, axB = subR.subplots(
        4, 1, sharex=True, gridspec_kw=dict(height_ratios=[0.4, 0.7, 0.9, 1.6]))
    subR.suptitle(f"{N}-wedge reduced circuit:  " + _protocol_desc(r["events"]), fontsize=11)
    axS.imshow(r["stim_eb"], aspect="auto", cmap="magma", vmin=0,
               extent=[0, Nt * dt, N, 0], interpolation="nearest")
    axS.set_yticks([]); axS.set_ylabel("cue rate\n(wedge)")
    for c in range(N):
        ts = t[r["spikes"][:, c] | r["spikes"][:, c + N]]
        axP.vlines(ts, c + 0.1, c + 0.9, color="k", lw=0.3)
    axP.set_ylim(N, 0); axP.set_yticks([]); axP.set_ylabel("input spikes\n(wedge)")
    onset = r["onset"]
    for c in range(N):
        axA.vlines(t[1:][onset[1:, 2 * N + c] > 0], c + 0.10, c + 0.55, color="firebrick", lw=0.5)
        axA.vlines(t[1:][onset[1:, 3 * N + c] > 0], c + 0.45, c + 0.90, color="seagreen", lw=0.5)
    axA.set_ylim(N, 0); axA.set_yticks([]); axA.set_ylabel("E-PG raster\n(wedge)")

    Bimg = np.vstack([r["epg"], r["peg"], r["d7"]])       # N + N + N rows
    imB = axB.imshow(Bimg, aspect="auto", cmap=_MOLASPASS, vmin=0, vmax=147,
                     extent=[0, Nt * dt, 3 * N, 0], interpolation="nearest")
    for lo in (N, 2 * N):
        axB.axhline(lo, color="w", lw=1.2)
    for lo, hi, nm in [(0, N, "E-PG"), (N, 2 * N, "P-EG"), (2 * N, 3 * N, "Δ7")]:
        axB.annotate(nm, xy=(-0.02, (lo + hi) / 2), xycoords=("axes fraction", "data"),
                     ha="right", va="center")
    axB.set_yticks([]); axB.set_xlabel("time (s)"); axB.set_xlim(0, Nt * dt)
    subR.colorbar(imB, ax=[axS, axP, axA, axB], fraction=0.02, pad=0.02).set_label("firing rate (Hz)")
    for ax in (axS, axP, axA, axB):
        for xb in (0.5, 1.5, 2.5, 3.5):
            ax.axvline(xb, color="0.7", lw=0.6, ls="--")

    fig.savefig(out_png, dpi=150)
    print(f"\nsaved figure -> {out_png}")


def make_dualeb_figure(Con, r, out_png, title=""):
    """mirrored connectivity | cue rate | spikes | E-PG raster | EB1 (home) | EB2 (mirror)."""
    N = r["cols"]; t = r["t"]; Nt = r["N"]; dt = r["dt"]
    Lo = layout(N)
    eb1 = r["epg"]
    eb2 = eb1[mir_perm(N)]                        # EB2 = mirror-coordinate view
    fig = plt.figure(figsize=(15, 9), constrained_layout=True)
    subL, subR = fig.subfigures(1, 2, width_ratios=[1.0, 1.4])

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
    axC.set_title(title + f"  ({N} wedges, {Lo['total']} neurons)", fontsize=11)
    axC.add_patch(plt.Rectangle((2 * N - 0.5, -0.5), 2 * N, 2 * N, fill=False,
                                edgecolor="lime", lw=1.6))
    axC.annotate("P-EG→E-PG\n(mirror added)", xy=(3 * N, -0.5), color="green",
                 fontsize=7, ha="center", va="bottom")
    subL.colorbar(imC, ax=axC, fraction=0.046, pad=0.04).set_label("synaptic weight")
    axC.text(0.0, -0.13, ei_summary(Con), transform=axC.transAxes,
             fontsize=8, family="monospace", va="top")

    axS, axP, axA, axE1, axE2 = subR.subplots(
        5, 1, sharex=True, gridspec_kw=dict(height_ratios=[0.4, 0.7, 0.9, 0.9, 0.9]))
    subR.suptitle(f"{N}-wedge dual-EB (mirror):  " + _protocol_desc(r["events"]), fontsize=11)
    axS.imshow(r["stim_eb"], aspect="auto", cmap="magma", vmin=0,
               extent=[0, Nt * dt, N, 0], interpolation="nearest")
    axS.set_yticks([]); axS.set_ylabel("cue rate\n(wedge)")
    for c in range(N):
        ts = t[r["spikes"][:, c] | r["spikes"][:, c + N]]
        axP.vlines(ts, c + 0.1, c + 0.9, color="k", lw=0.3)
    axP.set_ylim(N, 0); axP.set_yticks([]); axP.set_ylabel("input spikes\n(wedge)")
    onset = r["onset"]
    for c in range(N):
        axA.vlines(t[1:][onset[1:, 2 * N + c] > 0], c + 0.10, c + 0.55, color="firebrick", lw=0.5)
        axA.vlines(t[1:][onset[1:, 3 * N + c] > 0], c + 0.45, c + 0.90, color="seagreen", lw=0.5)
    axA.set_ylim(N, 0); axA.set_yticks([]); axA.set_ylabel("E-PG raster\n(wedge)")
    for ax, img, name in [(axE1, eb1, "EB1 (home)"), (axE2, eb2, "EB2 (mirror)")]:
        im = ax.imshow(img, aspect="auto", cmap=_MOLASPASS, vmin=0, vmax=147,
                       extent=[0, Nt * dt, N, 0], interpolation="nearest")
        ax.set_yticks(np.arange(N) + 0.5); ax.set_yticklabels(range(N), fontsize=7)
        ax.set_ylabel(name + "\nE-PG wedge")
    axE2.set_xlabel("time (s)"); axE2.set_xlim(0, Nt * dt)
    subR.colorbar(im, ax=[axS, axP, axA, axE1, axE2], fraction=0.02, pad=0.02).set_label("firing rate (Hz)")
    for ax in (axS, axP, axA, axE1, axE2):
        for xb in (0.5, 1.5, 2.5, 3.5):
            ax.axvline(xb, color="0.7", lw=0.6, ls="--")

    fig.savefig(out_png, dpi=150)
    print(f"\nsaved figure -> {out_png}")


def readout(r):
    N, t, epg = r["cols"], r["t"], r["epg"]
    theta = 2 * np.pi * np.arange(N) / N
    print("\nE-PG bump (per epoch):")
    e = r["events"]
    for lab, (w0, w1) in [(_event_label(e[0][2]), (0.6, 1.4)), ("dark", (1.6, 2.4)),
                          (_event_label(e[1][2]), (2.6, 3.4)), ("dark", (3.6, 4.0))]:
        m = (t >= w0) & (t < w1)
        prof = epg[:, m].mean(1)
        c = (prof * np.cos(theta)).sum(); s = (prof * np.sin(theta)).sum()
        pos = (np.arctan2(s, c) % (2 * np.pi)) / (2 * np.pi) * N
        print("  %-11s | bump@wedge %.1f  peak w%d  rate %5.1f Hz  |  %s" %
              (lab, pos, int(np.argmax(prof)), prof.mean(),
               " ".join("%3.0f" % x for x in prof)))


def rotation_sweep(cols=7, competing_first=False, rng_seed=0, out=None):
    """Sweep the mirror-ring rotation (offset 0..N-1); one EB1 heatmap per offset."""
    out = out or str(FIG_DIR / f"ring_{cols}wedge_rotsweep{'_compfirst' if competing_first else ''}.png")
    offsets = list(range(cols))
    results = []
    print("rotation sweep  (map(w)=(offset-w)%%%d;  protocol: %s)"
          % (cols, "competing cues first" if competing_first else "single cue first"))
    for off in offsets:
        Con = mirror_eb_ring(build_reduced(cols), cols, offset=off)
        r = run_cue(Con, cols, rng_seed=rng_seed, competing_first=competing_first)
        m = mir_perm(cols, off)
        fixed = np.where(m == np.arange(cols))[0].tolist()
        prof = r["epg"][:, (r["t"] >= 3.6) & (r["t"] < 4.0)].mean(1)
        active = [w for w in range(cols) if prof[w] > 30]
        results.append((off, r, fixed, active))
        print("  offset %d | fixed wedge %s | final bump wedges %s | %s"
              % (off, fixed, active, " ".join("%3.0f" % x for x in prof)))

    Nt, dt = results[0][1]["N"], results[0][1]["dt"]
    fig, axes = plt.subplots(cols, 1, figsize=(9, 1.15 * cols + 1),
                             sharex=True, constrained_layout=True)
    e = results[0][1]["events"]
    fig.suptitle(f"{cols}-wedge dual-EB — rotating the mirror ring   ({_protocol_desc(e)})",
                 fontsize=11)
    for ax, (off, r, fixed, active) in zip(axes, results):
        im = ax.imshow(r["epg"], aspect="auto", cmap=_MOLASPASS, vmin=0, vmax=147,
                       extent=[0, Nt * dt, cols, 0], interpolation="nearest")
        ax.set_yticks(np.arange(cols) + 0.5); ax.set_yticklabels(range(cols), fontsize=6)
        ax.set_ylabel("rot %d\nfix w%s" % (off, fixed[0] if fixed else "-"), fontsize=8)
        for xb in (0.5, 1.5, 2.5, 3.5):
            ax.axvline(xb, color="0.7", lw=0.5, ls="--")
    axes[-1].set_xlabel("time (s)")
    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02).set_label("E-PG rate (Hz)")
    fig.savefig(out, dpi=150)
    print(f"\nsaved figure -> {out}")


def make_copy_map_figure(cols=7, out=None):
    """Analytic strip grid: for every (cue c, mirror offset r), where do the two heading
    copies land? home = c, reflection = (r - c) % N. No simulation (exact for single cues).
    """
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    out = out or str(FIG_DIR / f"ring_{cols}wedge_copymap.png")
    N = cols
    # 0 = empty, 1 = home, 2 = reflection, 3 = coincide (single bump)
    cmap = ListedColormap(["#ededed", "#2166ac", "#b2182b", "#6a51a3"])

    fig, axes = plt.subplots(N, N, figsize=(1.4 * N + 1.5, 1.4 * N + 1.5),
                             sharex=True, sharey=True, constrained_layout=True)
    for r in range(N):                     # mirror offset -> row
        for c in range(N):                 # cue wedge -> column
            ax = axes[r][c]
            home, refl = c, (r - c) % N
            arr = np.zeros(N)
            if refl == home:
                arr[home] = 3              # coincide -> single bump
            else:
                arr[home] = 1              # home
                arr[refl] = 2              # reflection
            ax.imshow(arr[None, :], cmap=cmap, vmin=0, vmax=3, aspect="auto",
                      extent=[0, N, 0, 1])
            ax.set_yticks([])
            if refl == home:               # single-bump cells: green border
                for s in ax.spines.values():
                    s.set_color("green"); s.set_linewidth(2.4)
            if r == 0:
                ax.set_title("cue %d" % c, fontsize=9)
            if c == 0:
                ax.set_ylabel("off %d" % r, fontsize=9, rotation=0, ha="right", va="center")
    for c in range(N):                     # wedge index ticks on the bottom row only
        axes[N - 1][c].set_xticks(np.arange(N) + 0.5)
        axes[N - 1][c].set_xticklabels(range(N), fontsize=5)

    fig.suptitle("heading-copy positions — %d wedges\n"
                 "rows: mirror offset r   cols: cue wedge c   "
                 "(strip x-axis = wedge 0..%d)" % (N, N - 1), fontsize=10)
    fig.legend(handles=[Patch(color="#2166ac", label="home (cue)"),
                        Patch(color="#b2182b", label="reflection = (r−c)%%%d" % N),
                        Patch(color="#6a51a3", label="coincide → single bump")],
               loc="outside lower center", ncol=3, fontsize=8)
    fig.savefig(out, dpi=150)
    print("saved figure ->", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cols", type=int, default=7)
    ap.add_argument("--out", default=None)
    ap.add_argument("--rng-seed", type=int, default=0)
    ap.add_argument("--mirror", action="store_true", help="add the dual-EB mirror projection")
    ap.add_argument("--competing-first", action="store_true",
                    help="present the two competing cues as the FIRST stimulus")
    ap.add_argument("--rotate", type=int, default=0,
                    help="rotate the mirror ring by this offset (map(w)=(offset-w)%%N)")
    ap.add_argument("--rotate-sweep", action="store_true",
                    help="sweep the mirror-ring rotation over all offsets and grid the results")
    ap.add_argument("--copy-map", action="store_true",
                    help="analytic strip grid of heading-copy positions over (cue, offset)")
    ap.add_argument("--pairwise", action="store_true",
                    help="add pairwise 'opposite-column' (anti-phase) inhibition")
    ap.add_argument("--pw-offset", type=int, default=None,
                    help="pairwise inhibition offset in wedges (default N//2)")
    ap.add_argument("--pw-weight", type=float, default=20.0,
                    help="pairwise / reflection inhibition magnitude")
    ap.add_argument("--refl-inhib", action="store_true",
                    help="add reflection-matched inhibition (E-PG[w] -> P-EG[mir(w)], tracks the reflection)")
    ap.add_argument("--cue", type=int, default=3, help="single-cue wedge (default 3)")
    ap.add_argument("--cue-side", choices=["both", "left", "right"], default="both",
                    help="drive both PB hemispheres (default) or only one side")
    args = ap.parse_args()

    if args.copy_map:
        make_copy_map_figure(args.cols, out=args.out)
        return

    if args.rotate_sweep:
        rotation_sweep(args.cols, competing_first=args.competing_first,
                       rng_seed=args.rng_seed, out=args.out)
        return

    Con = build_reduced(args.cols)
    print("built %d-wedge reduced circuit:  %s" % (args.cols, ei_summary(Con)))
    if args.mirror:
        Con = mirror_eb_ring(Con, args.cols, offset=args.rotate)
        print("dual-EB (mirror, rotate=%d):  %s   fixed wedge(s): %s"
              % (args.rotate, ei_summary(Con),
                 np.where(mir_perm(args.cols, args.rotate) == np.arange(args.cols))[0]))
    pw_off = args.pw_offset if args.pw_offset is not None else args.cols // 2
    if args.pairwise:
        Con = add_pairwise_inhibition(Con, args.cols, offset=args.pw_offset, w_inh=args.pw_weight)
        print("pairwise inhibition (offset ±%d, weight -%.0f):  %s"
              % (pw_off, args.pw_weight, ei_summary(Con)))
    if args.refl_inhib:
        Con = add_reflection_inhibition(Con, args.cols, offset=args.rotate, w_inh=args.pw_weight)
        print("reflection-matched inhibition (weight -%.0f):  %s" % (args.pw_weight, ei_summary(Con)))
    r = run_cue(Con, args.cols, rng_seed=args.rng_seed, single_cue=args.cue,
                competing_first=args.competing_first, cue_side=args.cue_side)
    readout(r)

    tag = ("dualeb" if args.mirror else "single")
    tag += ("_pw%d" % pw_off) if args.pairwise else ""
    tag += "_reflinh" if args.refl_inhib else ""
    tag += "_cue%d" % args.cue if args.cue != 3 else ""
    tag += "_%s" % args.cue_side if args.cue_side != "both" else ""
    tag += "_compfirst" if args.competing_first else ""
    out = args.out or str(FIG_DIR / f"ring_{args.cols}wedge_{tag}.png")
    title = "reduced + dual-EB (mirror)" + (f" + pairwise inh ±{pw_off}" if args.pairwise else "") \
        + (" + reflection inh" if args.refl_inhib else "")
    if args.mirror or args.pairwise or args.refl_inhib:
        make_dualeb_figure(Con, r, out, title=title)
    else:
        make_figure(Con, r, out, title="reduced circuit (matched magnitudes)")


if __name__ == "__main__":
    main()
