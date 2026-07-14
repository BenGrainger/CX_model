#!/usr/bin/env python
"""
reduced_circuit_figure.py  —  fork / standalone recap of the notebook's §4.

Recapitulates two pieces of `pb_ring_attractor_new.ipynb` as a plain script and
saves ONE combined PNG:

  1. the *reduced* connectivity matrix — the best HPC realization with the
     P-ENs (the rotation engine) removed, isolating the E-PG <-> P-EG + Δ7
     *holding* sub-circuit;
  2. the *cue experiment* — a Figure-2-style interleaved protocol
        dark -> single cue (w3) -> dark -> two competing cues (w1,w5) -> dark
     viewed "in the EB" (PB hemispheres collapsed onto the 8-wedge heading ring),
     testing persistence (does the bump hold through darkness?) and uniqueness
     (does Δ7 keep it a single bump under competing cues?).

The figure puts all the outs together: reduced connectivity | cue rate | input
spikes | E-PG raster (A) | rate heatmaps (B). The persistence/uniqueness readout
is printed to stdout.

This is written as small functions (load -> reduce -> run -> plot) so that
connectivity *permutations* can be dropped in later by swapping `reduce_connectivity`
or feeding a different `Con` to `run_cue_experiment`.

Run (base env has matplotlib; the `knossos` env is missing it):
    conda activate base
    python reduced_circuit_figure.py
"""
import argparse
import os
import pathlib

import numpy as np

from cx_setup import cx                       # registers the cx_model package

FIG_DIR = pathlib.Path(__file__).resolve().parent / "figures"

import matplotlib
matplotlib.use("Agg")                       # headless: write a PNG, no display
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

from cx_model.lif import simulate_lif
from cx_model.stimulus import (BASELINE_RATE, INPUT_LIST, SWEEP_RATE,
                               poisson_sample)
from cx_model.PBMultiPanelPlot import _MOLASPASS

# neuron blocks (0-based); Δ7 = the paper's "Pintr" cells
BLOCKS = [("P-EN", 0, 16), ("P-EG", 16, 32), ("E-PG", 32, 50), ("Δ7", 50, 60)]

# cue protocol (EB wedges + timing), matching the notebook
SINGLE_CUE = 3
COMPETE = (1, 5)


# ── connectivity ─────────────────────────────────────────────────────────────
def load_best(run_dir, require_pass=True):
    """Load the best-scoring connectivity saved by search_connectivity.py.

    Picks the highest `score` among passing `working_*.npz` (or falls back to
    `best_*.npz`). Resolves `run_dir` relative to the repo whether run from here
    or a parent. Returns the loaded NpzFile.
    """
    import glob

    if not os.path.isabs(run_dir):
        here = pathlib.Path(__file__).resolve().parent
        for base in (here, here.parent):
            if (base / run_dir).exists():
                run_dir = str(base / run_dir)
                break
    files = sorted(glob.glob(os.path.join(run_dir, "working_*.npz")))
    if not files and not require_pass:
        files = sorted(glob.glob(os.path.join(run_dir, "best_*.npz")))
    if not files:
        raise FileNotFoundError(f"no *.npz in {run_dir!r} — has the search run?")
    return max((np.load(f) for f in files), key=lambda d: float(d["score"]))


def reduce_connectivity(Con):
    """Remove the P-ENs: zero rows + cols 0:16, isolating the holding sub-circuit.

    (Future connectivity *permutations* can replace this step.)
    """
    Con = np.array(Con, float)
    Con[0:16, :] = 0
    Con[:, 0:16] = 0
    return Con


def ei_summary(Con):
    """Return an excitatory/inhibitory one-liner for a connectivity matrix."""
    Con = np.asarray(Con, float)
    pos, neg = Con[Con > 0], Con[Con < 0]
    ratio = pos.sum() / (-neg.sum()) if neg.size else float("inf")
    return ("exc: %d syn (sum %+.0f)   inh: %d (sum %+.0f)   E/I %.2f"
            % (pos.size, pos.sum(), neg.size, neg.sum(), ratio))


# ── the cue experiment ───────────────────────────────────────────────────────
def run_cue_experiment(Con, time=4.0, dt=1e-4, rng_seed=0, injected_current=None):
    """Run the interleaved cue protocol on `Con` and return everything the
    figure + readout need, collapsed onto the 8-wedge EB heading ring.

    injected_current : optional (60,) constant per-neuron current in AMPS (the
    flyLIF2 / TRP path) — use it to apply a tonic symmetry-breaking bias.
    """
    p = cx.Params(time=time, dt=dt)
    N = p.n_steps
    t = np.arange(N) * dt
    cue1 = (t >= 0.5) & (t < 1.5)                    # single cue window
    comp = (t >= 2.5) & (t < 3.5)                    # competing cues window

    # protocol: dark -> cue w3 -> dark -> competing cues w1,w5 -> dark
    stim = np.zeros((N, 16))
    stim[cue1, SINGLE_CUE] = 1
    stim[cue1, SINGLE_CUE + 8] = 1
    for w in COMPETE:
        stim[comp, w] = 1
        stim[comp, w + 8] = 1
    spikes = poisson_sample(stim, BASELINE_RATE, dt,
                            np.random.default_rng(rng_seed), sweepRate=SWEEP_RATE)

    # run -> onset spikes -> smoothed firing rate (Hz)
    out = simulate_lif(p, Con, INPUT_LIST, spikes, injected_current=injected_current)
    V = out["V"][:N]
    onset = np.zeros((N, 60))
    onset[1:] = (V[1:] > 0) & (V[:-1] <= 0)
    rate = gaussian_filter1d(onset.T, sigma=(120 * (1e-3 / dt)) / 5,
                             axis=1, truncate=2.5) / dt

    # collapse PB hemispheres -> 8-wedge EB ring (E-PG, P-EG); Δ7 stay a block
    return dict(
        t=t, N=N, dt=dt,
        stim=stim, spikes=spikes, onset=onset,
        epg_eb=0.5 * (rate[32:40] + rate[42:50]),
        peg_eb=0.5 * (rate[16:24] + rate[24:32]),
        d7=rate[50:60],
        stim_eb=(stim[:, :8] * SWEEP_RATE + BASELINE_RATE).T,
    )


def persistence_readout(r):
    """Print rate / bump-sharpness / bump-position per protocol epoch (E-PG ring)."""
    t, epg_eb = r["t"], r["epg_eb"]
    theta = 2 * np.pi * np.arange(8) / 8
    cc = (epg_eb.T * np.cos(theta)).sum(1)
    ss = (epg_eb.T * np.sin(theta)).sum(1)
    tot = epg_eb.sum(0)
    R = np.where(tot > 0, np.hypot(cc, ss) / np.where(tot > 0, tot, 1), 0)
    pos = (np.arctan2(ss, cc) % (2 * np.pi)) / (2 * np.pi) * 8
    print("\npersistence / uniqueness (E-PG EB ring):")
    for lab, (w0, w1) in [("cue w3 ", (0.6, 1.4)), ("dark   ", (1.6, 2.4)),
                          ("compete", (2.6, 3.4)), ("dark   ", (3.6, 4.0))]:
        m = (t >= w0) & (t < w1)
        print("  %s | rate %5.1f Hz  sharpness %.2f  bump@wedge %.1f"
              % (lab, epg_eb[:, m].mean(), np.median(R[m]), np.median(pos[m])))


# ── the combined figure ──────────────────────────────────────────────────────
def make_figure(Con_reduced, r, out_png, title_suffix=""):
    """One PNG: reduced connectivity matrix | cue rate | spikes | raster A | heatmaps B."""
    t, N, dt = r["t"], r["N"], r["dt"]
    onset, stim, spikes = r["onset"], r["stim"], r["spikes"]

    fig = plt.figure(figsize=(16, 9), constrained_layout=True)
    subL, subR = fig.subfigures(1, 2, width_ratios=[1.0, 1.35])

    # ── left: reduced connectivity matrix ──
    axC = subL.subplots()
    vmax = np.abs(Con_reduced).max()
    imC = axC.imshow(Con_reduced, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                     interpolation="nearest")
    centers = [(lo + hi - 1) / 2 for _, lo, hi in BLOCKS]
    names = [b[0] for b in BLOCKS]
    for _, lo, hi in BLOCKS:
        if lo > 0:
            axC.axhline(lo - 0.5, color="k", lw=0.8)
            axC.axvline(lo - 0.5, color="k", lw=0.8)
    axC.set_xticks(centers); axC.set_xticklabels(names)
    axC.set_yticks(centers); axC.set_yticklabels(names)
    axC.set_xlabel("postsynaptic"); axC.set_ylabel("presynaptic")
    axC.set_title("reduced connectivity — P-EN removed" + title_suffix, fontsize=11)
    cbC = subL.colorbar(imC, ax=axC, fraction=0.046, pad=0.04)
    cbC.set_label("synaptic weight")
    axC.text(0.0, -0.14, ei_summary(Con_reduced), transform=axC.transAxes,
             fontsize=8, family="monospace", va="top")

    # ── right: the 4 stacked experiment panels ──
    axS, axP, axA, axB = subR.subplots(
        4, 1, sharex=True,
        gridspec_kw=dict(height_ratios=[0.4, 0.7, 0.9, 1.6]))

    # cue rate (deterministic)
    axS.imshow(r["stim_eb"], aspect="auto", cmap="magma", vmin=0,
               extent=[0, N * dt, 8, 0], interpolation="nearest")
    axS.set_yticks([]); axS.set_ylabel("cue rate\n(EB wedge)")
    subR.suptitle("reduced circuit (no P-EN):  dark → cue w3 → dark → "
                  "competing cues w1,w5 → dark", fontsize=11)

    # Poisson realization driving the E-PGs, per EB wedge
    for c in range(8):
        ts = t[spikes[:, c] | spikes[:, c + 8]]
        axP.vlines(ts, c + 0.1, c + 0.9, color="k", lw=0.3)
    axP.set_ylim(8, 0); axP.set_yticks([]); axP.set_ylabel("input spikes\n(EB wedge)")

    # A — E-PG raster on the EB ring: left=red, right=green
    for c in range(8):
        axA.vlines(t[1:][onset[1:, 32 + c] > 0], c + 0.10, c + 0.55,
                   color="firebrick", lw=0.5)
        axA.vlines(t[1:][onset[1:, 42 + c] > 0], c + 0.45, c + 0.90,
                   color="seagreen", lw=0.5)
    axA.set_ylim(8, 0); axA.set_yticks([]); axA.set_ylabel("E-PG\n(EB wedge)")
    axA.text(-0.06, 0.5, "A", transform=axA.transAxes, fontsize=14,
             fontweight="bold", va="center")

    # B — rate heatmaps; E-PG/P-EG on the EB ring, Δ7 as a block
    Bimg = np.vstack([r["epg_eb"], r["peg_eb"], r["d7"]])   # 8 + 8 + 10 = 26 rows
    imB = axB.imshow(Bimg, aspect="auto", cmap=_MOLASPASS, vmin=0, vmax=147,
                     extent=[0, N * dt, 26, 0], interpolation="nearest")
    for lo in (8, 16):
        axB.axhline(lo, color="w", lw=1.2)
    for lo, hi, name in [(0, 8, "E-PG"), (8, 16, "P-EG"), (16, 26, "Δ7")]:
        axB.annotate(name, xy=(-0.02, (lo + hi) / 2),
                     xycoords=("axes fraction", "data"), ha="right", va="center")
    axB.set_yticks([]); axB.set_xlabel("time (s)"); axB.set_xlim(0, N * dt)
    axB.text(-0.06, 0.5, "B", transform=axB.transAxes, fontsize=14,
             fontweight="bold", va="center")
    cbB = subR.colorbar(imB, ax=[axS, axP, axA, axB], fraction=0.02, pad=0.02)
    cbB.set_label("firing rate (spikes/s)")

    # protocol boundaries + top labels
    for ax in (axS, axP, axA, axB):
        for xb in (0.5, 1.5, 2.5, 3.5):
            ax.axvline(xb, color="0.7", lw=0.6, ls="--")
    for x0, x1, lab in [(0, 0.5, "dark"), (0.5, 1.5, "cue w3"), (1.5, 2.5, "dark"),
                        (2.5, 3.5, "cues w1,w5"), (3.5, 4.0, "dark")]:
        axS.annotate(lab, xy=((x0 + x1) / 2, 1.06),
                     xycoords=("data", "axes fraction"),
                     ha="center", va="bottom", fontsize=8)

    fig.savefig(out_png, dpi=150)
    print(f"\nsaved figure -> {out_png}")


# ── main ─────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", default="runs/search1",
                    help="HPC search output with working_*.npz / best_*.npz")
    ap.add_argument("--out", default=str(FIG_DIR / "reduced_8wedge.png"))
    ap.add_argument("--rng-seed", type=int, default=0,
                    help="seed for the Poisson stimulus realization")
    args = ap.parse_args()

    d = load_best(args.run_dir, require_pass=True)
    Con = d["Con"]
    print("loaded best realization  idx=%d score=%.3f passed=%s seed=%d"
          % (int(d["idx"]), float(d["score"]), bool(d["passed"]), int(d["seed"])))
    print("full:    " + ei_summary(Con))

    Con_reduced = reduce_connectivity(Con)
    print("reduced: " + ei_summary(Con_reduced))

    r = run_cue_experiment(Con_reduced, rng_seed=args.rng_seed)
    persistence_readout(r)
    make_figure(Con_reduced, r, args.out,
                title_suffix=f"  (idx={int(d['idx'])}, score={float(d['score']):.3f})")


if __name__ == "__main__":
    main()
