"""
simulation.py - self-contained head-direction uniqueness/persistence demo.

No dependencies beyond numpy (matplotlib only if you call a make_*figure). Result:
a recurrent PPCP/EPG loop HOLDS a heading (persistence) but cannot make it UNIQUE
without broad inhibition; the insect's broad (effective-global) Delta7 collapses two
headings to one.  See HEAD_DIRECTION_NOTES.md §10; wiring rules in ANATOMY_NOTES.md.

Quick use (pull arrays into your own figures):

    from simulation import run_experiments
    R = run_experiments()
    # each entry is a (T, n_columns) activity array -> imshow(a.T, origin='lower', aspect='auto')
    uniq_crab   = R["uniqueness"]["crab_ppcp_only"]    # 2 bumps survive
    uniq_insect = R["uniqueness"]["insect_delta7"]     # 1 bump survives
    print(R["final_bumps"], R["drift"])

Or run it to drop both a diagnostic and a publication figure next to the file:

    python simulation.py          # -> neurofigures/simulation/{hd_ring_demo,hd_findings}.png
"""

import os

import numpy as np


# ---------------------------------------------------------------------------
# rate model:  tau dr/dt = -r + f(W r + I)
# ---------------------------------------------------------------------------
def f(x, g=3.0, th=0.35, rmax=1.2):
    return np.clip(g * (x - th), 0.0, rmax)


def simulate(W, I_func, T=1200, dt=1.0, tau=20.0, r0=None, noise=0.01, seed=0):
    n = W.shape[0]
    rng = np.random.default_rng(seed)
    r = np.zeros(n) if r0 is None else r0.copy()
    R = np.zeros((T, n))
    for t in range(T):
        drive = W @ r + I_func(t)
        if noise:
            drive = drive + noise * rng.standard_normal(n)
        r = r + (dt / tau) * (-r + f(drive))
        R[t] = r
    return R


# ---------------------------------------------------------------------------
# CRAB:  PB-R/PB-L (7) <-> PCXN-R/PCXN-L (7)  = 28 units
#   PEG  PB->PCXN : cR[c]<-R[8-c]+L[c] ; cL[c]<-L[8-c]+R[c]
#   EPG  PCXN->PB : transpose (reciprocal population)
#   col-3 variant : cL3<-R5, cR3<-L5
#   PB-PB inhib   : L[g]<->R[8-g]  (point-to-point)   [step-7 form]
# ---------------------------------------------------------------------------
NH = 7


def _iR(c):  return c - 1
def _iL(c):  return NH + c - 1
def _icR(c): return 2 * NH + c - 1
def _icL(c): return 3 * NH + c - 1


def build_crab(w=0.65, w_inh=0.0, variant=True):
    W = np.zeros((4 * NH, 4 * NH))
    for c in range(1, NH + 1):
        W[_icR(c), _iR(8 - c)] += w; W[_icR(c), _iL(c)] += w      # PEG
        W[_icL(c), _iL(8 - c)] += w; W[_icL(c), _iR(c)] += w
        W[_iR(c), _icR(8 - c)] += w; W[_iR(c), _icL(c)] += w      # EPG (transpose)
        W[_iL(c), _icR(c)] += w; W[_iL(c), _icL(8 - c)] += w
    if variant:
        W[_icL(3), _iR(5)] += w; W[_icR(3), _iL(5)] += w
    for g in range(1, NH + 1):
        W[_iL(g), _iR(8 - g)] -= w_inh; W[_iR(8 - g), _iL(g)] -= w_inh
    return W


def crab_cue(headings, t, on=(50, 350), amp=1.2):
    I = np.zeros(4 * NH)
    if on[0] <= t < on[1]:
        for c in headings:
            I[_icR(c)] += amp; I[_icL(8 - c)] += amp   # both code heading c
    return I


def crab_bump(R):
    """heading readout = PCXN-R activity (7 columns)."""
    return R[:, _icR(1):_icR(7) + 1]


# ---------------------------------------------------------------------------
# INSECT reference: ring of N E-PG, local recurrence + BROAD (effective-global)
# Delta7 inhibition (each unit inhibits all others).
# ---------------------------------------------------------------------------
def build_insect(N=8, w_e=1.2, kappa=1.0, w_i=0.45):
    th = np.arange(N) * 2 * np.pi / N
    d = th[:, None] - th[None, :]
    W_exc = w_e * np.exp(kappa * (np.cos(d) - 1.0))
    W_inh = -w_i * (np.ones((N, N)) - np.eye(N))
    return W_exc + W_inh


def insect_cue(N, headings, t, on=(50, 350), amps=None):
    I = np.zeros(N)
    if on[0] <= t < on[1]:
        for k, h in enumerate(headings):
            I[h] += 1.2 if amps is None else amps[k]
    return I


def n_bumps(profile, thr=0.3, circular=False):
    """Count contiguous above-threshold runs in a 1-D activity vector.  With
    `circular`, the first and last runs are merged if both ends are on (a bump
    sitting on the ring seam counts once, not twice)."""
    on = profile > thr
    if not on.any():
        return 0
    runs = int(np.sum(on[1:] & ~on[:-1]) + (1 if on[0] else 0))
    if circular and runs > 1 and on[0] and on[-1]:
        runs -= 1
    return runs


def bump_centroid(R, circular=False):
    """Population-vector centre per timestep.  R: (T, n) activity.  Returns (T,) in
    column units [0, n); NaN where activity is negligible.  `circular` uses the
    circular mean (closed ring); otherwise the linear activity-weighted mean."""
    R = np.atleast_2d(R)
    T, n = R.shape
    tot = R.sum(axis=1)
    out = np.full(T, np.nan)
    good = tot > 1e-6
    if circular:
        th = np.arange(n) * 2 * np.pi / n
        ang = np.arctan2((R * np.sin(th)).sum(1), (R * np.cos(th)).sum(1)) % (2 * np.pi)
        out[good] = ang[good] * n / (2 * np.pi)
    else:
        out[good] = (R[good] * np.arange(n)).sum(1) / tot[good]
    return out


def drift_metric(centroid, window, n=None, circular=False):
    """RMS wander of the bump centroid over `window=(t0,t1)` (e.g. the post-cue
    period) about its own mean — small ⇒ the held bump does not drift.  Returns
    column units; circular-aware on a ring."""
    seg = centroid[window[0]:window[1]]
    seg = seg[~np.isnan(seg)]
    if seg.size < 2:
        return np.nan
    if circular and n:
        th = seg * 2 * np.pi / n
        m = np.arctan2(np.sin(th).mean(), np.cos(th).mean())
        d = (th - m + np.pi) % (2 * np.pi) - np.pi
        return float(np.sqrt(np.mean(d ** 2)) * n / (2 * np.pi))
    return float(np.std(seg))


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------
# Which readouts are a closed ring (insect EB) vs open/linear (crab bumblebee-style
# PCXN) — controls wrap-aware bump counting and circular vs linear centroid.
_CIRCULAR = {"crab_ppcp_only": False, "crab_ppcp_pbpb": False, "insect_delta7": True}


def run_experiments(T=1200, noise=0.01):
    """Return activity arrays (T x n_columns) per condition/test, plus bump counts,
    centroids and post-cue drift.  Expected: uniqueness -> crab 2 bumps, insect 1 ;
    persistence -> all 1 (and ~zero drift)."""
    Wc0 = build_crab(w_inh=0.0)     # PPCP loop only
    WcI = build_crab(w_inh=0.6)     # PPCP + PB-PB
    Wi = build_insect()
    Ni = Wi.shape[0]
    cue = (50, 350)

    def crab_run(W, hd, seed):
        return crab_bump(simulate(W, lambda t: crab_cue(hd, t), T, noise=noise, seed=seed))

    def insect_run(hd, seed, amps=None):
        return simulate(Wi, lambda t: insect_cue(Ni, hd, t, amps=amps), T, noise=noise, seed=seed)

    uniq = {
        "crab_ppcp_only": crab_run(Wc0, [2, 6], 1),
        "crab_ppcp_pbpb": crab_run(WcI, [2, 6], 1),
        # insect ring is 0-based, so columns 2 & 6 are indices 1 & 5
        "insect_delta7":  insect_run([2 - 1, 6 - 1], 1, amps=[1.3, 1.0]),
    }
    pers = {
        "crab_ppcp_only": crab_run(Wc0, [4], 2),
        "crab_ppcp_pbpb": crab_run(WcI, [4], 2),
        "insect_delta7":  insect_run([4], 2),
    }
    tests = (("uniqueness", uniq), ("persistence", pers))
    final = {t: {k: n_bumps(v[-1], circular=_CIRCULAR[k]) for k, v in d.items()}
             for t, d in tests}
    cent = {t: {k: bump_centroid(v, circular=_CIRCULAR[k]) for k, v in d.items()}
            for t, d in tests}
    drift = {k: drift_metric(cent["persistence"][k], (cue[1], T),
                             n=pers[k].shape[1], circular=_CIRCULAR[k]) for k in pers}
    return {"uniqueness": uniq, "persistence": pers, "final_bumps": final,
            "centroids": cent, "drift": drift, "cue_window": cue}


# ---------------------------------------------------------------------------
# Robustness sweeps — does the uniqueness verdict survive a band of parameters?
# Each grid cell = final bump count of the two-heading uniqueness test.
# ---------------------------------------------------------------------------
def sweep_crab(w_vals, w_inh_vals, T=900, seed=1):
    """Crab final-bump-count grid over (PPCP weight w, PB-PB inhibition w_inh).
    Rows = w_inh ascending, cols = w ascending.  Expected: stuck at 2 (PB cannot
    enforce uniqueness, regardless of point-to-point PB-PB strength)."""
    G = np.zeros((len(w_inh_vals), len(w_vals)), dtype=int)
    for i, wi in enumerate(w_inh_vals):
        for j, ww in enumerate(w_vals):
            W = build_crab(w=ww, w_inh=wi)
            R = crab_bump(simulate(W, lambda t: crab_cue([2, 5], t), T, noise=0.0, seed=seed))
            G[i, j] = n_bumps(R[-1], circular=False)
    return G


def sweep_insect(we_vals, wi_vals, N=8, T=900, seed=1):
    """Insect final-bump-count grid over (recurrent excitation w_e, broad inhibition
    w_i).  Expected: collapses 2 -> 1 once the global inhibition is strong enough."""
    G = np.zeros((len(wi_vals), len(we_vals)), dtype=int)
    for i, wi in enumerate(wi_vals):
        for j, we in enumerate(we_vals):
            W = build_insect(N=N, w_e=we, w_i=wi)
            R = simulate(W, lambda t: insect_cue(N, [1, 4], t, amps=[1.3, 1.0]), T, noise=0.0, seed=seed)
            G[i, j] = n_bumps(R[-1], circular=True)
    return G


# ---------------------------------------------------------------------------
# Optional reference figure (matplotlib only imported here).
# ---------------------------------------------------------------------------
def make_figure(results=None, path="neurofigures/simulation/hd_ring_demo.png", dpi=160):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if results is None:
        results = run_experiments()
    cols = ["crab_ppcp_only", "crab_ppcp_pbpb", "insect_delta7"]
    titles = ["crab: PPCP only", "crab: PPCP + PB-PB", "insect: + broad inhibition"]
    fig, ax = plt.subplots(2, 3, figsize=(10, 5.5))
    for row, test in enumerate(["uniqueness", "persistence"]):
        for col, key in enumerate(cols):
            a = results[test][key]
            ax[row, col].imshow(a.T, aspect="auto", origin="lower", cmap="magma",
                                vmin=0, vmax=1.2, extent=[0, a.shape[0], 0.5, a.shape[1] + 0.5])
            nb = results["final_bumps"][test][key]
            ax[row, col].set_title("%s\n%s: %d bump(s)" % (titles[col], test, nb),
                                   color=("green" if nb == 1 else "crimson"), fontsize=9)
            ax[row, col].set_xlabel("time"); ax[row, col].set_ylabel("heading col")
    fig.tight_layout()
    if os.path.dirname(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# UNIFIED RING comparison (the panel-8 result).  ONE Drosophila-style ring of
# ReLU (graded) units on a Mexican-hat substrate (narrow local excitation minus
# a local inhibitory surround), so a single bump self-localises.  The two
# circuits differ ONLY in their long-range inhibition:
#   global   (insect Δ7, all-to-all)   -> a SINGLE heading bump  (uniqueness)
#   pairwise (crab PB-PB, i <-> i+N/2)  -> TWO bumps persist      (no uniqueness)
# Same two cued headings in both.  The verdict is set by inhibition TOPOLOGY,
# not strength — it holds across w_i in a broad band (see ring_proto sweeps /
# HEAD_DIRECTION_NOTES.md §10).  This supersedes the old build_crab/build_insect
# split, which confounded the comparison by using two different architectures.
# ---------------------------------------------------------------------------
RING_N = 8
RING_RMAX = 1.5
# cols are 0-based ring indices; display column = index + 1.  Cue headings 2 & 5
# (indices 1 & 4) — NOT an opposite pair, so the pairwise i<->i+N/2 link cannot
# bridge them and BOTH bumps survive; global inhibition still collapses to one.
RING_COLS = [1, 4]
RING_AMPS = [0.6, 0.45]       # weak + asymmetric: competition resolves graded (sub-cap)
RING_CUE_ON = (50, 350)


def _ring_f(x, g=3.0, th=0.1, rmax=RING_RMAX):
    return np.clip(g * (x - th), 0.0, rmax)   # ReLU with a high soft cap (anti-runaway)


def build_ring(inhib, N=RING_N, w_e=1.0, ke=4.0, w_s=0.4, ki=1.2, w_i=0.5):
    """Mexican-hat ring + long-range inhibition.  inhib in {'global','pairwise'}.
    ke (narrow) excitation minus w_s/ki (broader) local surround = self-localising
    bump; then global all-to-all OR pairwise opposite-partner inhibition on top."""
    ang = np.arange(N) * 2 * np.pi / N
    d = ang[:, None] - ang[None, :]
    W = w_e * np.exp(ke * (np.cos(d) - 1.0)) - w_s * np.exp(ki * (np.cos(d) - 1.0))
    if inhib == "global":
        W = W - w_i * (np.ones((N, N)) - np.eye(N))
    elif inhib == "pairwise":
        for i in range(N):
            W[i, (i + N // 2) % N] -= w_i       # point-to-point: opposite partner
    else:
        raise ValueError("inhib must be 'global' or 'pairwise', got %r" % inhib)
    return W


def ring_cue(N, cols, t, on=RING_CUE_ON, amps=None):
    I = np.zeros(N)
    if on[0] <= t < on[1]:
        for k, c in enumerate(cols):
            I[c] += amps[k] if amps else 0.5
    return I


def ring_simulate(W, cols=RING_COLS, amps=RING_AMPS, T=1200, dt=1.0, tau=20.0,
                  noise=0.01, seed=3, on=RING_CUE_ON):
    N = W.shape[0]
    rng = np.random.default_rng(seed)
    r = np.zeros(N)
    R = np.zeros((T, N))
    for t in range(T):
        drive = W @ r + ring_cue(N, cols, t, on=on, amps=amps)
        if noise:
            drive = drive + noise * rng.standard_normal(N)
        r = r + (dt / tau) * (-r + _ring_f(drive))
        R[t] = r
    return R


def ring_uniqueness(seed=3, T=1200, noise=0.01):
    """Run the pairwise (crab) and global (insect) circuits on the shared ring.
    Returns {'pairwise','global'} activity arrays (T x N), bump counts (closed
    ring), and the cue window.  Expected: pairwise -> 2, global -> 1."""
    out = {m: ring_simulate(build_ring(m), T=T, noise=noise, seed=seed)
           for m in ("pairwise", "global")}
    out["n_bumps"] = {m: n_bumps(out[m][-1], thr=0.3, circular=True)
                      for m in ("pairwise", "global")}
    out["cue_window"] = RING_CUE_ON
    return out


def draw_uniqueness_pair(ax_crab, ax_insect, results=None,
                         title_fs=10, label_fs=8, count_fs=9):
    """Draw the uniqueness contrast on ONE shared ring into two supplied axes:
    the crab's pairwise PB-PB inhibition keeps TWO bumps; the insect's global Δ7
    collapses to ONE.  For embedding in Panel 8.  Computes the ring results if not
    supplied (via ring_uniqueness); returns them."""
    if results is None:
        results = ring_uniqueness()
    fb = results["n_bumps"]
    c1 = results["cue_window"][1]

    def _raster(ax, A, title, n, show_ylabel):
        ax.imshow(A.T, aspect="auto", origin="lower", cmap="magma", vmin=0,
                  vmax=RING_RMAX, extent=[0, A.shape[0], 0.5, A.shape[1] + 0.5])
        ax.axvline(c1, color="white", lw=0.8, ls=(0, (2, 2)))
        ax.set_title(title, fontsize=title_fs, pad=3)
        ax.set_xlabel("time (steps)", fontsize=label_fs)
        if show_ylabel:
            ax.set_ylabel("heading column", fontsize=label_fs)
        ax.set_yticks([1, A.shape[1]]); ax.set_xticks([0, A.shape[0]])
        ax.tick_params(labelsize=label_fs - 1)
        ax.text(0.96, 0.93, "%d bump%s" % (n, "" if n == 1 else "s"),
                transform=ax.transAxes, ha="right", va="top", fontsize=count_fs,
                color="white", fontweight="bold")

    _raster(ax_crab,   results["pairwise"], "crab\npairwise PB→PB",
            fb["pairwise"], True)
    _raster(ax_insect, results["global"],   "insect\nglobal Δ7",
            fb["global"], False)
    return results


def make_nature_figure(path="neurofigures/simulation/hd_findings.png", dpi=300,
                       results=None):
    """Publication-style summary of the findings (clean, sans-serif, lettered A–F):
      A–C  uniqueness (two headings cued): crab PPCP-only AND crab PPCP+PB-PB keep
           TWO bumps; the insect's broad (global) inhibition collapses to ONE.
      D    persistence: a single cued bump is held after the cue is removed
           (white = bump centroid; flat ⇒ no drift).
      E–F  robustness: final bump count across (w, w_inh) for the crab and across
           (w_e, w_i) for the insect — the verdicts hold over a parameter band."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import gridspec
    from matplotlib.colors import ListedColormap, BoundaryNorm
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        # axis numbers + labels/titles 25% larger (readable at half display width)
        "font.size": 11.25, "axes.linewidth": 0.7, "axes.titlesize": 12.5,
        "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "xtick.labelsize": 10, "ytick.labelsize": 10, "figure.dpi": dpi,
    })
    if results is None:
        results = run_experiments()
    c1 = results["cue_window"][1]

    fig = plt.figure(figsize=(29.7 / 2.54, 21.0 / 2.54))   # true A4 landscape (29.7×21.0 cm)
    gs = gridspec.GridSpec(2, 3, figure=fig, left=0.075, right=0.84, top=0.72,
                           bottom=0.10, hspace=0.42, wspace=0.40)

    # FENS lettering.  This panel is placed at HALF the others' poster width, so its
    # letters + message title are pre-doubled (display_frac 0.5) so they match the
    # other panels after the half-scaling.  Base 18/16 pt at the 27.3 cm reference
    # (KEEP IN SYNC with figure.py / diagrams.py); the figure crops to ≈ full A4.
    _sc    = (28.0 / 27.3) / 0.5                  # width factor ÷ display_frac ≈ 2.05
    lbl_fs = 18.0 * _sc                           # ≈ 37 pt panel letters
    ttl_fs = 16.0 * _sc                           # ≈ 33 pt message title

    # FENS-style message title across the top (gridspec top lowered to clear it;
    # wrapped to stay within the figure width at this enlarged size).
    import textwrap
    _tchars = max(20, int(28.0 / (ttl_fs * 0.5 / 72.0 * 2.54)))
    fig.text(0.5, 0.99, "\n".join(textwrap.wrap(
        "The EPG–PEG–Δ7 loop yields a unique bump; our proposed crab circuit, "
        "lacking broad inhibition, does not enforce one", width=_tchars)),
        ha="center", va="top", fontsize=ttl_fs, fontweight="bold", linespacing=1.12)

    def letter(ax, s):                                # ~2 letter-widths left of the axes
        ax.text(-0.28, 1.12, s, transform=ax.transAxes, fontsize=lbl_fs,
                fontweight="bold", va="top", ha="left")

    def raster(ax, A, title, centroid=None):
        im = ax.imshow(A.T, aspect="auto", origin="lower", cmap="magma", vmin=0,
                       vmax=1.2, extent=[0, A.shape[0], 0.5, A.shape[1] + 0.5])
        ax.axvline(c1, color="white", lw=0.7, ls=(0, (2, 2)))
        if centroid is not None:
            ax.plot(np.arange(A.shape[0]), centroid + 1.0, color="white", lw=0.8)
        ax.set_title(title, pad=3)
        ax.set_xlabel("time (steps)"); ax.set_ylabel("heading column")
        ax.set_yticks([1, A.shape[1]])
        ax.set_xticks([0, A.shape[0]])                # ends only — no intermediate ticks
        return im

    # Row 1 — uniqueness (the core result)
    uq, fb = results["uniqueness"], results["final_bumps"]["uniqueness"]
    specs = [("A", "crab_ppcp_only", "crab — PPCP loop only"),
             ("B", "crab_ppcp_pbpb", "crab — PPCP + PB-PB"),
             ("C", "insect_delta7",  "insect — global inhibition")]
    for col, (lab, key, title) in enumerate(specs):
        ax = fig.add_subplot(gs[0, col])
        im = raster(ax, uq[key], title)
        ax.text(0.96, 0.93, "%d bump%s" % (fb[key], "" if fb[key] == 1 else "s"),
                transform=ax.transAxes, ha="right", va="top", fontsize=8.75,
                color="white", fontweight="bold")
        letter(ax, lab)
    # Two legends side by side in the right margin: activity (ticks+label on the
    # LEFT) next to bumps (ticks+label on the RIGHT) so nothing collides between them.
    cax = fig.add_axes([0.90, 0.30, 0.013, 0.36])
    cb = fig.colorbar(im, cax=cax, ticks=[0, 0.6, 1.2])
    cb.ax.yaxis.set_ticks_position("left")
    cb.ax.yaxis.set_label_position("left")
    cb.set_label("activity", fontsize=10); cb.ax.tick_params(labelsize=8.75)

    # Row 2 — d persistence (with centroid), e crab sweep, f insect sweep
    axd = fig.add_subplot(gs[1, 0])
    raster(axd, results["persistence"]["crab_ppcp_only"], "crab — persistence",
           centroid=results["centroids"]["persistence"]["crab_ppcp_only"])
    axd.text(0.96, 0.93, "drift %.2f" % results["drift"]["crab_ppcp_only"],
             transform=axd.transAxes, ha="right", va="top", fontsize=8.125,
             color="white")
    letter(axd, "D")

    bmap = ListedColormap(["#efefef", "#4c78a8", "#e45756", "#b279a2"])  # 0,1,2,3
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], bmap.N)

    w_vals, wi_vals = np.linspace(0.40, 0.90, 6), np.linspace(0.0, 1.0, 6)
    Gc = sweep_crab(w_vals, wi_vals)
    axe = fig.add_subplot(gs[1, 1])
    axe.imshow(Gc, origin="lower", cmap=bmap, norm=norm, aspect="auto",
               extent=[w_vals[0], w_vals[-1], wi_vals[0], wi_vals[-1]])
    axe.set_title("crab — final bumps"); axe.set_xlabel(r"PPCP weight $w$")
    axe.set_ylabel(r"PB-PB inhib. $w_{inh}$"); letter(axe, "E")
    axe.set_xticks(np.round(np.linspace(w_vals[0], w_vals[-1], 3), 2))
    axe.set_yticks(np.round(np.linspace(wi_vals[0], wi_vals[-1], 3), 2))

    we_vals, wii_vals = np.linspace(0.6, 1.6, 6), np.linspace(0.0, 0.9, 6)
    Gi = sweep_insect(we_vals, wii_vals)
    axf = fig.add_subplot(gs[1, 2])
    imf = axf.imshow(Gi, origin="lower", cmap=bmap, norm=norm, aspect="auto",
                     extent=[we_vals[0], we_vals[-1], wii_vals[0], wii_vals[-1]])
    axf.set_title("insect — final bumps"); axf.set_xlabel(r"excitation $w_e$")
    axf.set_ylabel(r"inhibition $w_i$"); letter(axf, "F")
    axf.set_xticks(np.round(np.linspace(we_vals[0], we_vals[-1], 3), 2))
    axf.set_yticks(np.round(np.linspace(wii_vals[0], wii_vals[-1], 3), 2))
    cax2 = fig.add_axes([0.94, 0.30, 0.013, 0.36])           # beside the activity bar
    cb2 = fig.colorbar(imf, cax=cax2, ticks=[0, 1, 2, 3])
    cb2.set_label("bumps", fontsize=10); cb2.ax.tick_params(labelsize=8.75)

    if os.path.dirname(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor="white",
                bbox_inches="tight", pad_inches=0.05)          # crop to content
    plt.close(fig)
    return path


if __name__ == "__main__":
    R = run_experiments()
    print("final bump counts:", R["final_bumps"])
    print("persistence drift (cols):",
          {k: round(v, 3) for k, v in R["drift"].items()})
    print("saved", make_figure(R))
    print("saved", make_nature_figure(results=R))