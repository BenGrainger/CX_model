"""
bump — a quantitative "does the ring attractor work?" score for a model run.

A working realization has three signatures (Kakaria & de Bivort 2017, Fig 2):
  1. a SHARP, localised bump in the E-PG ring (not diffuse, not saturated),
  2. that TRACKS the rotating bar (the bump sweeps around the ring), and
  3. winner-take-all during competing bars (one bump survives, not two).

We read these off the 8 left-hemisphere E-PG columns (cols 32:40 — the same ones
PBModulusMean uses for heading) via circular statistics:

  z(t) = Σ_k a_k(t) · e^{iθ_k},   θ_k = 2π k / 8
  R(t) = |z(t)| / Σ_k a_k(t)      ∈ [0,1]   — bump sharpness (vector strength)
  φ(t) = arg z(t)                            — bump heading

`bump_quality(out)` returns a metrics dict including a scalar `score` ∈ [0,1] and a
boolean `passed`.  The thresholds are arguments so the search can be made stricter
or looser without touching the model.  The search keeps the best by `score`
regardless of `passed`, so the threshold choice never silently hides good candidates.
"""
import numpy as np

EPG_RING = slice(32, 40)            # 8 left-hemisphere E-PG columns (the heading ring)

# stimulus windows (s) — must match PBexperiment timing
SWEEP_WINDOW = (0.5, 1.625)        # rotating bar
COMPETE_WINDOW = (2.25, 3.0)       # competing bars


def _ring_stats(activity):
    """Per-timestep vector strength R and heading φ for an (T, 8) ring activity.

    Uses real cos/sin sums (not a complex matmul) — same circular statistics,
    but avoids a complex-BLAS path that can crash on some numpy builds."""
    T, K = activity.shape
    theta = 2 * np.pi * np.arange(K) / K
    c = (activity * np.cos(theta)).sum(axis=1)   # elementwise reduce, not a BLAS matmul
    s = (activity * np.sin(theta)).sum(axis=1)
    total = activity.sum(axis=1)
    denom = np.where(total > 0, total, 1.0)
    R = np.where(total > 0, np.hypot(c, s) / denom, 0.0)
    phi = np.arctan2(s, c)
    return R, phi, total


def bump_quality(out, rmin=0.35, travel_min=np.pi, sat_max=0.6,
                 sweep_window=SWEEP_WINDOW, compete_window=COMPETE_WINDOW):
    """Score a PBexperiment output for working ring-attractor dynamics.

    rmin        : min median vector strength (sharpness) required in each window
    travel_min  : min total unwrapped heading travel during the sweep (radians)
    sat_max     : max allowed fraction of timesteps where the whole ring is 'on'
                  (a crude over-activity / saturation guard)
    Returns a dict: score, passed, bump_sweep, bump_compete, track_travel, saturation.
    """
    dt = out["P"].dt
    N = out["P"].N
    t = np.arange(N) * dt
    blurred = np.asarray(out["blurredImage"])[:N]
    A = np.clip(blurred[:, EPG_RING], 0, None)            # (N, 8) E-PG ring activity

    R, phi, total = _ring_stats(A)

    sweep = (t >= sweep_window[0]) & (t < sweep_window[1])
    comp = (t >= compete_window[0]) & (t < compete_window[1])
    active = total > (1e-3 * (total.max() if total.max() > 0 else 1))

    def med_R(mask):
        m = mask & active
        return float(np.median(R[m])) if m.any() else 0.0

    bump_sweep = med_R(sweep)
    bump_compete = med_R(comp)

    # heading travel during the sweep (how far the bump rotates) — unwrap φ
    sm = sweep & active
    if sm.sum() > 2:
        travel = float(np.sum(np.abs(np.diff(np.unwrap(phi[sm])))))
    else:
        travel = 0.0

    # saturation guard: fraction of all-ring "on" frames (every wedge near its max)
    ring_max = A.max() if A.max() > 0 else 1.0
    frac_on = (A > 0.5 * ring_max).mean(axis=1)            # per frame, fraction of wedges hot
    saturation = float((frac_on > 0.75).mean())

    passed = (bump_sweep >= rmin and bump_compete >= rmin
              and travel >= travel_min and saturation <= sat_max)

    score = (bump_sweep * bump_compete
             * min(travel / (2 * np.pi), 1.0)
             * max(0.0, 1.0 - saturation))

    return {"score": float(score), "passed": bool(passed),
            "bump_sweep": bump_sweep, "bump_compete": bump_compete,
            "track_travel": travel, "saturation": saturation}
