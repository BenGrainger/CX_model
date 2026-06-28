"""
flyLI — the non-spiking leaky-integrator variant (Kakaria & de Bivort 2017).

Unlike flyLIF, this model builds its OWN stimulus internally (a triangular "Sweeping
Bar v2" sweep followed by a competing-bar stimulus over 2.25–3.25 s) and uses a
graded synaptic transfer `inCurrent · tanh(100·(V−V0))`.  The per-neuron loop is
vectorised over neurons (identical maths; each neuron reads only t-1 values).

`params` may be a `Params` or a dict.  flyLI's own default total time is 4 s (it
needs ≥~3.25 s for the competitor window); that default is applied when the caller
leaves `Params` at its 0.5 s flyLIF default.  Per-step current noise uses fresh
draws, so runs are not bit-identical to a given MATLAB run (stochastic there too).
"""
from dataclasses import replace
import numpy as np

from .params import Params


def flyLI(params, connect, seed=None):
    params = Params.from_mapping(params)
    if params.time == 0.5 and params.N is None:        # honour flyLI.m's own 4 s default
        params = replace(params, time=4)

    connect = np.asarray(connect, float)
    dt = params.dt
    V0 = params.V0
    Cmem = params.Cmem
    Rmem = params.Rmem
    N = params.n_steps
    numNeurons = connect.shape[0]
    rng = np.random.default_rng(seed)

    # ── stimulus: Sweeping Bar v2 (overwrites any external config) ───────────
    stimulus1 = np.zeros((N, 16))
    pulseLength = int(0.25 / dt)
    pulseShift = pulseLength // 2
    experimentStartTime = int(0.5 / dt)
    stimPhase = 7
    Xq = [0, 0.5, 1]
    Vq = [0, 1, 0]
    for ii in range(8):                                # MATLAB i = 1:8
        w0 = pulseShift * ii + experimentStartTime      # 0-based start
        w = np.arange(w0, w0 + pulseLength)
        pos = (w - w[0]) / (w[-1] - w[0])
        VTemp = np.interp(pos, Xq, Vq)
        col = (ii + 1 + stimPhase) % 8                   # mod(i+stimPhase,8)+1 → 0-based
        stimulus1[w, col] = VTemp
        stimulus1[w, col + 8] = VTemp

    # competing-bar stimulus — columns [2 6 10 14] (1-based) = [1, 5, 9, 13] (0-based)
    stim2 = np.arange(int(2.25 / dt) - 1, int(np.ceil(3.25 / dt)))   # (2.25/dt):ceil(3.25/dt)
    stimulus1[np.ix_(stim2, [1, 5, 9, 13])] = 1

    # ── input current ───────────────────────────────────────────────────────
    inputNeurons = np.r_[32:40, 42:50]                 # [33:40 43:50] 1-based
    dcCurrentScalingFactor = 0.05    # empirical: gives bump-like behaviour w/ default con
    inCurrent = 5e-9 * dcCurrentScalingFactor
    Iin = np.zeros((N, numNeurons))
    Iin[:, inputNeurons] = inCurrent * stimulus1

    currentNoise = 0.15 * 2e-9

    # ── integrate ───────────────────────────────────────────────────────────
    V = np.zeros((N, numNeurons)) + V0
    for t in range(1, N):                              # MATLAB t = 2:N
        VtoI = inCurrent * np.tanh(100 * (V[t - 1] - V0))
        currentTemp = Iin[t - 1] + (VtoI @ connect) + currentNoise * rng.standard_normal(numNeurons)
        dV = (1.0 / Cmem) * ((V0 - V[t - 1]) / Rmem + currentTemp)
        V[t] = V[t - 1] + dV * dt

    return {"Iin": Iin, "V": V, "I": np.zeros((N, numNeurons)),
            "connect": connect, "P": params.resolved()}
