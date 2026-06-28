"""
PBexperiment — set up a stimulus, run one of the three models, and form the
Gaussian-blurred bump image used for the readout/plots.

This is now a thin orchestrator: stimulus construction lives in stimulus.py, the
spiking core in lif.py, and the graded variant in flyLI.py.  Behaviour matches
PBexperiment.m exactly — the `*Bool` switches default to 0 (background-only run);
pass e.g. `TwinBarBool=1` to enable one.  `lifMode`: 0→flyLIF (spiking),
1→flyLIF2 (+TRP current `pA`), 2→flyLI (graded).

`connect` is normally the real-valued weight matrix `PBa`.  An integer LABEL matrix
would need `PBcon.m` (not shipped with the MATLAB) and raises here.
"""
import numpy as np

from .params import Params
from .stimulus import build_stimulus, poisson_sample, INPUT_LIST, SWEEP_RATE
from .lif import simulate_lif
from .flyLI import flyLI

try:
    from scipy.ndimage import gaussian_filter1d
except Exception:                                   # pragma: no cover
    gaussian_filter1d = None


def blur_spikes(V, dt, blurWidthMs=120):
    """Gaussian-blurred spike image (the bump picture): threshold V>0 to a spike
    raster, then blur along time with σ = blurWidth/5, mirroring PBexperiment.m's
    `imfilter(...,fspecial('gaussian',[1,blurWidth],blurWidth/5))`."""
    Spikes = (np.asarray(V).T > 0).astype(float)        # (numNeurons, T)
    blurWidth = blurWidthMs * (1e-3 / dt)
    if gaussian_filter1d is None:                       # fallback: no scipy
        return Spikes.T
    blurred = gaussian_filter1d(Spikes, sigma=blurWidth / 5, axis=1, truncate=2.5)
    return blurred.T                                    # (T, numNeurons)


def PBexperiment(connect, visBool=0, lifMode=0, pA=None, seed=None,
                 time=4, pscWeights=20, **flags):
    rng = np.random.default_rng(seed)
    connect = np.asarray(connect, float)

    # ── connectivity: integer labels need PBcon; real weights used directly ──
    if float(np.mod(np.sum(connect), 1)) == 0:
        raise NotImplementedError(
            "connect is an integer LABEL matrix.  Generate weights from it first with "
            "cx_model.PBcon(connect, pscWeights, rng=...) (the reconstructed generator), "
            "or pass the shipped real-valued weight matrix PBa "
            "(connectivity.load_connectivity).")

    params = Params(pscWeights=pscWeights, time=time, dt=1e-4)   # 4 or 2 s for most figures
    params.inputDetails = dict(flags)

    # ── stimulus → Poisson spike trains ─────────────────────────────────────
    stim, baselineRate = build_stimulus(params, **flags)
    inputPSCs = poisson_sample(stim, baselineRate, params.dt, rng, sweepRate=SWEEP_RATE)

    # ── run the chosen model ────────────────────────────────────────────────
    if lifMode == 0:
        out = simulate_lif(params, connect, INPUT_LIST, inputPSCs)
    elif lifMode == 1:
        injected = np.asarray(pA, float) * 1e-9         # nA → A (flyLIF2's TRP)
        out = simulate_lif(params, connect, INPUT_LIST, inputPSCs, injected_current=injected)
    elif lifMode == 2:
        out = flyLI(params, connect, seed=seed)
        out["inputPSCs"] = np.array([])
    else:
        raise ValueError(f"unknown lifMode {lifMode!r} (expected 0, 1 or 2)")

    out["classMeans"] = out["classStds"] = "inherited"
    out["blurredImage"] = blur_spikes(out["V"], out["P"].dt)

    if visBool == 1:
        from .PBMultiPanelPlot import PBMultiPanelPlot
        PBMultiPanelPlot(out)
    return out
