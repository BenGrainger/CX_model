"""
templates — the waveform kernels of the spiking model, as pure functions.

Three pieces, each lifted verbatim (same arithmetic, same order) from
`original matlab/flyLIF.m` so the numerics are unchanged:

  action_potential(params)   -> the templated AP voltage trace (was inline in flyLIF.m)
  psc_kernel(params)         -> the post-synaptic current kernel
  build_input_current(...)   -> convolve upstream spike trains with the PSC kernel

Each takes a `Params` (see params.py) and returns a NumPy array, so they can be
computed, plotted and tuned independently of running the network.
"""
import numpy as np

from ._matlab import normpdf


def action_potential(params):
    """Templated action-potential trace AP (normpdf rise + sinusoidal fall).

    Identical to flyLIF.m lines 44-56.  `spikeThr` is read as a scalar, matching
    both flyLIF.m (scalar threshold) and flyLIF2.m (which uses spikeThr(1))."""
    spikeThr = params.spikeThr
    spikeMin = params.spikeMin
    spikeMax = params.spikeMax
    apDuration = params.apDuration

    apRiseTime = round((apDuration * 10) / 2)
    apRise = normpdf(np.linspace(-1, 0, apRiseTime + 1))           # -1:1/apRiseTime:0
    apRise = (apRise - apRise.min()) / (apRise.max() - apRise.min())
    apRise = apRise * (spikeMax - spikeThr) + spikeThr
    apFallTime = round((apDuration * 9) / 2)
    apFall = np.sin(np.linspace(np.pi / 2, 3 * np.pi / 2, apFallTime + 1))  # pi/2:pi/apFallTime:3pi/2
    apFall = (apFall - apFall.min()) / (apFall.max() - apFall.min())
    apFall = apFall * (spikeMax - spikeMin) + spikeMin - 0.0001
    AP = np.concatenate([apRise, apFall])
    AP = AP[1:]                                                    # AP(1)=[]
    AP = np.append(AP, AP[-1] + 0.0001)
    AP = np.append(AP, AP[-1] + 0.0001)
    return AP


def psc_kernel(params):
    """Post-synaptic current kernel PSC (sin rise + 2^(-t/fall) decay).

    Identical to flyLIF.m lines 58-64.  Magnitude is normalised to counteract
    changes in duration/time-constants, then scaled to `pscMag`."""
    dt = params.dt
    pscRiseT = params.pscRiseT
    pscFallT = params.pscFallT
    pscMag = params.pscMag

    pscRise = np.sin(np.linspace(-np.pi / 2, np.pi / 2, int(round(pscRiseT / dt))))
    pscRise = (pscRise - pscRise.min()) / (pscRise.max() - pscRise.min())
    k = np.arange(0, int(7 * pscFallT / dt) + 1)
    pscFall = 2.0 ** (-(k) * dt / pscFallT)
    pscFall = (pscFall - pscFall.min()) / (pscFall.max() - pscFall.min())
    PSC = np.concatenate([pscRise, pscFall])
    PSC = PSC * 23.6305 / PSC.sum()        # normalise magnitude vs duration/time-const
    PSC = PSC * pscMag / PSC.max()
    return PSC


def input_weights(params, numInputs):
    """Per-input external weights: a scalar `pscWeights` broadcasts to all inputs,
    otherwise it is used as-is (one weight per input).  Matches flyLIF.m lines 35-39."""
    w = np.atleast_1d(params.pscWeights)
    return np.zeros(numInputs) + w if w.size == 1 else w


def build_input_current(params, PSC, inputs, inputPSCs, numNeurons, N):
    """External input-current matrix `Iin` (N+tBuff, numNeurons): convolve each
    upstream spike train with the PSC kernel onto its target neuron column.

    Identical to flyLIF.m lines 68-84.  `inputPSCs[:, i]` is a binary spike train
    (1 at spike timesteps); a non-binary column is treated as explicit spike
    indices, matching the MATLAB branch."""
    inputs = np.asarray(inputs, int)
    numInputs = len(inputs)
    inputPSCs = np.asarray(inputPSCs)
    weights = input_weights(params, numInputs)
    tBuff = len(PSC)

    Iin = np.zeros((N + tBuff, numNeurons))
    for i in range(numInputs):
        col = inputPSCs[:, i]
        spk = np.where(col == 1)[0] if col.min() == 0 else col.astype(int)
        for j0 in spk:
            Iin[j0:j0 + tBuff, inputs[i]] += PSC * weights[i]
    return Iin
