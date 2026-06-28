"""
lif — the spiking integrate-and-fire core, shared by flyLIF and flyLIF2.

`simulate_lif` is the single integrator.  flyLIF.m and flyLIF2.m differ in only
two ways, both handled here as optional arguments:

  * flyLIF2 adds a constant per-neuron injected current (`injected_current`),
  * flyLIF2 carries a per-neuron threshold vector (numerically identical to the
    scalar threshold, since every entry equals `params.spikeThr`).

With `injected_current=None` the injected term is exactly zero, so this reproduces
flyLIF bit-for-bit; pass a current vector to reproduce flyLIF2.  The per-neuron
MATLAB loop is vectorised over neurons (each neuron reads only t-1 quantities, so
this is mathematically identical); the timestep loop and update rule follow
flyLIF.m / flyLIF2.m line-for-line.
"""
import numpy as np
from dataclasses import replace

from .params import Params
from .templates import action_potential, psc_kernel, build_input_current


def simulate_lif(params, connect, inputs, inputPSCs, injected_current=None):
    """Run the spiking LIF network.

    params            : Params (or dict / struct-like — coerced via Params.from_mapping)
    connect           : (numNeurons, numNeurons) weight matrix  connect[pre, post]
    inputs            : 0-indexed columns of the neurons receiving external input
    inputPSCs         : (N, numInputs) binary array, 1 at upstream-spike timesteps
    injected_current  : optional (numNeurons,) constant current in AMPS (flyLIF2's TRP)

    Returns the same dict the MATLAB code does: Iin, V, I, inputPSCs, APMask,
    connect, P (a resolved Params).
    """
    params = Params.from_mapping(params)
    connect = np.asarray(connect, float)
    numNeurons = connect.shape[0]
    inputs = np.asarray(inputs, int)
    numInputs = len(inputs)
    inputPSCs = np.asarray(inputPSCs)
    if numInputs != inputPSCs.shape[1]:
        raise ValueError("input current count mismatch")

    N = params.n_steps
    Cmem = params.Cmem
    Rmem = params.Rmem
    V0 = params.V0
    spikeThr = np.zeros(numNeurons) + params.spikeThr      # per-neuron threshold vector
    injected = (np.zeros(numNeurons) if injected_current is None
                else np.asarray(injected_current, float))

    AP = action_potential(params)
    apLength = len(AP)
    PSC = psc_kernel(params)
    tBuff = len(PSC)

    Iin = build_input_current(params, PSC, inputs, inputPSCs, numNeurons, N)

    # ── integrate ───────────────────────────────────────────────────────────
    V = np.zeros((N + tBuff, numNeurons)) + V0
    I = np.zeros((N + tBuff, numNeurons))
    APMask = np.zeros((N + tBuff, numNeurons))

    for t in range(1, N):                                  # MATLAB t = 2:N
        active = APMask[t] == 0
        crossed = active & (V[t - 1] > spikeThr)
        if crossed.any():                                  # spike: template AP + emit PSC
            idx = np.where(crossed)[0]
            V[t - 1, idx] = spikeThr[idx]
            ap_end = min(t + apLength, N + tBuff)
            V[t:ap_end, idx] = AP[:ap_end - t, None]
            APMask[t:ap_end, idx] = 1
            psc_end = min(t + tBuff, N + tBuff)
            I[t:psc_end, idx] += PSC[:psc_end - t, None]
        integ = active & ~crossed                          # otherwise integrate
        if integ.any():
            currentTemp = Iin[t - 1, integ] + (I[t - 1] @ connect)[integ] + injected[integ]
            dV = (1.0 / Cmem) * ((V0 - V[t - 1, integ]) / Rmem + currentTemp)
            V[t, integ] = V[t - 1, integ] + dV * params.dt

    return {"Iin": Iin, "V": V, "I": I, "inputPSCs": inputPSCs,
            "APMask": APMask, "connect": connect, "P": params.resolved()}
