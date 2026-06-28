"""
flyLIF2 — flyLIF plus a constant per-neuron injected current (the TRP /
thermogenetic-style perturbation), Kakaria & de Bivort 2017.

Thin wrapper: identical to flyLIF except `TRPCurrent` (given in nA) is scaled to
amps and passed to `simulate_lif` as the injected current.  The per-neuron
threshold vector of the original is handled inside `simulate_lif` (it is
numerically identical to the scalar threshold).
"""
import numpy as np

from .lif import simulate_lif


def flyLIF2(params, connect, inputs, inputPSCs, TRPCurrent):
    injected = np.asarray(TRPCurrent, float) * 1e-9             # nA → A
    return simulate_lif(params, connect, inputs, inputPSCs, injected_current=injected)
