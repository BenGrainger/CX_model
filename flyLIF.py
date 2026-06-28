"""
flyLIF — spiking leaky integrate-and-fire network (Kakaria & de Bivort 2017).

Thin wrapper kept for the original name/signature; the work lives in
`simulate_lif` (lif.py), with the AP/PSC kernels in templates.py.  `params` may be
a `Params` dataclass or the old MATLAB-style dict — both are accepted.
"""
from .lif import simulate_lif


def flyLIF(params, connect, inputs, inputPSCs):
    return simulate_lif(params, connect, inputs, inputPSCs)
