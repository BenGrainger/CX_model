"""Small shims for the MATLAB builtins the ported code relies on, so the ports read
like the originals.  Not part of the model — just MATLAB-compatibility helpers."""
import numpy as np


def normpdf(x, mu=0.0, sigma=1.0):
    """MATLAB normpdf(x): standard-normal pdf."""
    x = np.asarray(x, float)
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
