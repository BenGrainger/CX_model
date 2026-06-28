"""Load the original connectivity matrices shipped with the MATLAB code
(`original matlab/PBconnectivity.mat`).

  PBa       (60, 60) float64 — the ready-to-use WEIGHT matrix (connect[pre, post]),
                               with the per-class random means already baked in.
                               This is what PBexperiment uses directly as `Con`
                               (because it is non-integer).
  PBaBlank  (60, 60) uint8   — the integer CLASS-LABEL matrix (synapse types 1..18),
                               i.e. `baseCon` for PBconTweak.

NOTE: `PBcon.m` (turns the label matrix + class means into weights) was NOT included
in the MATLAB folder.  It is not needed to run the model — pass `PBa` straight into
PBexperiment / flyLIF — but the integer-label → weights path cannot be reproduced
without it.
"""
import os

import numpy as np
import scipy.io as sio

_MAT = os.path.join(os.path.dirname(__file__), "original matlab", "PBconnectivity.mat")


def load_connectivity(path=_MAT):
    """Return (PBa, PBaBlank): the weight matrix and the integer label matrix."""
    m = sio.loadmat(path)
    return np.asarray(m["PBa"], float), np.asarray(m["PBaBlank"])
