"""
PBconTweak — faithful port of original matlab/PBconTweak.m.

Perturb a weight matrix `con` relative to its class-label matrix `baseCon`:
  'classNoise' : params=(whichClass, ci)      — Gaussian noise on one synapse class
  'noise'      : params=(interClassNoise, intraClassNoise) — per-class offset + noise
  'shift'      : params=shift vector (len = #classes) — scale each class by (1+shift)

Random draws use a fresh generator, so noise modes are not bit-identical to a given
MATLAB run (they are stochastic there too).  In MATLAB the masked assignment is
column-major; here it is row-major, which only reorders random draws — irrelevant
statistically and exact for 'shift'.
"""
import numpy as np


def PBconTweak(con, baseCon, mode, params, rng=None):
    rng = np.random.default_rng() if rng is None else rng
    con = np.asarray(con, float)
    baseCon = np.asarray(baseCon)
    classes = np.unique(baseCon[baseCon != 0])
    numTypes = len(classes)
    conTemp = con.copy()

    if mode == "classNoise":
        whichClass, ci = params[0], params[1]
        mask = baseCon == whichClass
        classMean = con[mask].mean()
        conTemp[mask] = classMean + ci * classMean * rng.standard_normal(int(mask.sum()))

    elif mode == "noise":
        interClassNoise, intraClassNoise = params[0], params[1]
        for cls in classes:
            mask = baseCon == cls
            ci = con[mask].mean()
            classOffset = ci * interClassNoise * rng.standard_normal()
            conTemp[mask] = ci + classOffset + rng.standard_normal(int(mask.sum())) * intraClassNoise * ci

    elif mode == "shift":
        if len(params) != numTypes:
            raise ValueError("length of shift vector does not match number of synapse types.")
        for i, cls in enumerate(classes):
            mask = baseCon == cls
            conTemp[mask] = conTemp[mask] * (1 + params[i])

    return conTemp
