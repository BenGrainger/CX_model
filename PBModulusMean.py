"""
PBModulusMean — faithful port of original matlab/PBModulusMean.m.

Circular bump-centroid readout: for each frame, tile the activity 5× to handle the
ring wrap, find the peak, take a window of `nDims` centred on it, and compute the
position-weighted centroid, offset back by the window's start label.  (The final
`+8` is literal in the original and assumes nDims = 8.)
"""
import numpy as np


def PBModulusMean(data):
    data = np.asarray(data, float)
    nFrames, nDims = data.shape
    out = np.zeros(nFrames)
    labels = np.arange(1, nDims + 1)           # the (1:nDims) row in MATLAB
    half = int(np.ceil(nDims / 2))
    pos = np.arange(1, nDims + 1)

    for i in range(nFrames):
        d0 = np.tile(data[i, :], 5)            # repmat(...,1,5)
        l0 = np.tile(labels, 5)
        whichs = np.where(d0 == d0.max())[0]   # find(== max)  (0-based)
        which0 = whichs[int(np.ceil(len(whichs) / 2)) - 1]      # middle argmax
        start0 = which0 - half                 # which − ceil(nDims/2)  (0-based)
        win = slice(start0, start0 + nDims)
        wd, wl = d0[win], l0[win]
        centroid = np.sum(wd * pos) / np.sum(wd)
        out[i] = centroid + wl[0] - 1

    out = np.mod(out, nDims)
    out[out < 0.5] += 8
    return out
