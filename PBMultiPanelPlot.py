"""
PBMultiPanelPlot — port of original matlab/PBMultiPanelPlot.m.

Three panels: the input-spike raster (top), the connectivity matrix (left), and the
Gaussian-blurred bump image with the neuron-class divider lines (bottom).  The custom
`molaspass`/`blanding` colormaps are rebuilt from the original control points.
(`freezeColors` is unneeded in matplotlib — each axes has its own colormap.)
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


def _cmap_from_anchors(stops, colors, name):
    stops = (np.asarray(stops, float) - 1) / (256 - 1)
    return LinearSegmentedColormap.from_list(name, list(zip(stops, colors)), N=256)


_MOLASPASS = _cmap_from_anchors(
    [1, 31, 82, 133, 184, 256],
    [(0, 0, 0), (0, 0, .75), (.5, 0, .8), (1, .1, 0), (1, .9, 0), (1, 1, 1)], "molaspass")


def PBMultiPanelPlot(out):
    Con = np.asarray(out["connect"], float)
    blurredImage = np.asarray(out["blurredImage"])
    P = out["P"]
    N = P["N"]

    fig = plt.figure()

    # connectivity matrix (top-left)
    ax1 = fig.add_subplot(3, 3, 1)
    ax1.imshow(Con, cmap="RdBu_r", aspect="auto")
    ax1.set_xticks([]); ax1.set_yticks([]); ax1.set_title("connectivity")

    # blurred bump image (bottom 2 rows)
    ax2 = fig.add_subplot(3, 1, (2, 3))
    ax2.imshow(blurredImage.T, cmap=_MOLASPASS, aspect="auto")
    for b in [8.5, 16.5, 24.5, 32.5, 41.5, 50.5]:                # class boundaries
        ax2.plot([0, N], [b, b], "w-", lw=0.6)
    ax2.set_xlim([0, N]); ax2.set_ylabel("neuron")

    # input raster (top strip)
    ax3 = fig.add_subplot(3, 3, (2, 3))
    ipsc = np.asarray(out.get("inputPSCs", np.array([])))
    if ipsc.size:
        for i in range(ipsc.shape[1]):
            ts = np.where(ipsc[:, i] == 1)[0]
            ax3.scatter(ts, np.zeros_like(ts) - i, c="k", marker=".", s=2)
    ax3.set_xticks([]); ax3.set_yticks([]); ax3.set_title("input spikes")

    fig.tight_layout()
    return fig
