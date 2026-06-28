"""
cx_model — a modular Python port of the MATLAB code for

  Kakaria & de Bivort (2017), "Ring Attractor Dynamics Emerge from a Spiking Model of
  the Entire Protocerebral Bridge", Front. Behav. Neurosci. 11:8.

The numerics are a bit-faithful port of the authors' `.m` files (in `original
matlab/`); the structure is reorganised into small, composable, testable pieces:

  params        Params dataclass — tunable & printable parameter set
  templates     action_potential / psc_kernel / build_input_current (pure kernels)
  lif           simulate_lif — the single spiking integrator (flyLIF + flyLIF2)
  flyLIF        spiking LIF network                          (wrapper over simulate_lif)
  flyLIF2       same + per-neuron injected current (TRP)     (wrapper over simulate_lif)
  flyLI         non-spiking leaky-integrator variant
  stimulus      composable stimulus builders + poisson_sample
  PBexperiment  stimulus → run → blurred bump image (orchestrator)
  PBModulusMean circular bump-centroid readout
  PBconTweak    connectivity perturbation
  PBMultiPanelPlot  the multi-panel figure
  connectivity  load PBa / PBaBlank from PBconnectivity.mat

Quick start
-----------
    import cx_model as cx

    PBa, _ = cx.load_connectivity()
    out  = cx.PBexperiment(PBa, lifMode=0, TwinBarBool=1)        # spiking
    head = cx.PBModulusMean(out["blurredImage"][:, 32:40])       # E-PG bump → heading

Tuning in a notebook
--------------------
    p = cx.Params()                 # all original defaults
    print(p.describe())             # grouped, unit-annotated dump
    p.pscMag = 20e-9                # tune in place
    PSC = cx.psc_kernel(p)          # inspect a kernel without running the net

NOTE: `PBcon.m` (integer label-matrix → weights) was NOT shipped with the MATLAB,
so only the real-weight path (pass `PBa`) is reproducible.  See connectivity.py.
"""
from .params import Params
from .templates import (action_potential, psc_kernel, input_weights,
                        build_input_current)
from .lif import simulate_lif
from .flyLIF import flyLIF
from .flyLIF2 import flyLIF2
from .flyLI import flyLI
from .stimulus import build_stimulus, poisson_sample, StimGeometry, INPUT_LIST
from .PBexperiment import PBexperiment, blur_spikes
from .PBcon import PBcon
from .bump import bump_quality
from .PBModulusMean import PBModulusMean
from .PBconTweak import PBconTweak
from .PBMultiPanelPlot import PBMultiPanelPlot
from .connectivity import load_connectivity

__all__ = [
    # config
    "Params",
    # kernels / core
    "action_potential", "psc_kernel", "input_weights", "build_input_current",
    "simulate_lif",
    # models
    "flyLIF", "flyLIF2", "flyLI",
    # stimulus
    "build_stimulus", "poisson_sample", "StimGeometry", "INPUT_LIST",
    # experiment / readout / tools
    "PBexperiment", "blur_spikes", "PBcon", "bump_quality", "PBModulusMean",
    "PBconTweak", "PBMultiPanelPlot", "load_connectivity",
]
