"""
stimulus — the PB input stimuli, as composable builders.

In the original PBexperiment.m the stimulus is one imperative block gated by a row
of `*Bool` switches.  Here each switch is its own small function that takes the
(timeSteps, 16) stimulus array and returns it modified, so stimuli can be built,
combined and inspected independently.  All index arithmetic is lifted verbatim
from PBexperiment.m (1-based MATLAB columns → 0-based here, e.g. [2 6 10 14] → [1 5 9 13]).

`build_stimulus` applies the selected builders in the original order and returns the
rate stimulus plus the (possibly zeroed) baseline rate; `poisson_sample` then turns
rates into the binary upstream spike trains the LIF network consumes.
"""
from dataclasses import dataclass
import numpy as np

# 1-based MATLAB inputList [33:40 43:50] → 0-based columns.
INPUT_LIST = np.r_[32:40, 42:50]

STIM_PHASE = 7
BASELINE_RATE = 5      # Hz
SWEEP_RATE = 120       # Hz


@dataclass
class StimGeometry:
    """Timing/geometry of the sweep stimulus, derived from dt and total time."""
    dt: float
    timeSteps: int
    pulseLength: int
    pulseShift: int
    experimentStartTime: int
    stimPhase: int
    sweep: np.ndarray          # the parabolic sweep envelope (SweepBarBool)
    stim2Range: np.ndarray     # the competing-stimulus window (2.25 s → 3 s)

    @classmethod
    def from_params(cls, params):
        dt = params.dt
        timeSteps = params.n_steps
        pulseLength = int(0.25 / dt)                 # s, keep at 0.25
        pulseShift = pulseLength // 2
        sweep = np.arange(1, pulseLength + 1)
        sweep = 1 - (sweep - pulseLength / 2) ** 2
        sweep = 1.5 * (sweep - sweep.min()) / (sweep.max() - sweep.min())
        experimentStartTime = int(0.5 / dt)
        stim2Range = np.arange(int(2.25 / dt) - 1, int(np.ceil(3 / dt)))
        return cls(dt, timeSteps, pulseLength, pulseShift, experimentStartTime,
                   STIM_PHASE, sweep, stim2Range)

    def window(self, i):
        """0-based timestep window for sweep pulse i (MATLAB i = 1..8)."""
        w0 = self.pulseShift * (i - 1) + self.experimentStartTime
        return np.arange(w0, w0 + self.pulseLength)


# ── individual stimulus builders (each returns the modified array) ───────────

def sweep_bar(stim, geo):
    """Parabolic-envelope bar sweeping across the 8 wedges (both PB halves)."""
    for i in range(1, 9):
        w = geo.window(i)
        c = (i + geo.stimPhase) % 8                  # mod(i+stimPhase,8)+1 → 0-based
        stim[w, c] = geo.sweep
        stim[w, c + 8] = geo.sweep
    return stim


def sweep_bar2(stim, geo):
    """Triangular-envelope sweep (interp1 over [0 0.5 1] → [0 1 0])."""
    Xq, Vq = [0, 0.5, 1], [0, 1, 0]
    for i in range(1, 9):
        w = geo.window(i)
        pos = (w - w[0]) / (w[-1] - w[0])
        VTemp = np.interp(pos, Xq, Vq)
        c = (i + geo.stimPhase) % 8
        stim[w, c] = VTemp
        stim[w, c + 8] = VTemp
    return stim


def bars_go_up(stim, geo):
    """Reverse the sweep direction (fliplr)."""
    return np.fliplr(stim)


def double_sweep(stim, geo):
    """Repeat the first second of stimulus over the second second."""
    s1A = stim[:int(1 / geo.dt), :]
    stim[int(1 / geo.dt):int(2 / geo.dt), :] = s1A
    return stim


def fat_stripe(stim, geo):
    """Wide competing stripe over columns [2:5 10:13] (1-based)."""
    stim[np.ix_(geo.stim2Range, [1, 2, 3, 4, 9, 10, 11, 12])] = 1
    return stim


def twin_bar(stim, geo):
    """Two competing bars over columns [2 6 10 14] (1-based)."""
    stim[np.ix_(geo.stim2Range, [1, 5, 9, 13])] = 1
    return stim


def flashing_bar(stim, geo):
    """Flashing competitor on columns [4 12] (1-based), 100-step on/off."""
    flashLength = 100
    flash = np.concatenate([np.zeros(flashLength), np.ones(flashLength)])
    reps = int(np.ceil(len(geo.stim2Range) / len(flash))) + 1
    flashes = np.tile(flash, reps)[:len(geo.stim2Range)]
    on = geo.stim2Range[flashes == 1]
    stim[np.ix_(on, [3, 11])] = 1
    return stim


def one_spike(stim, geo):
    """A single forced spike (inf rate) at timestep 1500, column 7 (1-based)."""
    stim[1500, 6] = np.inf
    return stim


# Registry: flag name (as in PBexperiment.m) → builder.  `one_spike` additionally
# zeroes the baseline rate, handled in build_stimulus.
BUILDERS = {
    "SweepBarBool": sweep_bar,
    "SweepBarBool2": sweep_bar2,
    "BarsGoUpBool": bars_go_up,
    "DoubleSweepBool": double_sweep,
    "FatStripeBool": fat_stripe,
    "TwinBarBool": twin_bar,
    "FlashingBarBool": flashing_bar,
    "OneSpikeBool": one_spike,
}

# Original application order (PBexperiment.m).
_ORDER = ["SweepBarBool", "SweepBarBool2", "BarsGoUpBool", "DoubleSweepBool",
          "FatStripeBool", "TwinBarBool", "FlashingBarBool", "OneSpikeBool"]


def build_stimulus(params, **flags):
    """Build the (timeSteps, 16) rate stimulus from the selected `*Bool` flags.

    Returns (stimulus, baselineRate).  `ExtraInputBool` errors exactly as in the
    original; unknown flags raise so typos surface immediately.
    """
    if flags.get("ExtraInputBool"):
        raise NotImplementedError(
            "ExtraInputBool path errors in the original ('check input dims').")
    unknown = set(flags) - set(BUILDERS) - {"ExtraInputBool"}
    if unknown:
        raise ValueError(f"unknown stimulus flag(s): {sorted(unknown)}")

    geo = StimGeometry.from_params(params)
    stim = np.zeros((geo.timeSteps, 16))
    baselineRate = BASELINE_RATE
    for name in _ORDER:
        if int(flags.get(name, 0)) == 1:
            stim = BUILDERS[name](stim, geo)
            if name == "OneSpikeBool":
                baselineRate = 0
    return stim, baselineRate


def poisson_sample(stim, baselineRate, dt, rng, sweepRate=SWEEP_RATE):
    """Turn the rate stimulus into binary upstream spikes (Poisson per timestep)."""
    prob = (stim * sweepRate + baselineRate) * dt
    return rng.random(stim.shape) < prob
