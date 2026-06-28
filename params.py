"""
params — the tunable parameter set for the PB ring-attractor model
(Kakaria & de Bivort 2017).

`Params` is a plain dataclass: one flat record mirroring the MATLAB `params`
struct, with every value defaulting to the original `.m` defaults.  It is built
for interactive use in a notebook —

    >>> p = Params()                 # all original defaults
    >>> p.pscMag                     # interrogate a single value
    5e-09
    >>> p.pscMag = 20e-9             # tune in place and re-run
    >>> print(p.describe())          # grouped, unit-annotated dump

Because the rest of the port (and the original MATLAB) reads parameters as a
struct/dict (`P["dt"]`, `P["N"]`, ...), `Params` is also *dict-compatible*:
`p["dt"]`, `p.get("N")`, `"Cmem" in p` all work, so it is a drop-in for the
`out["P"]` dictionary the model returns.

Nothing here changes the numerics — these are exactly the `.m` defaults; the
dataclass only makes them printable and tunable.
"""
from dataclasses import dataclass, field, fields, replace
from typing import Optional


@dataclass
class Params:
    # ── timing ──────────────────────────────────────────────────────────────
    time: float = 0.5          # s   total simulated time (flyLIF.m default; experiments set 4)
    dt: float = 1e-4           # s   integration step (Euler)
    N: Optional[int] = None    #     number of steps; None → round(time/dt)

    # ── neuron (LIF) ────────────────────────────────────────────────────────
    V0: float = -52e-3         # V   resting potential
    spikeMin: float = -72e-3   # V   AP undershoot floor
    spikeThr: float = -45e-3   # V   firing threshold
    spikeMax: float = 20e-3    # V   AP peak (purely cosmetic in the original)
    Cmem: float = 2e-8         # F   membrane capacitance
    Rmem: float = 1e6          # Ohm membrane resistance
    apDuration: float = 2      # ms  action-potential template duration

    # ── synapse (current-based PSC) ─────────────────────────────────────────
    pscRiseT: float = 0.002    # s   PSC rise time constant (2 ms)
    pscFallT: float = 0.005    # s   PSC fall (half-life) time constant (5 ms)
    pscMag: float = 5e-9       # A   PSC peak amplitude (5 nA)
    pscWeights: float = 1      #     external-input weight(s): scalar, or per-input vector

    # ── experiment bookkeeping (free-form; set by PBexperiment) ─────────────
    inputDetails: dict = field(default_factory=dict)

    # -- derived -------------------------------------------------------------
    @property
    def n_steps(self) -> int:
        """Number of timesteps actually integrated (MATLAB `N`)."""
        return int(self.N) if self.N is not None else int(round(self.time / self.dt))

    def resolved(self) -> "Params":
        """A copy with `N` filled in from time/dt — used for the returned snapshot
        so that `out["P"]["N"]` is the concrete integer, matching the MATLAB output."""
        return replace(self, N=self.n_steps)

    # -- construction --------------------------------------------------------
    @classmethod
    def from_mapping(cls, m) -> "Params":
        """Build from a dict / struct-like, or pass a `Params` through unchanged.

        Only recognised keys are applied; everything else falls back to the
        original defaults.  This is the bridge for the old dict-based call sites
        (e.g. `flyLIF({"dt": 1e-4, "pscWeights": 20}, ...)`)."""
        if isinstance(m, cls):
            return m
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in dict(m).items() if k in known})

    # -- dict compatibility (so a Params is a drop-in for the P-dict) --------
    def __getitem__(self, key):
        if key == "N":                      # callers expect the resolved integer
            return self.n_steps
        return getattr(self, key)

    def __setitem__(self, key, value):
        setattr(self, key, value)

    def get(self, key, default=None):
        return self[key] if key in self else default

    def __contains__(self, key) -> bool:
        return key == "N" or key in {f.name for f in fields(type(self))}

    def keys(self):
        return [f.name for f in fields(type(self))]

    def to_dict(self) -> dict:
        return {k: self[k] for k in self.keys()}

    # -- pretty interrogation ------------------------------------------------
    def describe(self) -> str:
        """Grouped, unit-annotated dump for notebook inspection."""
        groups = {
            "timing":  [("time", "s"), ("dt", "s"), ("N", "steps")],
            "neuron":  [("V0", "V"), ("spikeMin", "V"), ("spikeThr", "V"),
                        ("spikeMax", "V"), ("Cmem", "F"), ("Rmem", "Ohm"),
                        ("apDuration", "ms")],
            "synapse": [("pscRiseT", "s"), ("pscFallT", "s"), ("pscMag", "A"),
                        ("pscWeights", "")],
        }
        lines = ["Params:"]
        for group, items in groups.items():
            lines.append(f"  [{group}]")
            for name, unit in items:
                val = self[name]
                lines.append(f"    {name:<12} = {val!r:<14} {unit}")
        if self.inputDetails:
            lines.append(f"  [inputDetails] {self.inputDetails}")
        return "\n".join(lines)
