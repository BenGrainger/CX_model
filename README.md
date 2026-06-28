# cx_model

A **faithful Python port of the original MATLAB code** for

> Kakaria & de Bivort (2017), *Ring Attractor Dynamics Emerge from a Spiking Model of
> the Entire Protocerebral Bridge*, **Front. Behav. Neurosci. 11:8**.

The authors' MATLAB is in [`original matlab/`](original%20matlab/). Each Python module
ports one `.m` file as directly as possible (same parameters, same update rule).
This is a port, **not** a reinterpretation — the earlier from-the-Methods
reconstruction was deleted.

## File map

The model is split into small composable modules; the original MATLAB function
names are kept as thin wrappers so old call sites still work.

| Python | MATLAB | what it is |
|---|---|---|
| `params.py` | (`params` struct) | `Params` dataclass — tunable, printable, dict-compatible parameter set |
| `templates.py` | (inline in `flyLIF.m`) | pure kernels: `action_potential`, `psc_kernel`, `build_input_current` |
| `lif.py` | (core of `flyLIF.m`/`flyLIF2.m`) | `simulate_lif` — the single spiking integrator |
| `flyLIF.py` | `flyLIF.m` | spiking LIF network — wrapper over `simulate_lif` |
| `flyLIF2.py` | `flyLIF2.m` | `flyLIF` + per-neuron injected current (TRP) — wrapper over `simulate_lif` |
| `flyLI.py` | `flyLI.m` | non-spiking leaky-integrator variant (builds its own stimulus) |
| `stimulus.py` | (stimulus block of `PBexperiment.m`) | composable `*Bool` stimulus builders + `poisson_sample` |
| `PBexperiment.py` | `PBexperiment.m` | orchestrator: stimulus → run → Gaussian-blurred bump image (`blur_spikes`) |
| `PBcon.py` | `PBcon.m` (**missing from release** — reconstructed) | random per-class weight generator |
| `bump.py` | — | `bump_quality`: quantitative ring-attractor score (sharpness / tracking / winner-take-all) |
| `search_connectivity.py` | — | HPC search: draw random weights until a working bump is found |
| `PBModulusMean.py` | `PBModulusMean.m` | circular bump-centroid readout |
| `PBconTweak.py` | `PBconTweak.m` | connectivity perturbation (noise / shift) |
| `PBMultiPanelPlot.py` | `PBMultiPanelPlot.m` | the multi-panel figure |
| `connectivity.py` | (`PBconnectivity.mat`) | load `PBa` (weights) and `PBaBlank` (labels) |

### Modularity notes
- **One integrator.** `flyLIF` and `flyLIF2` are now thin wrappers over
  `simulate_lif(params, connect, inputs, inputPSCs, injected_current=None)`. With
  `injected_current=None` the injected term is exactly zero (so it reproduces
  `flyLIF` bit-for-bit); pass a current vector for `flyLIF2`. The per-neuron
  threshold vector is handled inside and is numerically identical to the scalar.
- **Pure kernels.** The AP and PSC templates are `templates.action_potential(p)` /
  `templates.psc_kernel(p)` — compute, plot or tune them without running the net.
- **Composable stimuli.** Each `*Bool` switch is a function in `stimulus.py`;
  `build_stimulus(params, **flags)` applies the selected ones in the original order.
- **Tunable params.** `Params` is a dataclass: mutate fields in place
  (`p.pscMag = 20e-9`), `print(p.describe())`, and it doubles as the `out["P"]`
  dict (`out["P"]["dt"]` and `out["P"].dt` both work).

## Finding a working bump (the way the authors did)

The shipped `PBa` is one excitation-dominant realization that does **not** bump.
The figures came from *selected* random realizations of `PBcon` (the authors report
only ~1.5% of random configs work), and `PBcon.m` wasn't released — so we reconstruct
it and search:

```python
import numpy as np, cx_model as cx
PBa, PBaBlank = cx.load_connectivity()
Con = cx.PBcon(PBaBlank, pscWeights=20, rng=np.random.default_rng(0))  # one random draw
out = cx.PBexperiment(Con, lifMode=0, SweepBarBool=1, TwinBarBool=1, seed=0)
print(cx.bump_quality(out))     # score + passed + sharpness/tracking/winner-take-all
```

To search over many draws on the HPC (parallel, reproducible, checkpointed):

```bash
python -m cx_model.search_connectivity --iters 5000 --workers 32 --out runs/search1
# saves working_<idx>_score*.npz for every pass, best_*.npz, and scores.csv
```

`bump_quality` thresholds (`rmin`, `travel_min`, `sat_max`) are CLI flags; the search
always keeps the best by score even if nothing passes, so strict thresholds never hide
good candidates. One trial ≈ 4 s, so ~5 min finds passes across 32 cores.

## Run it

```python
import cx_model as cx

PBa, PBaBlank = cx.load_connectivity()        # 60×60 weight matrix + label matrix

# spiking model with the twin-bar (competing-heading) stimulus:
out  = cx.PBexperiment(PBa, visBool=0, lifMode=0, TwinBarBool=1)
head = cx.PBModulusMean(out["blurredImage"][:, 32:40])   # E-PG bump → heading

# or call a model directly:
out  = cx.flyLI({"dt": 1e-4}, PBa)            # graded variant (default time = 4 s)
```

`lifMode`: `0`→`flyLIF` (spiking), `1`→`flyLIF2` (+TRP current), `2`→`flyLI` (graded).
Stimulus switches default to 0 exactly as in `PBexperiment.m`; pass e.g.
`TwinBarBool=1`, `SweepBarBool=1`, `FatStripeBool=1` to enable one.

## Port notes (important when comparing to the MATLAB)

- **`PBcon.m` was not included** with the MATLAB. It turns the integer label matrix
  (`PBaBlank`) into weights by drawing per-class random means. It isn't needed to run
  the model — pass the real-valued `PBa` directly (`PBexperiment` uses it as `Con`).
  The integer-label path raises a clear error.
- **Indexing.** MATLAB is 1-indexed/column-major. Ports use 0-indexed neuron columns;
  the input-neuron list `[33:40 43:50]` (1-based) becomes `[32:40, 42:50]`.
- **Vectorisation.** The per-neuron inner loops in `flyLIF`/`flyLIF2`/`flyLI` are
  vectorised over neurons. This is mathematically identical (each neuron reads only
  `t-1` quantities); the timestep loop, templates and update rule are line-for-line.
- **Randomness.** Poisson inputs and `PBconTweak` noise use NumPy RNG, so a run is not
  bit-identical to a specific MATLAB run (it's stochastic in the original too).
- **`flyLI`** ignores external stimulus and builds its own (sweep + competing bar),
  hardcoded to the 2.25–3.25 s window — so run it with `time ≥ ~3.25 s` (default 4 s).
- **Blur.** `PBexperiment`'s spike blur uses `scipy.ndimage.gaussian_filter1d`
  (σ = blurWidth/5) to mirror MATLAB's `fspecial('gaussian',[1,blurWidth])`.

## Data files in `original matlab/`
- `PBconnectivity.mat` — `PBa` (weights) + `PBaBlank` (labels). **Required.**
- `PBbumpHistogram.mat` — 181 MB of precomputed results; not needed to run the model.
