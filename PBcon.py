"""
PBcon — the random weight generator that was MISSING from the authors' release.

`PBexperiment.m` builds its connectivity by drawing per-class random weights from
the integer label matrix, then calling `PBcon`:

    classMeans = randn(numLabels,1)*pscWeights/3 + pscWeights;   % |mean| ~ N(pscWeights, pscWeights/3)
    classMeans = classMeans.*signVector + abs(signVector)*1.5;   % apply E/I sign + 1.5 offset
    classStds  = rand(numLabels,1).*classMeans/100;              % ~1% per-synapse jitter
    Con = PBcon(connect=labels, means=classMeans, stds=classStds);

`PBcon.m` itself was not shipped, but its job is unambiguous: replace each class
label `c` in the label matrix with `classMeans[c] + N(0, classStds[c])` per synapse.
This module reconstructs exactly that, so we can regenerate weights "the way they
did" — a fresh random realization per `rng` draw — and search for one that bumps.

Note on signs: the original `signVector` is length 18 (with two *random* sign
classes R1/R2) because that model had 18 synapse classes of partly-unknown sign.
The shipped `PBaBlank` has only 8 classes whose signs we can read straight off the
shipped `PBa` (labels 1–5 excitatory, 6–8 inhibitory = the Δ7/Pintr synapses), so
the 8-class default uses those known, fixed signs and the randomness lives in the
magnitudes — which is the dimension the authors' sensitivity analysis explored.
"""
import numpy as np

# Known signs of the 8 shipped synapse classes (read off PBa):
#   1-5  excitatory projections   (E-PG/P-EN/P-EG)
#   6    Δ7 (Pintr) -> P-EN        inhibitory
#   7    Δ7 (Pintr) -> P-EG        inhibitory
#   8    Δ7 (Pintr) -> Δ7          inhibitory (self)
SIGN_VECTOR_8 = np.array([1, 1, 1, 1, 1, -1, -1, -1], float)

# The original 18-class sign vector (R1/R2 are random ±1 per run) — kept for
# reference / the full model; not used by the shipped 8-class matrix.
def sign_vector_18(rng):
    R1 = (rng.random() > 0.5) * 2 - 1
    R2 = (rng.random() > 0.5) * 2 - 1
    return np.array([1, 1, 1, 1, 1, -1, -1, -1, R1, R1, R1, R2, R2, R2, 1, 1, -1, -1], float)


def PBcon(labels, pscWeights=20, signVector=None, rng=None):
    """Generate a real-valued weight matrix from an integer class-label matrix.

    labels      : (N, N) integer matrix; 0 = no synapse, c = synapse class c
    pscWeights  : nominal class weight magnitude (the original default is 20)
    signVector  : per-class E/I sign (length = #classes). Defaults to the known
                  8-class signs; pass `sign_vector_18(rng)` for the full model.
    rng         : np.random.Generator (pass a seeded one for reproducible draws)

    Returns the weight matrix `Con` with `Con[pre, post]` = signed class mean +
    ~1% per-synapse Gaussian jitter, exactly as PBexperiment.m / PBcon.m build it.
    """
    labels = np.asarray(labels)
    rng = np.random.default_rng() if rng is None else rng
    numLabels = int(labels.max())

    if signVector is None:
        if numLabels == 8:
            signVector = SIGN_VECTOR_8
        else:
            raise ValueError(
                f"no default signVector for {numLabels} classes; pass one explicitly "
                "(e.g. cx_model.PBcon.sign_vector_18(rng) for the full model).")
    signVector = np.asarray(signVector, float)
    if signVector.size != numLabels:
        raise ValueError(f"signVector length {signVector.size} != #classes {numLabels}")

    classMeans = rng.standard_normal(numLabels) * pscWeights / 3 + pscWeights
    classMeans = classMeans * signVector + np.abs(signVector) * 1.5
    classStds = rng.random(numLabels) * classMeans / 100

    Con = np.zeros(labels.shape, float)
    for c in range(1, numLabels + 1):
        mask = labels == c
        n = int(mask.sum())
        if n:
            Con[mask] = classMeans[c - 1] + rng.standard_normal(n) * classStds[c - 1]
    return Con
