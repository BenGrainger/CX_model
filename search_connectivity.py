#!/usr/bin/env python
"""
search_connectivity — find a connectivity realization that produces a working bump,
the way Kakaria & de Bivort (2017) did.

Their model draws random per-class synapse weights (`PBcon`) and runs the network;
only ~1.5% of random configurations yield correct bump dynamics, so the figures use
*selected* working realizations.  This script reproduces that: it repeatedly draws a
fresh weighted matrix from the shipped label matrix (`PBaBlank`) via the reconstructed
`PBcon`, runs the spiking model with the rotating-bar + competing-bars protocol, scores
the result with `bump_quality`, and saves every realization that passes (plus the best
overall).  Each trial is seeded by its index, so the whole search is reproducible and
resumable, and trials are independent so it parallelises across cores.

Run on the HPC, e.g.:

    python -m cx_model.search_connectivity --iters 5000 --workers 32 --out runs/search1
    # or directly:
    python cx_model/search_connectivity.py --iters 5000 --workers 32 --out runs/search1

Outputs (in --out):
    working_<idx>_score<score>.npz   one per passing realization (Con + seed + metrics)
    best_<idx>_score<score>.npz      the single best realization seen (even if it failed)
    scores.csv                       every trial's metrics (for offline analysis)

Load a saved matrix later:
    d = np.load("runs/search1/working_1234_score0.41.npz")
    Con = d["Con"];  out = cx_model.PBexperiment(Con, lifMode=0, SweepBarBool=1, TwinBarBool=1)
"""
import argparse
import csv
import os
import sys
import pathlib

import numpy as np

# allow `python cx_model/search_connectivity.py` as well as `-m cx_model.search_connectivity`
if __package__ in (None, ""):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import cx_model as cx
from cx_model.PBcon import PBcon
from cx_model.bump import bump_quality

# ── per-worker globals (set by the pool initializer; avoids re-loading per trial) ──
_LABELS = None
_CFG = None


def _init_worker(labels, cfg):
    global _LABELS, _CFG
    _LABELS = labels
    _CFG = cfg


def run_trial(idx):
    """Draw realization `idx`, run it, score it.  Returns (idx, seed, metrics, Con-or-None)."""
    cfg = _CFG
    seed = cfg["base_seed"] + idx
    rng = np.random.default_rng(seed)

    Con = PBcon(_LABELS, pscWeights=cfg["pscWeights"], rng=rng)
    out = cx.PBexperiment(Con, lifMode=0, SweepBarBool=1, TwinBarBool=1,
                          seed=seed, time=cfg["time"], pscWeights=cfg["pscWeights"])
    m = bump_quality(out, rmin=cfg["rmin"], travel_min=cfg["travel_min"],
                     sat_max=cfg["sat_max"])
    m["seed"] = seed
    return idx, seed, m, (Con if m["passed"] else None)


def _save(outdir, prefix, idx, score, Con, metrics, labels):
    path = os.path.join(outdir, f"{prefix}_{idx}_score{score:.3f}.npz")
    np.savez(path, Con=Con, labels=labels, idx=idx, **{k: metrics[k] for k in metrics})
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iters", type=int, default=2000, help="number of random realizations to try")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                    help="parallel worker processes")
    ap.add_argument("--out", default="runs/search", help="output directory")
    ap.add_argument("--base-seed", type=int, default=0, help="seed offset (resume with a new value)")
    ap.add_argument("--max-hits", type=int, default=0,
                    help="stop after this many passing realizations (0 = run all iters)")
    ap.add_argument("--time", type=float, default=4.0,
                    help="sim seconds (>=3.25 needed for the competing-bars window)")
    ap.add_argument("--pscWeights", type=float, default=20.0, help="nominal class weight / external drive")
    ap.add_argument("--rmin", type=float, default=0.35, help="min bump vector strength (sharpness)")
    ap.add_argument("--travel-min", type=float, default=float(np.pi),
                    help="min bump heading travel during sweep (radians)")
    ap.add_argument("--sat-max", type=float, default=0.6, help="max saturation fraction")
    args = ap.parse_args(argv)

    if args.time < 3.25:
        ap.error("--time must be >= 3.25 s so the competing-bars window (2.25-3.0 s) fits")

    os.makedirs(args.out, exist_ok=True)
    PBa, PBaBlank = cx.load_connectivity()
    labels = np.asarray(PBaBlank)

    cfg = dict(base_seed=args.base_seed, time=args.time, pscWeights=args.pscWeights,
               rmin=args.rmin, travel_min=args.travel_min, sat_max=args.sat_max)

    print(f"[search] {args.iters} realizations, {args.workers} workers, time={args.time}s, "
          f"out={args.out}", flush=True)

    scores_path = os.path.join(args.out, "scores.csv")
    fieldnames = ["idx", "seed", "score", "passed", "bump_sweep", "bump_compete",
                  "track_travel", "saturation"]

    best = None          # (score, idx, Con, metrics)
    hits = 0

    def handle(result):
        nonlocal best, hits
        idx, seed, m, Con = result
        if best is None or m["score"] > best[0]:
            best = (m["score"], idx, Con, m)        # Con is None unless it passed
        if Con is not None:
            hits += 1
            p = _save(args.out, "working", idx, m["score"], Con, m, labels)
            print(f"[hit {hits}] idx={idx} score={m['score']:.3f} "
                  f"sweep={m['bump_sweep']:.2f} compete={m['bump_compete']:.2f} "
                  f"travel={m['track_travel']:.2f} -> {p}", flush=True)
        return [idx, seed, m["score"], m["passed"], m["bump_sweep"],
                m["bump_compete"], m["track_travel"], m["saturation"]]

    with open(scores_path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(fieldnames)

        if args.workers == 1:
            _init_worker(labels, cfg)
            for idx in range(args.iters):
                row = handle(run_trial(idx))
                writer.writerow(row)
                if idx % 25 == 0:
                    fh.flush()
                    print(f"[progress] {idx}/{args.iters}  best={best[0]:.3f}  hits={hits}", flush=True)
                if args.max_hits and hits >= args.max_hits:
                    break
        else:
            import multiprocessing as mp
            with mp.Pool(args.workers, initializer=_init_worker, initargs=(labels, cfg)) as pool:
                for n, result in enumerate(pool.imap_unordered(run_trial, range(args.iters))):
                    writer.writerow(handle(result))
                    if n % 25 == 0:
                        fh.flush()
                        print(f"[progress] {n}/{args.iters}  best={best[0]:.3f}  hits={hits}", flush=True)
                    if args.max_hits and hits >= args.max_hits:
                        pool.terminate()
                        break

    # always save the single best realization we saw, re-deriving its Con if it failed
    if best is not None:
        score, idx, Con, m = best
        if Con is None:                              # best didn't pass — regenerate its matrix
            Con = PBcon(labels, pscWeights=args.pscWeights,
                        rng=np.random.default_rng(args.base_seed + idx))
        _save(args.out, "best", idx, score, Con, m, labels)
        print(f"[done] {args.iters} tried, {hits} passed; best score={score:.3f} (idx={idx})", flush=True)
    else:
        print("[done] no trials completed", flush=True)


if __name__ == "__main__":
    main()
