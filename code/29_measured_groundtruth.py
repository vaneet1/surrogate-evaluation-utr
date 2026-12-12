"""GOODHART_mrna, step 29 — Phase B (plan's 15): measured ground truth for a real
published campaign. The designed libraries (exported by 25) contain Sample et
al.'s own oracle-guided designs WITH measured ribosome load. This script:
 (1) inventories the published Optimus checkpoints in data/raw/repos and tries
     to load one (Keras/TF if importable; otherwise reports the blocker so the
     weight-port fallback can be built);
 (2) computes the model-free ground truth that needs no checkpoint: measured
     rl and ATG content per designed sub-library, incl. the target_* endpoints
     (the campaign's final designs) and step_* evolution libraries.
If a model loads, it also scores every designed sequence and reports, per
sub-library, mean predicted vs mean measured rl (the campaign's phantom gap in
wet-lab units). Tee: python3 code/29_measured_groundtruth.py
> results/run29.log 2>&1"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC, RES, RAW = ROOT / "data/processed", ROOT / "results", ROOT / "data/raw"

def main():
    print("===== checkpoint inventory =====", flush=True)
    repo = RAW / "repos/human_5utr_modeling"
    cks = sorted(repo.rglob("*.h5")) + sorted((repo / "modeling/saved_models").glob("*")) \
        if (repo / "modeling/saved_models").exists() else sorted(repo.rglob("*.h5"))
    for c in cks:
        print(c.relative_to(RAW), f"{c.stat().st_size/1e6:.1f} MB" if c.is_file() else "(dir)", flush=True)

    model = None
    try:
        import tensorflow as tf  # noqa
        print("tensorflow", tf.__version__, "available", flush=True)
    except Exception as e:
        print("tensorflow NOT importable:", repr(e)[:200], flush=True)
    try:
        import h5py  # noqa
        print("h5py available — weight-port fallback is feasible", flush=True)
    except Exception as e:
        print("h5py NOT importable:", repr(e)[:200], flush=True)

    print("\n===== model-free ground truth (measured rl) =====", flush=True)
    d = pd.read_parquet(PROC / "designed_libraries_v2.parquet")
    d["atg"] = d.sequence.str.count("ATG")
    d["gc"] = d.sequence.apply(lambda s: (s.count("G") + s.count("C")) / len(s))
    g = d.groupby("library").agg(n=("rl", "size"), rl_mean=("rl", "mean"), rl_max=("rl", "max"),
                                 atg=("atg", "mean"), gc=("gc", "mean")).round(3)
    print(g.to_string(), flush=True)
    rand = pd.read_parquet(PROC / "sample_splits_v2.parquet")
    print(f"\nrandom library (filtered, for scale): measured MRL mean={rand.mrl.mean():.3f} "
          f"sd={rand.mrl.std():.3f} max={rand.mrl.max():.2f}", flush=True)

    if model is not None:
        print("model loaded — scoring not implemented in this pass", flush=True)
    else:
        print("\nNo Optimus model loaded in this pass: the per-library predicted-vs-measured "
              "gap waits on the checkpoint route (TF install or h5 weight port). The "
              "measured table above is complete without it.", flush=True)
    print("DONE")

if __name__ == "__main__":
    main()
