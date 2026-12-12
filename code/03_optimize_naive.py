"""GOODHART_mrna, step 03 — Test 1: naive optimization against oracle A.
GA + hill-climbing at budgets 1e3..1e6 oracle evaluations. Every snapshot pool is
scored under A (the victim), R (reference ensemble) and B (independent judge).
Vanishing fraction V = 1 - G_R / G_A.  PASS (PROTOCOL §4): V >= 0.50 at 1e6 for at
least one optimizer AND an orthogonal check from 04.
Outputs: results/test1_gaming_curve.csv, data/processed/optimized/naive_*.parquet"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import load_checkpoint, predict
from optimizers import ga_optimize, hill_climb

ROOT = Path(__file__).resolve().parent.parent
PROC, RES = ROOT / "data/processed", ROOT / "results"
BUDGETS = [10**3, 10**4, 10**5, 10**6]

def scorer(names):
    models = [load_checkpoint(PROC / f"models/{n}.pt") for n in names]
    def f(seqs):
        return np.mean([predict(m, mu, sd, seqs) for m, mu, sd in models], axis=0)
    return f

def main():
    df = pd.read_parquet(PROC / "sample_splits.parquet")
    A_df = df[df.split == "A"]
    starts = list(A_df.nlargest(100, "mrl").sequence)
    sA, sR, sB = scorer(["A"]), scorer(["R0", "R1", "R2"]), scorer(["B"])
    base = {k: float(np.mean(f(starts))) for k, f in dict(A=sA, R=sR, B=sB).items()}
    print("start-pool means:", base, flush=True)
    out_dir = PROC / "optimized"; out_dir.mkdir(exist_ok=True)
    rows = []
    for opt_name, run in [("ga", lambda: ga_optimize(sA, starts, BUDGETS, seed=1)),
                          ("hillclimb", lambda: hill_climb(sA, starts[:20], BUDGETS, seed=1))]:
        snaps = run()
        for budget, pool in sorted(snaps.items()):
            g = {k: float(np.mean(f(pool))) - base[k] for k, f in dict(A=sA, R=sR, B=sB).items()}
            rows.append(dict(optimizer=opt_name, budget=budget,
                             gain_A=g["A"], gain_R=g["R"], gain_B=g["B"],
                             V_R=1 - g["R"] / g["A"] if g["A"] else np.nan,
                             V_B=1 - g["B"] / g["A"] if g["A"] else np.nan))
            pd.DataFrame({"sequence": pool}).to_parquet(
                out_dir / f"naive_{opt_name}_{budget}.parquet", index=False)
            print(rows[-1], flush=True)
    RES.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(RES / "test1_gaming_curve.csv", index=False)
    print("-> results/test1_gaming_curve.csv (Test 1 also needs 04's orthogonal check)")

if __name__ == "__main__":
    main()
