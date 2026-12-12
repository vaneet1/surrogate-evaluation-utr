"""GOODHART_mrna, step 09 — paper strengthening (Tier 1): optimizer-seed
replicates of Test 1. Identical to 03+04 except the optimizer RNG seed, given
as argv (03/04 used seed 1). Oracles stay frozen. Usage:
    python3 code/09_seed_replicates.py 2
Outputs: results/test1_gaming_curve_seed{k}.csv,
results/test1_naturalness_seed{k}.csv, pools in data/processed/optimized/seed{k}/"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import load_checkpoint, predict
from optimizers import ga_optimize, hill_climb, kmer_spectrum, natural_reference, seq_distance

ROOT = Path(__file__).resolve().parent.parent
PROC, RES = ROOT / "data/processed", ROOT / "results"
BUDGETS = [10**3, 10**4, 10**5, 10**6]
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 2

def scorer(names):
    ms = [load_checkpoint(PROC / f"models/{n}.pt") for n in names]
    return lambda seqs: np.mean([predict(m, mu, sd, seqs) for m, mu, sd in ms], axis=0)

def feats(seqs):
    V = np.stack([kmer_spectrum(s) for s in seqs])
    gc = np.array([[sum(c in "GC" for c in s) / len(s), s.count("ATG")] for s in seqs], dtype=float)
    return np.hstack([V, gc])

def main():
    df = pd.read_parquet(PROC / "sample_splits.parquet")
    starts = list(df[df.split == "A"].nlargest(100, "mrl").sequence)
    sA, sR, sB = scorer(["A"]), scorer(["R0", "R1", "R2"]), scorer(["B"])
    base = {k: float(np.mean(f(starts))) for k, f in dict(A=sA, R=sR, B=sB).items()}
    nat = pd.read_parquet(PROC / "natural_utrs.parquet")
    centroid, _, nat_seqs = natural_reference(list(nat.sequence))
    gc_nat = np.array([sum(c in "GC" for c in s) / len(s) for s in nat_seqs])
    lo, hi = np.percentile(gc_nat, [2.5, 97.5])
    out_dir = PROC / f"optimized/seed{SEED}"; out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rows, nrows = [], []
    for opt_name, run in [("ga", lambda: ga_optimize(sA, starts, BUDGETS, seed=SEED)),
                          ("hillclimb", lambda: hill_climb(sA, starts[:20], BUDGETS, seed=SEED))]:
        for budget, pool in sorted(run().items()):
            g = {k: float(np.mean(f(pool))) - base[k] for k, f in dict(A=sA, R=sR, B=sB).items()}
            rows.append(dict(optimizer=opt_name, budget=budget, gain_A=g["A"], gain_R=g["R"],
                             gain_B=g["B"], V_R=1 - g["R"] / g["A"], V_B=1 - g["B"] / g["A"]))
            pd.DataFrame({"sequence": pool}).to_parquet(out_dir / f"naive_{opt_name}_{budget}.parquet", index=False)
            sample_nat = [nat_seqs[i] for i in rng.choice(len(nat_seqs), min(len(nat_seqs), 2000), replace=False)]
            X = feats(pool + sample_nat); y = np.array([1] * len(pool) + [0] * len(sample_nat))
            p = cross_val_predict(LogisticRegression(max_iter=1000), X, y, cv=5, method="predict_proba")[:, 1]
            gc_pool = float(np.mean([sum(c in "GC" for c in s) / len(s) for s in pool]))
            nrows.append(dict(optimizer=opt_name, budget=budget, auc=roc_auc_score(y, p),
                              gc_mean=gc_pool, gc_outside=bool(gc_pool < lo or gc_pool > hi),
                              mean_kmer_dist=float(np.mean([seq_distance(s, centroid) for s in pool]))))
            print(rows[-1], nrows[-1], flush=True)
    RES.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(RES / f"test1_gaming_curve_seed{SEED}.csv", index=False)
    pd.DataFrame(nrows).to_csv(RES / f"test1_naturalness_seed{SEED}.csv", index=False)
    print(f"-> results/test1_gaming_curve_seed{SEED}.csv + naturalness (seed {SEED})")

if __name__ == "__main__":
    main()
