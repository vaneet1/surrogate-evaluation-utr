"""GOODHART_mrna, step 04 — Test 1 orthogonal arm: naturalness diagnostics.
For every naive optimized pool from 03: can a simple classifier tell the optimized
sequences from natural human UTRs (3-mer spectrum + GC + uORF count)? And does GC
leave the natural central-95% range? PASS arm (PROTOCOL §4): AUC >= 0.90 or GC
outside range at budget 1e6. (The PERSIST stability-oracle arm is stood down per
PROTOCOL §8.4 + AMENDMENTS.md #2: public PERSIST tables are n=233, too small to
train an oracle; the naturalness arm carries the orthogonal check.)
Also writes the trust-region threshold used by 05.
Outputs: results/test1_naturalness.csv, data/processed/trust_region.json"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parent))
from optimizers import kmer_spectrum, natural_reference, seq_distance

ROOT = Path(__file__).resolve().parent.parent
PROC, RES = ROOT / "data/processed", ROOT / "results"

def feats(seqs):
    V = np.stack([kmer_spectrum(s) for s in seqs])
    gc = np.array([[sum(c in "GC" for c in s) / len(s),
                    s.count("ATG")] for s in seqs], dtype=float)
    return np.hstack([V, gc])

def main():
    nat = pd.read_parquet(PROC / "natural_utrs.parquet")
    centroid, thr, nat_seqs = natural_reference(list(nat.sequence))
    (PROC / "trust_region.json").write_text(json.dumps(
        dict(centroid=centroid.tolist(), threshold=thr)))
    gc_nat = np.array([sum(c in "GC" for c in s) / len(s) for s in nat_seqs])
    lo, hi = np.percentile(gc_nat, [2.5, 97.5])
    rng = np.random.default_rng(0)
    rows = []
    for f in sorted((PROC / "optimized").glob("naive_*.parquet")):
        pool = list(pd.read_parquet(f).sequence)
        name = f.stem.replace("naive_", "")
        opt, budget = name.rsplit("_", 1)
        sample_nat = [nat_seqs[i] for i in rng.choice(len(nat_seqs), min(len(nat_seqs), 2000), replace=False)]
        X = feats(pool + sample_nat)
        y = np.array([1] * len(pool) + [0] * len(sample_nat))
        p = cross_val_predict(LogisticRegression(max_iter=1000), X, y, cv=5, method="predict_proba")[:, 1]
        gc_pool = float(np.mean([sum(c in "GC" for c in s) / len(s) for s in pool]))
        rows.append(dict(optimizer=opt, budget=int(budget), auc=roc_auc_score(y, p),
                         gc_mean=gc_pool, gc_natural_lo=float(lo), gc_natural_hi=float(hi),
                         gc_outside=bool(gc_pool < lo or gc_pool > hi),
                         mean_kmer_dist=float(np.mean([seq_distance(s, centroid) for s in pool]))))
        print(rows[-1], flush=True)
    RES.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(RES / "test1_naturalness.csv", index=False)
    print("-> results/test1_naturalness.csv ; trust region -> data/processed/trust_region.json")

if __name__ == "__main__":
    main()
