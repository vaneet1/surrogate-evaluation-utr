"""GOODHART_mrna, step 28 — Phase A: naturalness on v2 with the F3/F7 fixes.
Reference = human_utrs only (natural_utrs_v2). Every table carries its floor:
held-out human control (expect ~0.5), canonical start pool, and 100 random
measured sequences are scored with the identical classifier (3-mer spectrum +
GC + ATG count, logistic regression, 3-fold cross_val_predict — the same
implementation as the audit rechecks 23/24). Then every pool saved by
27_restarts is scored; per-(optimizer, budget) medians across restarts are
printed. Tee: python3 code/28_naturalness_v2.py > results/run28.log 2>&1"""
import itertools, re
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
PROC, RES = ROOT / "data/processed", ROOT / "results"
KM = ["".join(p) for p in itertools.product("ACGT", repeat=3)]

def feats(seqs):
    X = []
    for s in seqs:
        s = str(s); c = Counter(s[i:i + 3] for i in range(len(s) - 2))
        X.append([c.get(k, 0) / max(len(s) - 2, 1) for k in KM] +
                 [(s.count("G") + s.count("C")) / len(s), s.count("ATG")])
    return np.array(X)

def main():
    nat = list(pd.read_parquet(PROC / "natural_utrs_v2.parquet").sequence)
    rng = np.random.default_rng(1)
    perm = rng.permutation(len(nat))
    train = [nat[i] for i in perm[:20000]]
    heldout = [nat[i] for i in perm[20000:20100]]
    splits = pd.read_parquet(PROC / "sample_splits_v2.parquet")

    def auc(pool):
        pool = list(pool)
        ref = train[:len(pool) * 20]
        X = np.vstack([feats(pool), feats(ref)])
        y = np.r_[np.ones(len(pool)), np.zeros(len(ref))]
        p = cross_val_predict(LogisticRegression(max_iter=1000), X, y, cv=3,
                              method="predict_proba")[:, 1]
        return float(roc_auc_score(y, p))

    rows = [dict(pool="control_heldout_human", optimizer="control", restart=-1, budget=0,
                 auc=auc(heldout)),
            dict(pool="start_pool_canonical", optimizer="control", restart=-1, budget=0,
                 auc=auc(list(splits[splits.split == "A"].nlargest(100, "mrl").sequence))),
            dict(pool="random_measured_100", optimizer="control", restart=-1, budget=0,
                 auc=auc(list(rng.choice(list(splits.sequence), size=100, replace=False))))]
    for row in rows: print(row["pool"], round(row["auc"], 3), flush=True)

    pat = re.compile(r"(ga|hillclimb)_r(\d+)_(\d+)\.parquet")
    for p in sorted((PROC / "optimized_v2").glob("*.parquet")):
        m = pat.match(p.name)
        if not m: continue
        a = auc(list(pd.read_parquet(p).sequence))
        rows.append(dict(pool=p.stem, optimizer=m.group(1), restart=int(m.group(2)),
                         budget=int(m.group(3)), auc=a))
        print(p.stem, round(a, 3), flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(RES / "v2_naturalness.csv", index=False)
    summ = out[out.optimizer != "control"].groupby(["optimizer", "budget"]).auc.agg(
        ["median", lambda x: x.quantile(0.25), lambda x: x.quantile(0.75), "count"]).round(3)
    print("\nAUC median [q1, q3] across restarts:\n", summ.to_string(), flush=True)
    print("-> results/v2_naturalness.csv")

if __name__ == "__main__":
    main()
