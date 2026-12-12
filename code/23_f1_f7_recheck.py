"""GOODHART_mrna, step 23 — corrected recheck of audit F1 (seed-pool read depth)
and F7 (naturalness baselines against a HUMAN-ONLY, shuffled natural reference).
Read-only. Run: python3 code/23_f1_f7_recheck.py > results/audit_recheck.log 2>&1"""
import sys, itertools
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC, RAW = ROOT / "data/processed", ROOT / "data/raw"
splits = pd.read_parquet(PROC / "sample_splits.parquet")

# ---------------- F1: find the replicate pair 01 used, then read depth ----------------
print("===== F1 seed-pool read depth (corrected) =====", flush=True)
pairs = [("unmod", "GSM3130435_egfp_unmod_1.csv.gz", "GSM3130436_egfp_unmod_2.csv.gz"),
         ("pseudo", "GSM3130437_egfp_pseudo_1.csv.gz", "GSM3130438_egfp_pseudo_2.csv.gz"),
         ("m1pseudo", "GSM3130439_egfp_m1pseudo_1.csv.gz", "GSM3130440_egfp_m1pseudo_2.csv.gz")]
best = None
for name, f1, f2 in pairs:
    try:
        d1 = pd.read_csv(RAW / "geo" / f1); d2 = pd.read_csv(RAW / "geo" / f2)
    except Exception as e:
        print(name, "load failed", repr(e)); continue
    print(name, "rep1 columns:", list(d1.columns), flush=True)
    if "rl" not in d1.columns or "utr" not in d1.columns:
        print(name, "no rl/utr columns, skipped"); continue
    j = d1[["utr", "rl"]].merge(d2[["utr", "rl"]], on="utr", suffixes=("_1", "_2"))
    m = splits.merge(j, left_on="sequence", right_on="utr", how="inner")
    corr = np.corrcoef(m.mrl, m.rl_1)[0, 1] if len(m) else np.nan
    print(f"{name}: joined={len(j)} matched_to_splits={len(m)} corr(file rl, splits mrl)={corr:.4f}", flush=True)
    if len(m) > 300000 and corr > 0.99:
        t1 = d1.set_index("utr")["total"] if "total" in d1.columns else None
        t2 = d2.set_index("utr")["total"] if "total" in d2.columns else None
        if t1 is not None:
            tot = pd.concat([t1, t2], axis=1).min(axis=1)
            mm = m.assign(total_reads=m.sequence.map(tot))
            starts = mm[mm.split == "A"].nlargest(100, "mrl")
            print(f"LIBRARY total_reads: median={mm.total_reads.median():.0f} "
                  f"p10={mm.total_reads.quantile(0.1):.0f} p90={mm.total_reads.quantile(0.9):.0f}")
            print(f"START POOL total_reads: median={starts.total_reads.median():.0f} "
                  f"min={starts.total_reads.min():.0f} max={starts.total_reads.max():.0f}")
            print(f"starts below library median reads: {(starts.total_reads < mm.total_reads.median()).mean():.2f}")
            print(f"library size with total_reads>=100: {(mm.total_reads >= 100).sum()} ; >=1000: {(mm.total_reads >= 1000).sum()}")
            best = name
print("pair used by 01:", best, flush=True)

# ---------------- F7: clean naturalness baselines, human-only reference ----------------
print("\n===== F7 naturalness baselines (human-only, shuffled) =====", flush=True)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score
d = pd.read_csv(RAW / "geo" / "GSM3130443_designed_library.csv.gz", low_memory=False)
human = list(d[d.library == "human_utrs"].utr.astype(str))
rng = np.random.default_rng(1)
perm = rng.permutation(len(human))
train = [human[i] for i in perm[:20000]]
test = [human[i] for i in perm[20000:21000]]
KM = ["".join(p) for p in itertools.product("ACGT", repeat=3)]
def feats(seqs):
    X = []
    for s in seqs:
        s = str(s); c = Counter(s[i:i + 3] for i in range(len(s) - 2))
        X.append([c.get(k, 0) / max(len(s) - 2, 1) for k in KM] +
                 [(s.count("G") + s.count("C")) / len(s), s.count("ATG")])
    return np.array(X)
def auc(pool, name):
    pool = list(pool)
    ref = train[:len(pool) * 20]
    X = np.vstack([feats(pool), feats(ref)])
    y = np.r_[np.ones(len(pool)), np.zeros(len(ref))]
    p = cross_val_predict(LogisticRegression(max_iter=1000), X, y, cv=3, method="predict_proba")[:, 1]
    print(f"AUC {name}: {roc_auc_score(y, p):.3f} (pool n={len(pool)})", flush=True)
auc(test[:100], "held-out HUMAN natural (control, expect ~0.5)")
auc(list(splits[splits.split == "A"].nlargest(100, "mrl").sequence), "start pool")
auc(list(rng.choice(list(splits.sequence), size=100, replace=False)), "100 random measured")
for b in (1000, 1000000):
    p = PROC / "optimized" / f"naive_ga_{b}.parquet"
    if p.exists():
        auc(list(pd.read_parquet(p).sequence), f"naive GA @{b}")
print("\nDONE")
