"""GOODHART_mrna, step 22 — verify the ORAL_PLAN.md audit findings F1,F2,F3,F6,F7,F11
against the artifacts on disk. Read-only. Prints a section per finding.
Run: python3 code/22_audit_checks.py > results/audit_checks.log 2>&1"""
import sys, json
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC, RES, RAW = ROOT / "data/processed", ROOT / "results", ROOT / "data/raw"

def banner(t): print(f"\n===== {t} =====", flush=True)

splits = pd.read_parquet(PROC / "sample_splits.parquet")
print("splits columns:", list(splits.columns), "n =", len(splits))

# ---------- F2: unique sequences per optimized pool ----------
banner("F2 pool uniqueness")
opt = PROC / "optimized"
for p in sorted(opt.glob("*.parquet")):
    s = pd.read_parquet(p).sequence.astype(str)
    u = s.nunique()
    line = f"{p.stem}: n={len(s)} unique={u}"
    if 1 < len(s) <= 200 and u > 1:
        arr = np.array([[c for c in x] for x in s])
        d = [np.mean(arr[i] != arr[j]) * 50 for i in range(len(s)) for j in range(i + 1, len(s))]
        line += f" mean_pairwise_hamming={np.mean(d):.2f}"
    print(line, flush=True)

# ---------- F6: ATG vs MRL inside the measured library ----------
banner("F6 ATG vs MRL (measured library)")
atg = splits.sequence.astype(str).str.count("ATG")
print("max ATG in library:", int(atg.max()), "| corr(ATG, MRL) =", round(float(np.corrcoef(atg, splits.mrl)[0, 1]), 3))
print(splits.assign(atg=atg).groupby("atg").mrl.agg(["mean", "count"]).round(3).to_string())

# ---------- F1: read depth of the seed pool ----------
banner("F1 seed-pool read depth")
rep_files = sorted((RAW / "geo").glob("*egfp*.csv.gz")) or sorted((RAW / "geo").glob("GSM313043*.csv.gz"))
print("rep files:", [f.name for f in rep_files])
reads = None
for f in rep_files:
    d = pd.read_csv(f)
    print(f.name, "columns:", list(d.columns)[:12])
    tcol = next((c for c in d.columns if "total" in c.lower() and "read" in c.lower()), None)
    scol = next((c for c in d.columns if c.lower() in ("sequence", "seq")), None)
    if tcol and scol:
        cur = d[[scol, tcol]].rename(columns={scol: "sequence", tcol: "tr"})
        reads = cur if reads is None else reads.merge(cur, on="sequence", suffixes=("", "_2"))
if reads is not None:
    reads["total_reads"] = reads[[c for c in reads.columns if c.startswith("tr")]].min(axis=1)
    m = splits.merge(reads[["sequence", "total_reads"]], on="sequence", how="left")
    starts = m[m.split == "A"].nlargest(100, "mrl")
    print(f"library total_reads: median={m.total_reads.median():.0f}")
    print(f"start pool total_reads: median={starts.total_reads.median():.0f} "
          f"min={starts.total_reads.min():.0f} max={starts.total_reads.max():.0f}")
    print(f"start pool in bottom read decile: {(starts.total_reads <= m.total_reads.quantile(0.1)).mean():.2f}")
    print(f"library after total_reads>=100: {(m.total_reads >= 100).sum()} of {len(m)}")
    sub = m[m.total_reads >= 100]
    print("replicate-style check skipped; filtered library size above is the F4 number to compare with ~280k")

# ---------- F3 + F11: the designed-library file ----------
banner("F3/F11 designed library composition (GSM3130443)")
des = sorted((RAW / "geo").glob("GSM3130443*"))
print("files:", [f.name for f in des])
nat = pd.read_parquet(PROC / "natural_utrs.parquet")
print("natural_utrs columns:", list(nat.columns), "n =", len(nat))
if des:
    d = pd.read_csv(des[0])
    print("designed file columns:", list(d.columns))
    lcol = next((c for c in d.columns if c.lower() == "library"), None)
    if lcol:
        print(d[lcol].value_counts().to_string())
        if "sequence" in d.columns:
            for name, sub in [("ALL", d), ("human_utrs only", d[d[lcol] == "human_utrs"])]:
                if len(sub):
                    gc = sub.sequence.astype(str).apply(lambda s: (s.count("G") + s.count("C")) / len(s))
                    lo, hi = np.quantile(gc, [0.025, 0.975])
                    print(f"{name}: n={len(sub)} GC mean={gc.mean():.3f} central95=[{lo:.2f},{hi:.2f}]")
        tcol = next((c for c in d.columns if c.lower() in ("rl", "mrl")), None)
        if lcol and tcol and "sequence" in d.columns:
            d["atg"] = d.sequence.astype(str).str.count("ATG")
            g = d.groupby(lcol).agg(n=(tcol, "size"), mrl_mean=(tcol, "mean"),
                                    mrl_max=(tcol, "max"), atg=("atg", "mean")).round(3)
            print(g.to_string())

# ---------- F7: naturalness baselines ----------
banner("F7 naturalness AUC baselines (04-style classifier)")
try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict
    from sklearn.metrics import roc_auc_score
    KM = ["".join(p) for p in __import__("itertools").product("ACGT", repeat=3)]
    def feats(seqs):
        X = []
        for s in seqs:
            s = str(s); c = Counter(s[i:i + 3] for i in range(len(s) - 2))
            X.append([c.get(k, 0) / max(len(s) - 2, 1) for k in KM] +
                     [(s.count("G") + s.count("C")) / len(s), s.count("ATG")])
        return np.array(X)
    nat_seqs = list(nat.sequence.astype(str))
    rng = np.random.default_rng(0)
    nat_tr = list(rng.choice(nat_seqs, size=min(20000, len(nat_seqs)), replace=False))
    nat_te = [s for s in nat_seqs if s not in set(nat_tr)][:5000] or nat_tr[:5000]
    starts = list(splits[splits.split == "A"].nlargest(100, "mrl").sequence.astype(str))
    rand_meas = list(rng.choice(list(splits.sequence.astype(str)), size=100, replace=False))
    def auc(pool, name):
        X = np.vstack([feats(pool), feats(nat_tr[:len(pool) * 20])])
        y = np.r_[np.ones(len(pool)), np.zeros(len(pool) * 20)]
        p = cross_val_predict(LogisticRegression(max_iter=1000), X, y, cv=3, method="predict_proba")[:, 1]
        print(f"AUC {name}: {roc_auc_score(y, p):.3f}  (pool n={len(pool)})", flush=True)
    auc(nat_te[:100], "held-out natural (should be ~0.5)")
    auc(starts, "start pool")
    auc(rand_meas, "100 random measured library sequences")
except Exception as e:
    print("F7 skipped:", repr(e))

# ---------- F11: Optimus checkpoints in the cloned repo ----------
banner("F11 Optimus checkpoints")
hits = list(RAW.rglob("saved_models")) + list(RAW.rglob("*.h5"))
for h in hits[:20]: print(h)
if not hits: print("no saved_models dir or .h5 found under data/raw — check data/raw/repos manually")
print("\nDONE")
