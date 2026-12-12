"""GOODHART_mrna, step 24 — F1 settled: replicate 01's exact sequence processing
for the unmod pair (uppercase, U->T, trim rep2's constant 9-nt suffix, keep
[ACGT]{50}), carry total_reads alongside, and measure the seed pool's read depth.
Read-only. Run: python3 code/24_f1_final.py > results/f1_final.log 2>&1"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
GEO, PROC = ROOT / "data/raw/geo", ROOT / "data/processed"

def load(name):
    df = pd.read_csv(GEO / name, compression="gzip", low_memory=False)
    df.columns = [str(c).strip().lower() for c in df.columns]
    seq = df["utr"].astype(str).str.upper().str.replace("U", "T")
    out = pd.DataFrame({"sequence": seq, "mrl": pd.to_numeric(df["rl"], errors="coerce"),
                        "total_reads": pd.to_numeric(df.get("total_reads", df.get("total")),
                                                      errors="coerce")})
    lens = out.sequence.str.len()
    if not (lens == 50).all():
        L = int(lens.mode()[0])
        if L > 50:
            suffix = out.sequence.str[-(L - 50):]
            if suffix.value_counts(normalize=True).iloc[0] > 0.99:
                print(f"{name}: trimming suffix {suffix.mode()[0]!r}")
                out = out.assign(sequence=out.sequence.str[:50])
    out = out[out.sequence.str.fullmatch(r"[ACGT]{50}")].dropna(subset=["mrl"])
    return out.groupby("sequence", as_index=False).agg(mrl=("mrl", "mean"),
                                                       total_reads=("total_reads", "sum"))

r1, r2 = load("GSM3130435_egfp_unmod_1.csv.gz"), load("GSM3130436_egfp_unmod_2.csv.gz")
lib = r1.merge(r2, on="sequence", suffixes=("_1", "_2"))
lib["mrl"] = (lib.mrl_1 + lib.mrl_2) / 2
lib["total_reads"] = lib[["total_reads_1", "total_reads_2"]].min(axis=1)
print(f"rebuilt library: n={len(lib)} (splits have 323231)")

splits = pd.read_parquet(PROC / "sample_splits.parquet")
m = splits.merge(lib[["sequence", "mrl", "total_reads"]], on="sequence", how="inner",
                 suffixes=("_splits", "_rebuilt"))
print(f"matched to splits: {len(m)}  corr(mrl) = {np.corrcoef(m.mrl_splits, m.mrl_rebuilt)[0,1]:.4f}")

tr = m.total_reads
starts = m[m.split == "A"].nlargest(100, "mrl_splits")
print(f"LIBRARY total_reads: median={tr.median():.0f} p10={tr.quantile(0.1):.0f} "
      f"p25={tr.quantile(0.25):.0f} p90={tr.quantile(0.9):.0f}")
print(f"START POOL total_reads: median={starts.total_reads.median():.0f} "
      f"min={starts.total_reads.min():.0f} max={starts.total_reads.max():.0f}")
print(f"starts in bottom read decile: {(starts.total_reads <= tr.quantile(0.1)).mean():.2f}")
print(f"starts in bottom read quartile: {(starts.total_reads <= tr.quantile(0.25)).mean():.2f}")
for cut in (100, 500, 1000):
    print(f"library kept at total_reads>={cut}: {(tr >= cut).sum()} ({(tr >= cut).mean():.1%}); "
          f"starts surviving: {(starts.total_reads >= cut).sum()}/100")
print("DONE")
