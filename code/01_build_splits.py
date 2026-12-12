"""GOODHART_mrna, step 01 — build frozen splits from Sample et al. 2019 (GSE114002).

Input: data/raw/geo/GSM3130435_egfp_unmod_1.csv.gz + GSM3130436_egfp_unmod_2.csv.gz
and GSM3130443_designed_library.csv.gz (human UTRs = natural reference).

Column handling (v2, after inspecting the real files 2026-11-23): the sequence
column is 'utr' (detected by content). The target is the file's own 'rl' column —
the authors' ribosome-load value. v1 wrongly averaged ALL numeric columns
(fraction counts, totals, proportions, and rl itself) into a pseudo-MRL; that
output was discarded. As a cross-check, MRL is also recomputed from the r*
fraction-proportion columns (MRL = sum_k k * r_k) and the correlation with 'rl'
is printed — it should be ~1.0. Replicates are INNER-joined on sequence and
their rl values averaged (only sequences measured in both replicates are kept).

Partition (frozen, seed 20261123; AMENDMENTS.md #1): test 5% / A 20% / B 15% / R 60%.
Outputs: data/processed/sample_splits.parquet (sequence, mrl, split),
         data/processed/natural_utrs.parquet (sequence)."""
import re
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
GEO, PROC = ROOT / "data/raw/geo", ROOT / "data/processed"
SEQ_RE = re.compile(r"^[ACGTU]+$")

def read_csv_gz(name):
    p = GEO / name
    if not p.exists():
        raise SystemExit(f"missing {p} — run code/download_data.sh first")
    df = pd.read_csv(p, compression="gzip", low_memory=False)
    df.columns = [str(c).strip().strip("‘’'\"").lower() for c in df.columns]
    return df

def detect_sequence_col(df):
    sample = df.head(2000)
    best, best_frac = None, 0.0
    for c in df.columns:
        vals = sample[c].astype(str)
        frac = vals.map(lambda v: bool(SEQ_RE.match(v.strip()))).mean()
        if frac > best_frac:
            best, best_frac = c, frac
    if best is None or best_frac < 0.9:
        raise SystemExit(f"no sequence column detected (best={best}, frac={best_frac:.2f}); "
                         f"columns: {list(df.columns)}")
    return best

def load_library(name):
    df = read_csv_gz(name)
    seq_col = detect_sequence_col(df)
    if "rl" not in df.columns:
        raise SystemExit(f"{name}: no 'rl' column; columns: {list(df.columns)}")
    out = pd.DataFrame({"sequence": df[seq_col].astype(str).str.upper().str.replace("U", "T"),
                        "mrl": pd.to_numeric(df["rl"], errors="coerce")})
    # cross-check: MRL from fraction proportions r0..rk (or r_00..r_0k)
    rcols = sorted((c for c in df.columns if re.fullmatch(r"r_?\d+", c)),
                   key=lambda c: int(re.search(r"\d+", c).group()))
    if rcols:
        R = df[rcols].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(dtype=float)
        mrl_check = R @ np.arange(R.shape[1], dtype=float)
        both = np.isfinite(out.mrl.to_numpy())
        corr = np.corrcoef(out.mrl.to_numpy()[both], mrl_check[both])[0, 1]
        print(f"{name}: rows={len(df)} seq_col={seq_col!r} target='rl' "
              f"rcols={len(rcols)} corr(rl, fraction-MRL)={corr:.4f}")
    else:
        print(f"{name}: rows={len(df)} seq_col={seq_col!r} target='rl' (no r* columns to cross-check)")
    return out.dropna(subset=["mrl"])

def trim_to_variable(df, name):
    """Replicate 2 stores 59-mers: the 50-nt variable region + a constant 9-nt
    suffix ('ATGGGCGAA', containing the start codon). Detect a constant suffix
    shared by >99% of rows and trim it; the replicate overlap printed in main
    is the end-to-end check that the trim is correct."""
    lens = df.sequence.str.len()
    if (lens == 50).all():
        return df
    L = int(lens.mode()[0])
    if L > 50:
        suffix = df.sequence.str[-(L - 50):]
        top = suffix.value_counts(normalize=True).iloc[0]
        if top > 0.99:
            print(f"{name}: trimming constant {L - 50}nt suffix {suffix.mode()[0]!r} "
                  f"(shared by {top:.1%} of rows)")
            df = df.assign(sequence=df.sequence.str[:50])
    return df[df.sequence.str.fullmatch(r"[ACGT]{50}")]

def main():
    r1 = load_library("GSM3130435_egfp_unmod_1.csv.gz")
    r2 = load_library("GSM3130436_egfp_unmod_2.csv.gz")
    r1 = trim_to_variable(r1, "rep1").groupby("sequence", as_index=False)["mrl"].mean()
    r2 = trim_to_variable(r2, "rep2").groupby("sequence", as_index=False)["mrl"].mean()
    lib = r1.merge(r2, on="sequence", suffixes=("_1", "_2"))
    lib["mrl"] = (lib.mrl_1 + lib.mrl_2) / 2
    rep_corr = np.corrcoef(lib.mrl_1, lib.mrl_2)[0, 1]
    lib = lib[["sequence", "mrl"]]
    print(f"random library: rep1={len(r1)} rep2={len(r2)} both={len(lib)} "
          f"replicate corr={rep_corr:.4f} MRL mean={lib.mrl.mean():.3f} sd={lib.mrl.std():.3f}")

    rng = np.random.default_rng(20261123)
    lib = lib.iloc[rng.permutation(len(lib))].reset_index(drop=True)
    n = len(lib)
    cuts = dict(test=int(0.05 * n), A=int(0.20 * n), B=int(0.15 * n))
    lib["split"] = (["test"] * cuts["test"] + ["A"] * cuts["A"] + ["B"] * cuts["B"]
                    + ["R"] * (n - cuts["test"] - cuts["A"] - cuts["B"]))
    PROC.mkdir(parents=True, exist_ok=True)
    lib.to_parquet(PROC / "sample_splits.parquet", index=False)
    print("split sizes:", lib.split.value_counts().to_dict())

    nat = read_csv_gz("GSM3130443_designed_library.csv.gz")
    ncol = detect_sequence_col(nat)
    nat_out = pd.DataFrame({"sequence": nat[ncol].astype(str).str.upper().str.replace("U", "T")})
    nat_out = nat_out[nat_out.sequence.str.fullmatch(r"[ACGT]{25,}")].drop_duplicates()
    nat_out.to_parquet(PROC / "natural_utrs.parquet", index=False)
    print(f"natural UTR reference: {len(nat_out)} sequences (col {ncol!r}); "
          f"length median={nat_out.sequence.str.len().median():.0f}")

if __name__ == "__main__":
    main()
