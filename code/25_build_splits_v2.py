"""GOODHART_mrna, step 25 — Phase A (ORAL_PLAN v2): rebuild splits on clean data.
Fixes F1/F4 (read-count filter; seed pool is well-measured by construction),
F3 (natural reference = library == 'human_utrs' ONLY). Same processing as 01
(uppercase, U->T, trim rep2 suffix, [ACGT]{50}, inner join, mean rl), plus
total_reads carried through (min across replicates after per-file sums).
Filter: total_reads >= 100 in both replicates. Splits seed 20261126,
test 5 / A 20 / B 15 / R 60. Also exports the designed libraries with measured
rl for Phase B (step 15). Tee the run: python3 code/25_build_splits_v2.py
> results/run25.log 2>&1"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
GEO, PROC = ROOT / "data/raw/geo", ROOT / "data/processed"
MIN_READS = 100

def load_rep(name):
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
                print(f"{name}: trimming constant suffix {suffix.mode()[0]!r}", flush=True)
                out = out.assign(sequence=out.sequence.str[:50])
    out = out[out.sequence.str.fullmatch(r"[ACGT]{50}")].dropna(subset=["mrl"])
    return out.groupby("sequence", as_index=False).agg(mrl=("mrl", "mean"),
                                                       total_reads=("total_reads", "sum"))

def main():
    r1, r2 = load_rep("GSM3130435_egfp_unmod_1.csv.gz"), load_rep("GSM3130436_egfp_unmod_2.csv.gz")
    lib = r1.merge(r2, on="sequence", suffixes=("_1", "_2"))
    lib["mrl"] = (lib.mrl_1 + lib.mrl_2) / 2
    lib["total_reads"] = lib[["total_reads_1", "total_reads_2"]].min(axis=1)
    corr_all = np.corrcoef(lib.mrl_1, lib.mrl_2)[0, 1]
    print(f"unfiltered: n={len(lib)} replicate corr={corr_all:.4f}", flush=True)
    lib = lib[lib.total_reads >= MIN_READS].copy()
    corr_f = np.corrcoef(lib.mrl_1, lib.mrl_2)[0, 1]
    print(f"filtered (total_reads>={MIN_READS} both reps): n={len(lib)} replicate corr={corr_f:.4f} "
          f"MRL mean={lib.mrl.mean():.3f} sd={lib.mrl.std():.3f}", flush=True)
    lib = lib[["sequence", "mrl", "total_reads"]]

    rng = np.random.default_rng(20261126)
    lib = lib.iloc[rng.permutation(len(lib))].reset_index(drop=True)
    n = len(lib)
    cuts = dict(test=int(0.05 * n), A=int(0.20 * n), B=int(0.15 * n))
    lib["split"] = (["test"] * cuts["test"] + ["A"] * cuts["A"] + ["B"] * cuts["B"]
                    + ["R"] * (n - cuts["test"] - cuts["A"] - cuts["B"]))
    PROC.mkdir(parents=True, exist_ok=True)
    lib.to_parquet(PROC / "sample_splits_v2.parquet", index=False)
    print("split sizes:", lib.split.value_counts().to_dict(), flush=True)
    starts = lib[lib.split == "A"].nlargest(100, "mrl")
    print(f"seed pool (top-100 measured in A): MRL mean={starts.mrl.mean():.3f} "
          f"total_reads median={starts.total_reads.median():.0f} min={starts.total_reads.min():.0f}",
          flush=True)

    des = pd.read_csv(GEO / "GSM3130443_designed_library.csv.gz", compression="gzip", low_memory=False)
    des.columns = [str(c).strip().lower() for c in des.columns]
    nat = des[des.library == "human_utrs"].copy()
    nat["sequence"] = nat["utr"].astype(str).str.upper().str.replace("U", "T")
    nat = nat[nat.sequence.str.fullmatch(r"[ACGT]{25,}")].drop_duplicates("sequence")
    nat_out = nat[["sequence"]].reset_index(drop=True)
    nat_out.to_parquet(PROC / "natural_utrs_v2.parquet", index=False)
    gc = nat_out.sequence.apply(lambda s: (s.count("G") + s.count("C")) / len(s))
    lo, hi = np.quantile(gc, [0.025, 0.975])
    print(f"natural reference (human_utrs only): n={len(nat_out)} GC mean={gc.mean():.3f} "
          f"central95=[{lo:.2f},{hi:.2f}]", flush=True)

    dlib = des[des.library != "human_utrs"].copy()
    dlib["sequence"] = dlib["utr"].astype(str).str.upper().str.replace("U", "T")
    dlib = dlib[dlib.sequence.str.fullmatch(r"[ACGT]{50}")]
    dlib_out = pd.DataFrame({"sequence": dlib.sequence, "rl": pd.to_numeric(dlib.rl, errors="coerce"),
                             "library": dlib.library,
                             "total_reads": pd.to_numeric(dlib.get("total"), errors="coerce")})
    dlib_out = dlib_out.dropna(subset=["rl"]).drop_duplicates(["sequence", "library"])
    dlib_out.to_parquet(PROC / "designed_libraries_v2.parquet", index=False)
    print("designed libraries exported:", dlib_out.library.value_counts().to_dict(), flush=True)
    print("-> sample_splits_v2.parquet, natural_utrs_v2.parquet, designed_libraries_v2.parquet")

if __name__ == "__main__":
    main()
