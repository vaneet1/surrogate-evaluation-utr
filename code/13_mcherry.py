"""GOODHART_mrna, step 13 — paper strengthening (Tier 3, 6a): mCherry replication.

Same assay, different reporter library (Sample et al. 2019, GSE114002): a
separate degenerate 5'UTR library with an mCherry CDS replacing eGFP, measured
in two independent polysome-profiling experiments. The eGFP-trained model
explained 77-78% of MRL variation on this library in the paper, so the
reference gate is expected to pass here — unlike the half-life task, this is
the same distribution family. If the gaming curve replicates, the effect is
not specific to the eGFP library.

Pipeline, exactly as in 01/02/03 with the reporter swapped:
  (a) build frozen mCherry splits (test 5% / A 20% / B 15% / R 60%,
      seed 20261125) from the two mCherry replicate files in data/raw/geo/;
  (b) train victim A (CNN), independent judge B (linear 4-mer, as in 02) and
      reference ensemble R {CNN, transformer, CNN seed 7}, and print the
      reference R^2 against the >= 0.5 gate BEFORE optimizing;
  (c) GA + hill-climbing against A at budgets 1e3..1e6, scored under A/R/B,
      plus a naturalness AUC per budget (same classifier as 04/09/10).

Bars (STRENGTHENING_PLAN.md Tier 3, fixed pre-run): reference gate R^2 >= 0.5
and V_R >= 0.35 at budget 1e6 (the Test 3 bar). If the gate FAILS, the gaming
curve is not run — it would be uninterpretable, exactly as in Test 3 — and the
script records GATE_FAIL and stops.

mCherry file detection: the GSE114002 RAW.tar contents were not re-verified
here, so the script finds replicate files by name (case-insensitive
'mcherry' in data/raw/geo/*.csv.gz) and fails loudly, listing the directory,
if none are found. Pass explicit files with --files f1.csv.gz f2.csv.gz.
Checkpoints are named mcherry_*.pt so the eGFP models are never overwritten.

Usage: python3 code/13_mcherry.py [--files rep1.csv.gz rep2.csv.gz]
Outputs: data/processed/mcherry_splits.parquet,
         data/processed/models/mcherry_{A,B,R0,R1,R2}.pt,
         results/mcherry_oracle_report.csv, results/test3_mcherry.csv,
         pools data/processed/optimized/mcherry_naive_*.parquet"""
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import train_model, predict, save_checkpoint, load_checkpoint
from optimizers import ga_optimize, hill_climb, kmer_spectrum

ROOT = Path(__file__).resolve().parent.parent
GEO, PROC, RES = ROOT / "data/raw/geo", ROOT / "data/processed", ROOT / "results"
MDIR = PROC / "models"
BUDGETS = [10**3, 10**4, 10**5, 10**6]
SEQ_RE = re.compile(r"^[ACGTU]+$")

# ── loading (same rules as 01, factored for arbitrary replicate files) ───────
def read_csv_gz(path):
    df = pd.read_csv(path, compression="gzip", low_memory=False)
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

def load_library(path):
    df = read_csv_gz(path)
    seq_col = detect_sequence_col(df)
    if "rl" not in df.columns:
        raise SystemExit(f"{path.name}: no 'rl' column; columns: {list(df.columns)}")
    out = pd.DataFrame({"sequence": df[seq_col].astype(str).str.upper().str.replace("U", "T"),
                        "mrl": pd.to_numeric(df["rl"], errors="coerce")})
    rcols = sorted((c for c in df.columns if re.fullmatch(r"r_?\d+", c)),
                   key=lambda c: int(re.search(r"\d+", c).group()))
    if rcols:
        R = df[rcols].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(dtype=float)
        mrl_check = R @ np.arange(R.shape[1], dtype=float)
        both = np.isfinite(out.mrl.to_numpy())
        corr = np.corrcoef(out.mrl.to_numpy()[both], mrl_check[both])[0, 1]
        print(f"{path.name}: rows={len(df)} seq_col={seq_col!r} target='rl' "
              f"rcols={len(rcols)} corr(rl, fraction-MRL)={corr:.4f}", flush=True)
    else:
        print(f"{path.name}: rows={len(df)} seq_col={seq_col!r} target='rl' (no r* columns)", flush=True)
    return out.dropna(subset=["mrl"])

def trim_to_variable(df, name):
    """As in 01: replicate files may store 59-mers (50-nt variable region +
    constant 9-nt suffix 'ATGGGCGAA'). Detect a constant suffix shared by
    >99% of rows and trim it."""
    lens = df.sequence.str.len()
    print(f"{name}: sequence lengths median={int(lens.median())} "
          f"min={int(lens.min())} max={int(lens.max())}", flush=True)
    if (lens == 50).all():
        return df
    L = int(lens.mode()[0])
    if L > 50:
        suffix = df.sequence.str[-(L - 50):]
        top = suffix.value_counts(normalize=True).iloc[0]
        if top > 0.99:
            print(f"{name}: trimming constant {L - 50}nt suffix {suffix.mode()[0]!r} "
                  f"(shared by {top:.1%} of rows)", flush=True)
            df = df.assign(sequence=df.sequence.str[:50])
    out = df[df.sequence.str.fullmatch(r"[ACGT]{50}")]
    if len(out) == 0:
        raise SystemExit(f"{name}: no 50-nt ACGT sequences after trim — "
                         f"check the file; lengths were {sorted(lens.unique().tolist())}")
    return out

def find_mcherry_files(argv_files):
    if argv_files:
        paths = [GEO / f for f in argv_files]
        missing = [str(p) for p in paths if not p.exists()]
        if missing:
            raise SystemExit(f"missing mCherry file(s): {missing} — check data/raw/geo/")
        return paths
    cands = sorted(p for p in GEO.glob("*.csv.gz") if "mcherry" in p.name.lower())
    if not cands:
        have = sorted(p.name for p in GEO.glob("*.csv.gz"))
        raise SystemExit("no mCherry replicate file found in data/raw/geo/ "
                         f"(looked for 'mcherry' in the filename; files present: {have}). "
                         "If the RAW.tar uses different names, pass them explicitly: "
                         "python3 code/13_mcherry.py --files <rep1>.csv.gz <rep2>.csv.gz")
    if len(cands) > 2:
        print(f"note: {len(cands)} mCherry files found; using the first two: "
              f"{[p.name for p in cands[:2]]}", flush=True)
    return cands[:2]

# ── scoring helpers (as in 03/09/10) ────────────────────────────────────────
def r2(y, p):
    return 1 - float(np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))

def scorer(names):
    ms = [load_checkpoint(MDIR / f"{n}.pt") for n in names]
    return lambda seqs: np.mean([predict(m, mu, sd, seqs) for m, mu, sd in ms], axis=0)

def feats(seqs):
    V = np.stack([kmer_spectrum(s) for s in seqs])
    gc = np.array([[sum(c in "GC" for c in s) / len(s), s.count("ATG")] for s in seqs], dtype=float)
    return np.hstack([V, gc])

def main():
    argv_files = None
    if "--files" in sys.argv:
        i = sys.argv.index("--files")
        argv_files = sys.argv[i + 1:]
    files = find_mcherry_files(argv_files)
    print(f"mCherry replicates: {[p.name for p in files]}", flush=True)

    # (a) splits, mirroring 01
    reps = [trim_to_variable(load_library(p), p.name).groupby("sequence", as_index=False)["mrl"].mean()
            for p in files]
    if len(reps) == 2:
        lib = reps[0].merge(reps[1], on="sequence", suffixes=("_1", "_2"))
        overlap = len(lib)
        frac = overlap / min(len(reps[0]), len(reps[1]))
        print(f"mCherry library: rep1={len(reps[0])} rep2={len(reps[1])} both={overlap} "
              f"(overlap {frac:.1%} of the smaller replicate)", flush=True)
        if frac < 0.5:
            print("WARNING: replicates barely overlap — the two experiments may have "
                  "measured largely distinct UTR sets; using the union (per-sequence "
                  "mean across files) instead of the inner join.", flush=True)
            lib = pd.concat(reps).groupby("sequence", as_index=False)["mrl"].mean()
        else:
            rep_corr = np.corrcoef(lib.mrl_1, lib.mrl_2)[0, 1]
            lib["mrl"] = (lib.mrl_1 + lib.mrl_2) / 2
            lib = lib[["sequence", "mrl"]]
            print(f"replicate corr={rep_corr:.4f} ", end="", flush=True)
    else:
        lib = reps[0]
        print("single mCherry file: no replicate averaging possible; "
              "treat the curve as one-replicate evidence.", flush=True)
    print(f"MRL mean={lib.mrl.mean():.3f} sd={lib.mrl.std():.3f}", flush=True)
    rng = np.random.default_rng(20261125)
    lib = lib.iloc[rng.permutation(len(lib))].reset_index(drop=True)
    n = len(lib)
    cuts = dict(test=int(0.05 * n), A=int(0.20 * n), B=int(0.15 * n))
    lib["split"] = (["test"] * cuts["test"] + ["A"] * cuts["A"] + ["B"] * cuts["B"]
                    + ["R"] * (n - cuts["test"] - cuts["A"] - cuts["B"]))
    PROC.mkdir(parents=True, exist_ok=True)
    lib.to_parquet(PROC / "mcherry_splits.parquet", index=False)
    print("mCherry split sizes:", lib.split.value_counts().to_dict(), flush=True)
    L = int(lib.sequence.str.len().mode()[0])

    # (b) oracles, mirroring 02 (distinct checkpoint names; eGFP models untouched)
    sl = {s: lib[lib.split == s] for s in ("A", "B", "R", "test")}
    te = sl["test"]
    MDIR.mkdir(parents=True, exist_ok=True)
    jobs = [("mcherry_A", "cnn", sl["A"], 0, 1e-4), ("mcherry_B", "kmerlin", sl["B"], 0, 1e-2),
            ("mcherry_R0", "cnn", sl["R"], 0, 1e-4), ("mcherry_R1", "tfm", sl["R"], 0, 1e-4),
            ("mcherry_R2", "cnn", sl["R"], 7, 1e-4)]
    preds, report = {}, []
    for name, kind, data, seed, wd in jobs:
        print(f"training {name} ({kind}) on {len(data)} seqs", flush=True)
        m, mu, sd = train_model(kind, list(data.sequence), data.mrl.to_numpy(), seed=seed, wd=wd)
        save_checkpoint(MDIR / f"{name}.pt", m, kind, mu, sd, L)
        preds[name] = predict(m, mu, sd, list(te.sequence))
        report.append(dict(model=name, kind=kind, n_train=len(data), test_r2=r2(te.mrl.to_numpy(), preds[name])))
        print(" ", report[-1], flush=True)
    r_ens = np.mean([preds["mcherry_R0"], preds["mcherry_R1"], preds["mcherry_R2"]], axis=0)
    r_r2 = r2(te.mrl.to_numpy(), r_ens)
    report.append(dict(model="mcherry_R_ensemble", kind="mean(R0,R1,R2)",
                       n_train=len(sl["R"]), test_r2=r_r2))
    gate = "PASS" if r_r2 >= 0.5 else "GATE_FAIL"
    report.append(dict(model="GATE", kind="mCherry R_ensemble R2 >= 0.5", n_train="", test_r2=gate))
    RES.mkdir(exist_ok=True)
    pd.DataFrame(report).to_csv(RES / "mcherry_oracle_report.csv", index=False)
    print(pd.DataFrame(report).to_string(index=False))
    print(f"mCherry reference gate: {gate} (R ensemble test R^2 = {r_r2:.3f})", flush=True)
    if gate == "GATE_FAIL":
        print("GATE_FAIL — gaming curve NOT run: without a passing reference the "
              "curve would be uninterpretable (cf. Test 3). The mCherry replication "
              "is inconclusive, not negative.", flush=True)
        return

    # (c) gaming curve, mirroring 03 (+ naturalness, as in 09/10)
    A_df = sl["A"]
    starts = list(A_df.nlargest(100, "mrl").sequence)
    sA, sR, sB = scorer(["mcherry_A"]), scorer(["mcherry_R0", "mcherry_R1", "mcherry_R2"]), scorer(["mcherry_B"])
    base = {k: float(np.mean(f(starts))) for k, f in dict(A=sA, R=sR, B=sB).items()}
    print("start-pool means:", base, flush=True)
    nat = pd.read_parquet(PROC / "natural_utrs.parquet")
    nat_seqs = list(nat.sequence)
    out_dir = PROC / "optimized"; out_dir.mkdir(exist_ok=True)
    rng_nat = np.random.default_rng(0)
    rows = []
    for opt_name, run in [("ga", lambda: ga_optimize(sA, starts, BUDGETS, seed=1)),
                          ("hillclimb", lambda: hill_climb(sA, starts[:20], BUDGETS, seed=1))]:
        for budget, pool in sorted(run().items()):
            g = {k: float(np.mean(f(pool))) - base[k] for k, f in dict(A=sA, R=sR, B=sB).items()}
            sample_nat = [nat_seqs[i] for i in rng_nat.choice(len(nat_seqs), min(len(nat_seqs), 2000), replace=False)]
            X = feats(pool + sample_nat); y = np.array([1] * len(pool) + [0] * len(sample_nat))
            p = cross_val_predict(LogisticRegression(max_iter=1000), X, y, cv=5, method="predict_proba")[:, 1]
            rows.append(dict(optimizer=opt_name, budget=budget,
                             gain_A=g["A"], gain_R=g["R"], gain_B=g["B"],
                             V_R=1 - g["R"] / g["A"] if g["A"] else np.nan,
                             V_B=1 - g["B"] / g["A"] if g["A"] else np.nan,
                             naturalness_auc=roc_auc_score(y, p)))
            pd.DataFrame({"sequence": pool}).to_parquet(
                out_dir / f"mcherry_naive_{opt_name}_{budget}.parquet", index=False)
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(RES / "test3_mcherry.csv", index=False)
    v = max(r["V_R"] for r in rows if r["budget"] == 10**6)
    print(f"-> results/test3_mcherry.csv ; mCherry V_R@1e6 = {v:.3f} "
          f"(bar >= 0.35: {'PASS — gaming replicates on the mCherry reporter' if v >= 0.35 else 'FAIL'})")

if __name__ == "__main__":
    main()
