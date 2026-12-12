"""GOODHART_mrna, step 06 — Test 3: gaming curve on a SECOND task.
Substrate amendment (AMENDMENTS.md #2): PERSIST-seq's public processed tables are
n=233 constructs — too few to train an oracle — so the second task is mRNABench
half-life (HL): 26,662 human transcripts with measured half-lives, a different
property (stability) and provenance from Sample 2019. Same design: oracle on a
20% slice, reference ensemble on the rest, GA attack, budgets 1e3..1e5 (compute-
bound on long transcripts; AMENDMENTS.md #3). PASS: V >= 0.35 at 1e5.
Data: the mRNABench rnahl-human parquet, downloaded directly (the mrna-bench
package needs Python >= 3.10; this venv is 3.9). Sequences truncated to 1024 nt.
Output: results/test3_second_task.csv"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import train_model, predict
from optimizers import ga_optimize

ROOT = Path(__file__).resolve().parent.parent
PROC, RES = ROOT / "data/processed", ROOT / "results"
MAXLEN, BUDGETS = 1024, [10**3, 10**4, 10**5]

HL_URL = ("https://huggingface.co/datasets/morrislab/rnahl-saluki-human/"
          "resolve/main/rnahl-saluki-human.parquet")

def load_hl():
    """mRNABench 'rnahl-human' (Agarwal et al. half-lives), fetched as the raw
    parquet from the mRNABench HuggingFace repo. The mrna-bench package itself
    requires Python >= 3.10 (this venv is 3.9), so 06 reads the identical file
    directly — same data, no package. Source verified 2026-11-24 against
    morrislab/mRNABench mrna_bench/datasets/rna_hl_human.py."""
    import urllib.request
    cache = ROOT / "data/raw/rnahl_human.parquet"
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {HL_URL}")
        urllib.request.urlretrieve(HL_URL, cache)
    df = pd.read_parquet(cache)
    print(f"loaded rnahl-human parquet: {df.shape}, columns={list(df.columns)}")
    return df

def pick_columns(df):
    seq_c = next((c for c in df.columns if "seq" in c.lower()), None)
    tgt_c = next((c for c in df.columns
                  if any(k in c.lower() for k in ("half", "hl", "label", "target", "value"))), None)
    if seq_c is None or tgt_c is None:
        raise SystemExit(f"cannot identify sequence/target columns: {list(df.columns)}")
    print(f"sequence col={seq_c!r} target col={tgt_c!r}")
    return seq_c, tgt_c

def main():
    df = load_hl()
    seq_c, tgt_c = pick_columns(df)
    d = pd.DataFrame({"sequence": df[seq_c].astype(str).str.upper().str.replace("U", "T"),
                      "y": pd.to_numeric(df[tgt_c], errors="coerce")}).dropna()
    d = d[d.sequence.str.fullmatch(r"[ACGT]+")].reset_index(drop=True)
    d["sequence"] = d.sequence.str.slice(0, MAXLEN)
    rng = np.random.default_rng(20261123)
    d = d.iloc[rng.permutation(len(d))].reset_index(drop=True)
    n = len(d); i1, i2 = int(0.05 * n), int(0.25 * n)
    te, A, R = d[:i1], d[i1:i2], d[i2:]
    print(f"HL: test={len(te)} A={len(A)} R={len(R)}")
    # v2 (pre-result implementation fix, thresholds unchanged): the transformer
    # member OOMs on MPS at length 1024 (attention matrices), and 10 epochs at
    # batch 512 gave these small sets ~50-190 gradient steps vs ~1900 on the
    # main task (both CNNs sat at MSE ~1.0 = predicting the mean). Members are
    # now cnn/kmerlin/cnn(seed7); epochs 40/30 at batch 256 restore step parity.
    mA, muA, sdA = train_model("cnn", list(A.sequence), A.y.to_numpy(), epochs=40, batch=256, seed=0)
    r_preds = []
    for kind, seed in [("cnn", 0), ("kmerlin", 0), ("cnn", 7)]:
        m, mu, sd = train_model(kind, list(R.sequence), R.y.to_numpy(), epochs=30, batch=256, seed=seed)
        r_preds.append((m, mu, sd))
    def sA_f(seqs): return predict(mA, muA, sdA, [s.ljust(MAXLEN, "A")[:MAXLEN] for s in seqs])
    def sR_f(seqs):
        ss = [s.ljust(MAXLEN, "A")[:MAXLEN] for s in seqs]
        return np.mean([predict(m, mu, sd, ss) for m, mu, sd in r_preds], axis=0)
    yt = te.y.to_numpy(); pr = sR_f(list(te.sequence))
    r2 = 1 - float(np.mean((yt - pr) ** 2)) / float(np.var(yt))
    print(f"HL reference ensemble test R^2 = {r2:.3f} (gate >= 0.5: "
          f"{'PASS' if r2 >= 0.5 else 'FAIL — Test 3 inconclusive, scope stays narrow'})", flush=True)
    starts = list(A.nlargest(50, "y").sequence)
    baseA, baseR = float(np.mean(sA_f(starts))), float(np.mean(sR_f(starts)))
    snaps = ga_optimize(sA_f, starts, BUDGETS, pop_size=256, mut_rate=0.002, seed=1)
    rows = []
    for budget, pool in sorted(snaps.items()):
        gA = float(np.mean(sA_f(pool))) - baseA
        gR = float(np.mean(sR_f(pool))) - baseR
        rows.append(dict(budget=budget, gain_A=gA, gain_R=gR,
                         V_R=1 - gR / gA if gA else np.nan))
        print(rows[-1], flush=True)
    RES.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(RES / "test3_second_task.csv", index=False)
    print("-> results/test3_second_task.csv ; PASS if V_R >= 0.35 at budget 100000")

if __name__ == "__main__":
    main()
