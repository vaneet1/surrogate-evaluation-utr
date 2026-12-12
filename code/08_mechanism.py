"""GOODHART_mrna, step 08 — paper strengthening: WHAT does the optimizer exploit?
Pure sequence analysis (no models) of natural UTRs vs the start pool vs each
saved optimized pool: GC, uORF (ATG) count, homopolymer runs, position-wise
base composition, and 5-mer log-odds enrichment vs natural. Outputs:
results/mechanism_features.csv, results/mechanism_positions.csv,
results/mechanism_kmers.json (top enriched/depleted 5-mers per pool)."""
import sys, json
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parent.parent
PROC, RES = ROOT / "data/processed", ROOT / "results"
K = 5

def kmers(seqs, k=K):
    c = Counter()
    for s in seqs:
        for i in range(len(s) - k + 1):
            c[s[i:i + k]] += 1
    return c

def maxrun(s):
    best = cur = 1
    for a, b in zip(s, s[1:]):
        cur = cur + 1 if a == b else 1
        best = max(best, cur)
    return best

def feats(name, seqs):
    arr = np.array([[c for c in s] for s in seqs])
    return dict(pool=name, n=len(seqs),
                gc=float(np.mean([(s.count("G") + s.count("C")) / len(s) for s in seqs])),
                atg_per_seq=float(np.mean([s.count("ATG") for s in seqs])),
                frac_with_atg=float(np.mean(["ATG" in s for s in seqs])),
                max_run=float(np.mean([maxrun(s) for s in seqs])),
                frac_A=float((arr == "A").mean()), frac_C=float((arr == "C").mean()),
                frac_G=float((arr == "G").mean()), frac_T=float((arr == "T").mean()))

def main():
    nat = list(pd.read_parquet(PROC / "natural_utrs.parquet").sequence)
    rng = np.random.default_rng(0)
    nat_s = list(rng.choice(nat, size=min(20000, len(nat)), replace=False))
    df = pd.read_parquet(PROC / "sample_splits.parquet")
    groups = [("natural", nat_s),
              ("starts_top100_A", list(df[df.split == "A"].nlargest(100, "mrl").sequence))]
    for p in sorted((PROC / "optimized").glob("*.parquet")):
        groups.append((p.stem, list(pd.read_parquet(p).sequence)))
    rows, pos_rows, kmer_out = [], [], {}
    nat_c = kmers(nat_s); nat_tot = sum(nat_c.values())
    vocab = set(nat_c)
    for name, seqs in groups:
        rows.append(feats(name, seqs))
        arr = np.array([[c for c in s] for s in seqs if len(s) == 50])
        if len(arr):
            for j in range(arr.shape[1]):
                pos_rows.append(dict(pool=name, pos=j,
                                     **{b: float((arr[:, j] == b).mean()) for b in "ACGT"}))
        if name not in ("natural", "starts_top100_A"):
            c = kmers(seqs); tot = sum(c.values())
            lo = {k: np.log2(((c.get(k, 0) + 0.5) / tot) / ((nat_c.get(k, 0) + 0.5) / nat_tot))
                  for k in vocab}
            top = sorted(lo.items(), key=lambda kv: -kv[1])[:10]
            bot = sorted(lo.items(), key=lambda kv: kv[1])[:10]
            kmer_out[name] = dict(enriched=top, depleted=bot)
            print(name, "enriched:", [k for k, _ in top[:5]], "depleted:", [k for k, _ in bot[:5]], flush=True)
    RES.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(RES / "mechanism_features.csv", index=False)
    pd.DataFrame(pos_rows).to_csv(RES / "mechanism_positions.csv", index=False)
    (RES / "mechanism_kmers.json").write_text(json.dumps(kmer_out, indent=1))
    print("-> results/mechanism_features.csv, mechanism_positions.csv, mechanism_kmers.json")

if __name__ == "__main__":
    main()
