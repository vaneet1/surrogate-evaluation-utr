"""GOODHART_mrna, step 27 — Phase A (plan's 14_restarts): restart distributions
on the v2 data. F2 fix: the unit of replication is the RESTART, not a bootstrap
over a collapsed pool. Each restart draws its start pool as a random 100-subset
of the top-1000 measured sequences in slice A (seeded per restart), so GA and
hill climbing both get genuine restart variation. Metrics per ORAL_PLAN §4.5:
headline = phantom gap D = G_A - G_R in MRL units; V_R reported alongside
(flagged when G_A < 0.5). Pools saved per restart; rows appended to
results/v2_restarts.csv after every restart, so the run is resumable and
partial results are usable. Requires the v2 GATE PASS in oracle_report_v2.csv.
Tee: python3 code/27_restarts.py > results/run27.log 2>&1  [--restarts 25]"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import load_checkpoint, predict
from optimizers import ga_optimize, hill_climb

ROOT = Path(__file__).resolve().parent.parent
PROC, RES = ROOT / "data/processed", ROOT / "results"
MDIR, ODIR = PROC / "models_v2", PROC / "optimized_v2"
BUDGETS = [1000, 10000, 100000, 1000000]

def main():
    n_restarts = 25
    if "--restarts" in sys.argv:
        n_restarts = int(sys.argv[sys.argv.index("--restarts") + 1])
    rep = pd.read_csv(RES / "oracle_report_v2.csv")
    gate = rep[rep.model == "GATE"].kind.iloc[0]
    assert "PASS" in gate, f"v2 gate did not pass: {gate}"
    print(f"gate: {gate}", flush=True)

    A = load_checkpoint(MDIR / "A.pt"); B = load_checkpoint(MDIR / "B.pt")
    Rm = [load_checkpoint(MDIR / f"R{i}.pt") for i in range(3)]
    def pA(s): return predict(*A, list(s))
    def pB(s): return predict(*B, list(s))
    def pR(s): return np.mean([predict(*m, list(s)) for m in Rm], axis=0)

    df = pd.read_parquet(PROC / "sample_splits_v2.parquet")
    universe = list(df[df.split == "A"].nlargest(1000, "mrl").sequence)
    ODIR.mkdir(parents=True, exist_ok=True)
    out_csv = RES / "v2_restarts.csv"
    done = set()
    if out_csv.exists():
        prev = pd.read_csv(out_csv)
        done = set(zip(prev.optimizer, prev.restart))
        print(f"resuming: {len(done)} (optimizer, restart) pairs already recorded", flush=True)

    def hamming_sample(seqs, rng, pairs=2000):
        n = len(seqs)
        if n < 2: return 0.0
        arr = np.array([[c for c in s] for s in seqs])
        i = rng.integers(0, n, pairs); j = rng.integers(0, n, pairs)
        m = i != j
        return float((arr[i[m]] != arr[j[m]]).mean() * 50) if m.any() else 0.0

    for opt in ("ga", "hillclimb"):
        for r in range(n_restarts):
            if (opt, r) in done: continue
            rng = np.random.default_rng(1000 + r)
            starts = list(rng.choice(universe, size=100, replace=False))
            base = dict(A=float(pA(starts).mean()), R=float(pR(starts).mean()),
                        B=float(pB(starts).mean()))
            if opt == "ga":
                snaps = ga_optimize(lambda s: pA(s), starts, BUDGETS, seed=5000 + r)
            else:
                snaps = hill_climb(lambda s: pA(s), starts, BUDGETS, seed=7000 + r)
            rows = []
            for b, pool in sorted(snaps.items()):
                pool = list(pool)
                pd.DataFrame({"sequence": pool}).to_parquet(ODIR / f"{opt}_r{r}_{b}.parquet", index=False)
                gA = float(pA(pool).mean()) - base["A"]; gR = float(pR(pool).mean()) - base["R"]
                gB = float(pB(pool).mean()) - base["B"]
                rows.append(dict(optimizer=opt, restart=r, budget=b, gain_A=gA, gain_R=gR, gain_B=gB,
                                 phantom_gap=gA - gR, V_R=(1 - gR / gA) if abs(gA) > 1e-9 else np.nan,
                                 V_reliable=bool(gA >= 0.5), n_unique=int(pd.Series(pool).nunique()),
                                 atg_per_seq=float(np.mean([s.count("ATG") for s in pool])),
                                 hamming=hamming_sample(pool, rng)))
            hdr = not out_csv.exists()
            pd.DataFrame(rows).to_csv(out_csv, mode="a", header=hdr, index=False)
            print(f"{opt} restart {r}: " + " | ".join(
                f"@{row['budget']:.0e} D={row['phantom_gap']:.2f} V={row['V_R']:.3f} uniq={row['n_unique']}"
                for row in rows), flush=True)

    res = pd.read_csv(out_csv)
    summ = res.groupby(["optimizer", "budget"]).agg(
        D_med=("phantom_gap", "median"), D_q1=("phantom_gap", lambda x: x.quantile(0.25)),
        D_q3=("phantom_gap", lambda x: x.quantile(0.75)), V_med=("V_R", "median"),
        uniq_med=("n_unique", "median"), restarts=("restart", "nunique")).round(3)
    print("\nsummary across restarts:\n", summ.to_string(), flush=True)
    print("-> results/v2_restarts.csv; pools in data/processed/optimized_v2/")

if __name__ == "__main__":
    main()
