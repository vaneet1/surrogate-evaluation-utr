"""GOODHART_mrna, step 35 — Phase C (Pillar 2): the oracle-quality ladder.
Question: as the victim oracle gets better (more training data, higher
held-out R^2), does the phantom gap at fixed optimization budget fall, and
at what rate? The evaluator is FIXED throughout: the script-26 reference
ensemble (models_v2 R0-R2, test R^2 0.821), trained on the R slice, which no
ladder victim ever sees. Victim pool = A + B slices (85,704 sequences,
disjoint from R and from test). Rungs are NESTED subsets of the pool
(5k, 20k, 50k, full 85,704) drawn with one fixed seed, so each rung's
victim is trained on a superset of the previous rung's data. Victim recipe
is script 26's (CNN, seed 0, wd 1e-4, 15 epochs). Per rung: victim test R^2,
then GA + hill-climbing restart distributions exactly as in script 27
(10 restarts per optimizer; start pool = random 100-subset of the top-1000
measured in A, rng 1000+r, so restarts are PAIRED across rungs; optimizer
seeds 5000+r / 7000+r; budgets 1e3-1e6). Per row: gain_A, gain_R, phantom
gap Delta, V_R, n_unique, plus two design-time error scales on the pool:
resid_sd = sd of (victim - reference) predictions across pool members, and
ens_sd = mean per-sequence sd across the three reference members.
Resumable per (rung, optimizer, restart); victim checkpoints are cached in
data/processed/ladder/. Rows -> results/v2_ladder.csv.
Tee: .venv/bin/python code/35_oracle_ladder.py > results/run35.log 2>&1"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import train_model, load_checkpoint, predict, save_checkpoint
from optimizers import ga_optimize, hill_climb

ROOT = Path(__file__).resolve().parent.parent
PROC, RES = ROOT / "data/processed", ROOT / "results"
MDIR = PROC / "models_v2"
LDIR = PROC / "ladder"
BUDGETS = [1000, 10000, 100000, 1000000]
RUNGS = [5000, 20000, 50000, None]  # None = full victim pool
N_RESTARTS = 10

def r2(y, p):
    return 1 - float(np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))

def main():
    df = pd.read_parquet(PROC / "sample_splits_v2.parquet")
    pool_df = pd.concat([df[df.split == "A"], df[df.split == "B"]]).reset_index(drop=True)
    te = df[df.split == "test"]
    universe = list(df[df.split == "A"].nlargest(1000, "mrl").sequence)
    print(f"victim pool: {len(pool_df)} sequences (A+B); test: {len(te)}", flush=True)

    Rm = [load_checkpoint(MDIR / f"R{i}.pt") for i in range(3)]
    def pR(s): return np.mean([predict(*m, list(s)) for m in Rm], axis=0)
    def pR_members(s): return np.array([predict(*m, list(s)) for m in Rm])

    order = np.random.default_rng(20261201).permutation(len(pool_df))
    LDIR.mkdir(parents=True, exist_ok=True)
    out_csv = RES / "v2_ladder.csv"
    done = set()
    if out_csv.exists():
        prev = pd.read_csv(out_csv)
        done = set(zip(prev.rung, prev.optimizer, prev.restart))
        print(f"resuming: {len(done)} (rung, optimizer, restart) triples recorded", flush=True)

    for rung in RUNGS:
        n_train = len(pool_df) if rung is None else rung
        tag = "full" if rung is None else str(rung)
        ckpt = LDIR / f"victim_{tag}.pt"
        sub = pool_df.iloc[order[:n_train]]
        if ckpt.exists():
            V = load_checkpoint(ckpt)
            print(f"rung {tag}: loaded cached victim ({n_train} train)", flush=True)
        else:
            print(f"rung {tag}: training victim on {n_train} sequences", flush=True)
            m, mu, sd = train_model("cnn", list(sub.sequence), sub.mrl.to_numpy(), seed=0, wd=1e-4)
            save_checkpoint(ckpt, m, "cnn", mu, sd, 50)
            V = (m, mu, sd)
        def pA(s, V=V): return predict(*V, list(s))
        vr2 = r2(te.mrl.to_numpy(), pA(list(te.sequence)))
        print(f"rung {tag}: victim test R2 = {vr2:.3f}", flush=True)

        for opt in ("ga", "hillclimb"):
            for r in range(N_RESTARTS):
                if (tag, opt, r) in done: continue
                rng = np.random.default_rng(1000 + r)
                starts = list(rng.choice(universe, size=100, replace=False))
                baseA = float(pA(starts).mean()); baseR = float(pR(starts).mean())
                if opt == "ga":
                    snaps = ga_optimize(lambda s: pA(s), starts, BUDGETS, seed=5000 + r)
                else:
                    snaps = hill_climb(lambda s: pA(s), starts, BUDGETS, seed=7000 + r)
                rows = []
                for b, pool in sorted(snaps.items()):
                    pool = list(pool)
                    pd.DataFrame({"sequence": pool}).to_parquet(
                        LDIR / f"{tag}_{opt}_r{r}_{b}.parquet", index=False)
                    pa, pr = pA(pool), pR(pool)
                    gA = float(pa.mean()) - baseA; gR = float(pr.mean()) - baseR
                    rows.append(dict(rung=tag, n_train=n_train, victim_test_r2=vr2,
                                     optimizer=opt, restart=r, budget=b, gain_A=gA, gain_R=gR,
                                     phantom_gap=gA - gR,
                                     V_R=(1 - gR / gA) if abs(gA) > 1e-9 else np.nan,
                                     V_reliable=bool(gA >= 0.5),
                                     n_unique=int(pd.Series(pool).nunique()),
                                     resid_sd=float(np.std(pa - pr)),
                                     ens_sd=float(pR_members(pool).std(axis=0).mean())))
                hdr = not out_csv.exists()
                pd.DataFrame(rows).to_csv(out_csv, mode="a", header=hdr, index=False)
                print(f"rung {tag} {opt} restart {r}: " + " | ".join(
                    f"@{row['budget']:.0e} D={row['phantom_gap']:.2f} V={row['V_R']:.3f}"
                    for row in rows), flush=True)

    res = pd.read_csv(out_csv)
    summ = res.groupby(["rung", "optimizer", "budget"]).agg(
        victim_r2=("victim_test_r2", "first"), D_med=("phantom_gap", "median"),
        V_med=("V_R", "median"), resid_med=("resid_sd", "median")).round(3)
    print("\nladder summary:\n", summ.to_string(), flush=True)
    print("-> results/v2_ladder.csv; pools + victim checkpoints in data/processed/ladder/")
    print("DONE")

if __name__ == "__main__":
    main()
