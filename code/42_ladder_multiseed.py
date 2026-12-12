"""GOODHART_mrna, step 42 — multi-seed ladder (robustness for script 35).
Script 35 trained ONE victim per rung, so its rung-to-rung differences mix
the rung effect with victim-seed variance. This script trains victim seeds
1-4 at every rung (5k / 20k / 50k / full 85,704, nested subsets, permutation
seed 20261201 as in 35) and runs 5 restarts per optimizer per victim, with
the same frozen script-26 evaluator ensemble and the same start pools
(rng 1000+r) as scripts 27/35. Resumable: finished (rung, seed, optimizer,
restart) cells are skipped. Output: results/v2_ladder_ms.csv, pools and
victim checkpoints under data/processed/ladder_ms/.
Tee: .venv/bin/python code/42_ladder_multiseed.py > results/run42.log 2>&1"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import train_model, predict, save_checkpoint, load_checkpoint
from optimizers import ga_optimize, hill_climb

ROOT = Path(__file__).resolve().parent.parent
PROC, RES = ROOT / "data/processed", ROOT / "results"
OUT = PROC / "ladder_ms"; OUT.mkdir(exist_ok=True)
BUDGETS = [1000, 10000, 100000, 1000000]
RUNGS = [5000, 20000, 50000, 85704]
SEEDS = [1, 2, 3, 4]
RESTARTS = range(5)

def main():
    sp = pd.read_parquet(PROC / "sample_splits_v2.parquet")
    poolAB = sp[sp.split.isin(["A", "B"])].reset_index(drop=True)
    test = sp[sp.split == "test"]
    perm = np.random.default_rng(20261201).permutation(len(poolAB))
    Rm = [load_checkpoint(PROC / f"models_v2/R{i}.pt") for i in range(3)]
    scR = lambda seqs: np.mean([predict(*m, list(seqs)) for m in Rm], axis=0)
    A = sp[sp.split == "A"]; top1000 = A.nlargest(1000, "mrl")
    starts_by_r = {}
    for r in RESTARTS:
        rng = np.random.default_rng(1000 + r)
        starts_by_r[r] = list(top1000.sequence.iloc[rng.choice(1000, size=100, replace=False)])

    rows_path = RES / "v2_ladder_ms.csv"
    done = set()
    if rows_path.exists():
        prev = pd.read_csv(rows_path)
        done = set(zip(prev.rung, prev.victim_seed, prev.optimizer, prev.restart))
    rows = []
    for rung in RUNGS:
        sub = poolAB.iloc[perm[:rung]]
        for vs in SEEDS:
            ck = OUT / f"victim_{rung}_s{vs}.pt"
            if ck.exists():
                vm, vmu, vsd = load_checkpoint(ck)
            else:
                vm, vmu, vsd = train_model("cnn", list(sub.sequence), sub.mrl.to_numpy(), seed=vs, wd=1e-4)
                save_checkpoint(ck, vm, "cnn", vmu, vsd, 50)
            pT = predict(vm, vmu, vsd, list(test.sequence))
            r2 = 1 - float(np.mean((pT - test.mrl.to_numpy()) ** 2) / np.var(test.mrl.to_numpy()))
            print(f"rung {rung} seed {vs}: victim test R2 = {r2:.3f}", flush=True)
            scA = lambda seqs: predict(vm, vmu, vsd, list(seqs))
            for opt_name, opt, oseed in (("ga", ga_optimize, 5000), ("hillclimb", hill_climb, 7000)):
                for r in RESTARTS:
                    if (rung, vs, opt_name, r) in done: continue
                    starts = starts_by_r[r]
                    bA = float(scA(starts).mean()); bR = float(scR(starts).mean())
                    pools = opt(scA, starts, BUDGETS, seed=oseed + r)
                    for B, pool in pools.items():
                        pool = list(pool)
                        pd.DataFrame({"sequence": pool}).to_parquet(OUT / f"{rung}_s{vs}_{opt_name}_r{r}_{B}.parquet")
                        gA = float(scA(pool).mean()) - bA; gR = float(scR(pool).mean()) - bR
                        rows.append(dict(rung=rung, victim_seed=vs, victim_r2=r2, optimizer=opt_name,
                                         restart=r, budget=B, gain_A=gA, gain_R=gR, phantom_gap=gA - gR,
                                         V_R=1 - gR / gA if gA >= 0.5 else np.nan,
                                         n_unique=len(set(pool))))
                    print(f"rung {rung} s{vs} {opt_name} r{r}: done", flush=True)
                    pd.DataFrame(rows).to_csv(RES / "v2_ladder_ms_new.csv", index=False)
    allr = rows
    if rows_path.exists():
        allr = pd.read_csv(rows_path).to_dict("records") + rows
    pd.DataFrame(allr).to_csv(rows_path, index=False)
    df = pd.DataFrame(allr)
    print("\nmedian phantom gap at 1e6 by rung (over victim seeds x restarts):")
    print(df[df.budget == 1000000].groupby(["rung", "optimizer"]).phantom_gap.median().round(3).to_string())
    print("-> results/v2_ladder_ms.csv")
    print("DONE")

if __name__ == "__main__":
    main()
