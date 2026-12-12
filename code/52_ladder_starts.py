"""Step 52 - starting-pool audit for the ladder (reviewer 4.4).

Confirms that every rung uses the same starting universe, reports the measured
and predicted baselines at each rung, and measures the one real asymmetry: how
much of the starting pool falls inside each rung's own training subset.
Writes results/jbhi/tab_starts.csv.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from models import load_checkpoint, predict          # noqa: E402
torch.set_num_threads(4)
PROC, OUT = ROOT / "data/processed", ROOT / "results/jbhi"
RUNGS = [5000, 20000, 50000, 85704]

sp = pd.read_parquet(PROC / "sample_splits_v2.parquet")
poolAB = sp[sp.split.isin(["A", "B"])].reset_index(drop=True)
perm = np.random.default_rng(20261201).permutation(len(poolAB))
top1000 = sp[sp.split == "A"].nlargest(1000, "mrl")
starts = {r: list(top1000.sequence.iloc[np.random.default_rng(1000 + r).choice(1000, 100, replace=False)])
          for r in range(5)}
allstarts = sorted({s for v in starts.values() for s in v})
print(f"starting universe: 1000 sequences, identical for every rung and seed")
print(f"distinct sequences used across the 5 restarts: {len(allstarts)}")
meas = sp.set_index("sequence").mrl
print(f"measured mean of the starting universe: {top1000.mrl.mean():.3f} "
      f"(library mean {sp.mrl.mean():.3f})")

refs = [load_checkpoint(PROC / f"models_v2/R{i}.pt") for i in range(3)]
rows = []
for rung in RUNGS:
    sub = set(poolAB.iloc[perm[:rung]].sequence)
    nm = "full" if rung == 85704 else str(rung)
    for seed in range(5):
        ck = (PROC / "ladder" / f"victim_{nm}.pt") if seed == 0 else (PROC / "ladder_ms" / f"victim_{rung}_s{seed}.pt")
        if not ck.exists():
            continue
        m, mu, sd = load_checkpoint(ck)
        for r in range(5):
            S = starts[r]
            inside = np.mean([s in sub for s in S])
            fbar = float(meas.loc[S].mean())
            abar = float(predict(m, mu, sd, S).mean())
            rbar = float(np.mean([predict(mm, m2, s2, S) for mm, m2, s2 in refs], axis=0).mean())
            rows.append(dict(rung=rung, victim_seed=seed, restart=r, frac_start_in_train=inside,
                             measured_P0=fbar, victim_P0=abar, evaluator_P0=rbar))
t = pd.DataFrame(rows)
t.to_csv(OUT / "tab_starts.csv", index=False)
print()
print(t.groupby("rung").agg(frac_in_train=("frac_start_in_train", "mean"),
                            measured_P0=("measured_P0", "mean"),
                            victim_P0=("victim_P0", "mean"),
                            evaluator_P0=("evaluator_P0", "mean"),
                            victim_P0_sd=("victim_P0", "std")).round(3).to_string())
