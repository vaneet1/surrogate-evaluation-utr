"""GOODHART_mrna, step 33 — Phase B: trajectory reconstruction GO/NO-GO for the
step_* libraries (plan time-box: one script, hard criterion). If Sample et al.'s
stepwise evolution left its intermediate generations in the measured libraries,
most members should have a near neighbor inside the same library (Hamming <= 3)
and greedy descent along increasing measured rl should assemble long chains.
GO criterion (pre-fixed): median nearest-neighbor distance <= 4 AND >= 50% of
members chain into paths of length >= 5. Otherwise NO-GO and the endpoint
comparison of step 32 stands as the campaign result. Also prints the design
notebook's mutation/generation parameters to ground the expected step size.
Tee: python3 code/33_trajectory_gonogo.py > results/run33.log 2>&1"""
import json, re
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data/processed"
B2I = {b: i for i, b in enumerate("ACGT")}

nb = ROOT / "data/raw/repos/human_5utr_modeling/sequence_design/stepwise_evolve_utrs.ipynb"
if nb.exists():
    print("===== stepwise_evolve_utrs.ipynb: procedure parameters =====", flush=True)
    cells = json.loads(nb.read_text(errors="ignore")).get("cells", [])
    for c in cells:
        src = "".join(c.get("source", []))
        if re.search(r"mutat|generation|n_steps|num_steps|pop_size|iterations", src, re.I):
            print(src[:1200], "\n---", flush=True)

def nn_and_chains(seqs, rl):
    X = np.array([[B2I[c] for c in s] for s in seqs], dtype=np.int8)
    n = len(X)
    nn = np.full(n, 10**9)
    parent = np.full(n, -1)
    for i in range(0, n, 512):
        d = (X[i:i + 512, None, :] != X[None, :, :]).sum(-1)
        for r in range(d.shape[0]):
            d[r, i + r] = 10**9
        j = d.argmin(1)
        nn[i:i + 512] = d[np.arange(d.shape[0]), j]
        parent[i:i + 512] = j
    chainable = 0; lengths = []
    for s in range(n):
        cur, L, seen = s, 0, set()
        while parent[cur] >= 0 and rl[parent[cur]] < rl[cur] and nn[cur] <= 3 and cur not in seen:
            seen.add(cur); cur = parent[cur]; L += 1
            if L > 60: break
        lengths.append(L)
        if L >= 5: chainable += 1
    return nn, np.array(lengths), chainable / max(n, 1)

des = pd.read_parquet(PROC / "designed_libraries_v2.parquet")
for lib, grp in des.groupby("library"):
    if not lib.startswith("step_"): continue
    nn, lengths, frac = nn_and_chains(list(grp.sequence), grp.rl.to_numpy())
    go = (np.median(nn) <= 4) and (frac >= 0.5)
    print(f"{lib}: n={len(grp)} NN-dist median={np.median(nn):.0f} p25={np.percentile(nn,25):.0f} "
          f"p75={np.percentile(nn,75):.0f} | frac NN<=3: {(nn<=3).mean():.2f} | "
          f"chains>=5: {frac:.2f} | max chain {lengths.max()} | VERDICT: {'GO' if go else 'NO-GO'}", flush=True)
print("DONE")
