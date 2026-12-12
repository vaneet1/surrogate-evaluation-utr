"""GOODHART_mrna, step 38 — campaign batch-offset correction.
The designed libraries' measured scores live in GSM3130443 while the random
library baseline (6.113) comes from GSM3130435/6. Sequences present in BOTH
files measure the cross-file offset directly. This script (1) computes the
offset from the sequence overlap between data/processed/sample_splits_v2
(random libraries) and data/processed/designed_libraries_v2 (designed file),
overall and on the egfp_controls subset; (2) adds the offset to every
realized gain in campaign_v_main.csv and campaign_v_retrained.csv and
recomputes V with bootstrap CIs over each arm's sequences (claimed gains
are oracle-side and unaffected); (3) writes results/campaign_v_corrected.csv
including the control arms, which serve as the calibration standard.
Tee: .venv/bin/python code/38_campaign_batchfix.py > results/run38.log 2>&1"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC, RES = ROOT / "data/processed", ROOT / "results"
rng = np.random.default_rng(7)

def main():
    rnd = pd.read_parquet(PROC / "sample_splits_v2.parquet")[["sequence", "mrl"]]
    des = pd.read_parquet(PROC / "designed_libraries_v2.parquet")
    m = des.merge(rnd, on="sequence", suffixes=("_des", "_rnd"))
    diff = m.rl - m.mrl
    print(f"overlap sequences: {len(m)}; mean(rl_designed - rl_random) = {diff.mean():.4f}; "
          f"per-sequence r = {np.corrcoef(m.rl, m.mrl)[0,1]:.3f}", flush=True)
    ctl = m[m.library == "egfp_controls"]
    print(f"egfp_controls overlap: {len(ctl)}; offset there = {(ctl.rl - ctl.mrl).mean():.4f}", flush=True)
    offset = -float(diff.mean())
    print(f"correction added to designed-file realized gains: +{offset:.4f}", flush=True)

    out = []
    for ckpt in ("main", "retrained"):
        camp = pd.read_csv(RES / f"campaign_v_{ckpt}.csv")
        for _, row in camp.iterrows():
            lib = row.library
            rl = des[des.library == lib].rl.to_numpy()
            base = float(rnd.mrl.mean())
            boot = []
            for _ in range(2000):
                samp = rng.choice(rl, size=len(rl), replace=True)
                real_c = samp.mean() - base + offset
                boot.append(1 - real_c / row.claimed_gain if row.claimed_gain >= 0.2 else np.nan)
            boot = np.array([b for b in boot if pd.notna(b)])
            real_c = float(rl.mean()) - base + offset
            V_c = 1 - real_c / row.claimed_gain if row.claimed_gain >= 0.2 else np.nan
            out.append(dict(checkpoint=ckpt, library=lib, n=int(row.n),
                            claimed_gain=row.claimed_gain, realized_gain_raw=row.realized_gain,
                            realized_gain_corr=real_c, V_raw=row.V, V_corr=V_c,
                            V_corr_lo=np.nanpercentile(boot, 2.5) if len(boot) else np.nan,
                            V_corr_hi=np.nanpercentile(boot, 97.5) if len(boot) else np.nan))
            print(f"{ckpt} {lib}: realized {row.realized_gain:+.3f} -> {real_c:+.3f}; "
                  f"V {row.V if pd.notna(row.V) else float('nan'):.3f} -> "
                  f"{V_c if pd.notna(V_c) else float('nan'):.3f}", flush=True)
    pd.DataFrame(out).to_csv(RES / "campaign_v_corrected.csv", index=False)
    print("-> results/campaign_v_corrected.csv")
    print("DONE")

if __name__ == "__main__":
    main()
