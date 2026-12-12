"""Step 64 - concatenate the per-job parts written by steps 58 and 59.

Steps 58 and 59 write one file per job into results/jbhi/parts/ rather than
appending to a shared CSV, so that jobs may run concurrently and a re-run of a
single job replaces only its own rows. This step merges the parts into the five
sweep files that 55_consolidate_v2.py reads.

Run after all 24 jobs of 58 and 59 have finished:

    python3 code/64_concat_parts.py            # merge, refusing a partial set
    python3 code/64_concat_parts.py --allow-partial
"""
import argparse
import re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results/jbhi"
PARTS = RES / "parts"
EXPECTED = 24
SWEEPS = ("controls", "audit", "overlap", "audit_full", "audit_batch")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-partial", action="store_true",
                    help="merge even when fewer than 24 jobs are present")
    a = ap.parse_args()
    if not PARTS.is_dir():
        print(f"no parts directory at {PARTS}; nothing to merge")
        return
    for nm in SWEEPS:
        files = sorted(PARTS.glob(f"sweep_{nm}__job*.csv"))
        if not files:
            continue
        jobs = sorted({int(re.search(r"job(\d+)", f.name).group(1)) for f in files})
        if len(jobs) != EXPECTED and not a.allow_partial:
            missing = [j for j in range(EXPECTED) if j not in jobs]
            print(f"sweep_{nm}: {len(jobs)}/{EXPECTED} jobs, missing {missing}; "
                  f"not merged (pass --allow-partial to override)")
            continue
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        out = RES / f"sweep_{nm}.csv"
        df.to_csv(out, index=False)
        print(f"sweep_{nm}: merged {len(jobs)} jobs, {len(df)} rows -> {out.name}")


if __name__ == "__main__":
    main()
