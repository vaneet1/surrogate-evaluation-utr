"""Step 60 - extend the reference-landscape calibration to further
transcription factors, using the identical protocol of code/40 so the rows are
directly comparable. Appends to results/jbhi/sweep_extra.csv.

Run one task-seed per invocation: python3 code/60_more_tasks.py --job i
"""
import argparse
from importlib import import_module
from pathlib import Path
import pandas as pd
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
S40 = import_module("40_shared_error_sweep")
RES = ROOT / "results/jbhi"
TFS = ["ARX_REF_R1", "BCL6_REF_R1", "EGR2_REF_R1", "FOXC1_REF_R1", "GFI1_REF_R1", "HOXD13_REF_R1"]
SEEDS = (0, 1)


def jobs():
    return [dict(kind="tf", tf=t, seed=s, name="TFBind8-" + t.split("_")[0], L=8, A=4)
            for t in TFS for s in SEEDS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", type=int)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    J = jobs()
    if a.list:
        for i, j in enumerate(J):
            print(i, j["name"], "seed", j["seed"])
        return
    rows = S40.run_job(J[a.job])
    f = RES / "sweep_extra.csv"
    pd.DataFrame(rows).to_csv(f, mode="a", header=not f.exists(), index=False)
    print(f"appended {len(rows)} rows for {J[a.job]['name']} seed {J[a.job]['seed']}")


if __name__ == "__main__":
    main()
