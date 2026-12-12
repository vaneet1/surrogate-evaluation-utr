"""GOODHART_mrna, step 39 — mechanical figure data. Prints pgfplots
coordinate lists generated directly from the result CSVs (distinct points
only: exact duplicate rows from saturated optimizers are dropped, NaN rows
dropped), plus the restart-median table behind Figure 2 and per-rung
gain_A / gain_R medians for the ladder text. Nothing is hand-entered.
Tee: .venv/bin/python code/39_figures_data.py > results/run39.log 2>&1"""
from pathlib import Path
import pandas as pd

RES = Path(__file__).resolve().parent.parent / "results"

def coords(df):
    d = df.dropna(subset=["V_R", "V_true"]).drop_duplicates(subset=["V_R", "V_true"])
    return " ".join(f"({r.V_R:.3f},{r.V_true:.3f})" for r in d.itertuples())

def main():
    nk = pd.read_csv(RES / "exact_calibration.csv")
    tf = pd.read_csv(RES / "exact_calibration_tfbind.csv")
    het = pd.read_csv(RES / "exact_calibration_hetref.csv")
    print("FIG1_NK_CNN:", coords(nk))
    print("FIG1_TFBIND_CNN:", coords(tf))
    print("FIG1_NK_HET:", coords(het[het.reference == "het"]))
    r = pd.read_csv(RES / "v2_restarts.csv")
    for opt in ("ga", "hillclimb"):
        med = r[r.optimizer == opt].groupby("budget").phantom_gap.median()
        print(f"FIG2_{opt.upper()}:", " ".join(f"({int(b)},{v:.3f})" for b, v in med.items()))
    lad = pd.read_csv(RES / "v2_ladder.csv")
    print("\nladder medians at 1e6 (gain_A, gain_R, D, V):")
    print(lad[lad.budget == 1000000].groupby(["rung", "optimizer"])[["gain_A", "gain_R", "phantom_gap", "V_R"]]
          .median().round(3).to_string())
    print("DONE")

if __name__ == "__main__":
    main()
