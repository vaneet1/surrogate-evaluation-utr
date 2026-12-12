"""Step 54 - corrected analysis of the published design campaign.

Three corrections to the earlier analysis.
(1) The claim is computed with evolution_model.hdf5, which the authors' README
    names as the network used by the genetic algorithm. The retrained
    counterpart is reported separately, since it was refitted using measurements
    of the designed libraries and cannot represent a design-time claim.
(2) Between-experiment calibration is estimated from molecules measured in both
    experiments, with an affine fit so that a pure offset is testable, selected
    on one half of the matched set and verified on the other.
(3) The target libraries aim at a range of target loads rather than at maximal
    load, so the estimand is the optimism of the design model, the difference
    between its calibrated prediction and the measurement, reported per target.
Writes results/jbhi/tab_campaign_v2.csv and tab_batch.csv.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from importlib import import_module                     # noqa: E402
P53 = import_module("53_port_evolution")
GEO, PROC, OUT = ROOT / "data/raw/geo", ROOT / "data/processed", ROOT / "results/jbhi"
SM = ROOT / "data/raw/repos/human_5utr_modeling/modeling/saved_models"
torch.set_num_threads(4)
rng = np.random.default_rng(0)


def load_designed():
    d = pd.read_csv(GEO / "GSM3130443_designed_library.csv.gz", compression="gzip", low_memory=False)
    d["sequence"] = d.utr.astype(str).str.upper().str.replace("U", "T").str[:50]
    d["target"] = pd.to_numeric(d.info1, errors="coerce")
    return d[d.sequence.str.fullmatch(r"[ACGT]{50}")]


def main():
    port = json.load(open(OUT / "evolution_port.json"))
    des = load_designed()
    rand = pd.read_parquet(PROC / "sample_splits_v2.parquet")

    # ---- between-experiment calibration from matched molecules ----
    mm = des.merge(rand[["sequence", "mrl"]], on="sequence", suffixes=("_d", "_r"))
    mm = mm.dropna(subset=["rl", "mrl"])
    idx = rng.permutation(len(mm))
    fit, ver = mm.iloc[idx[: len(idx) // 2]], mm.iloc[idx[len(idx) // 2:]]
    b, a = np.polyfit(fit.mrl.to_numpy(), fit.rl.to_numpy(), 1)
    off_fit = float((fit.rl - fit.mrl).mean())
    resid_affine = ver.rl.to_numpy() - (a + b * ver.mrl.to_numpy())
    resid_offset = ver.rl.to_numpy() - (ver.mrl.to_numpy() + off_fit)
    boot = [np.mean(rng.choice(fit.rl.to_numpy() - fit.mrl.to_numpy(), len(fit))) for _ in range(2000)]
    print(f"matched molecules: {len(mm)} (fit {len(fit)}, verification {len(ver)})")
    print(f"affine fit on matched set: slope {b:.4f}, intercept {a:.4f}")
    print(f"pure offset estimate {off_fit:.4f} MRL units, 95% interval "
          f"[{np.percentile(boot,2.5):.4f}, {np.percentile(boot,97.5):.4f}]")
    print(f"verification RMSE: affine {np.sqrt((resid_affine**2).mean()):.4f}, "
          f"offset-only {np.sqrt((resid_offset**2).mean()):.4f}")
    pd.DataFrame([dict(n_matched=len(mm), slope=b, intercept=a, offset=off_fit,
                       offset_lo=float(np.percentile(boot, 2.5)), offset_hi=float(np.percentile(boot, 97.5)),
                       rmse_affine=float(np.sqrt((resid_affine ** 2).mean())),
                       rmse_offset=float(np.sqrt((resid_offset ** 2).mean())))]).to_csv(OUT / "tab_batch.csv", index=False)

    # measurements of the designed experiment put on the random-experiment scale
    des = des.copy()
    des["measured"] = des.rl - off_fit

    rows = []
    for name in ("evolution_model", "retrained_evolution_model"):
        fwd, L = P53.build(SM / f"{name}.hdf5")
        cfg = port[name]
        ctx = "ATGGGCGAA"[: L - 50] if cfg["context"] == "flank" else ""
        sl, ic = cfg["affine_slope"], cfg["affine_intercept"]
        for lib, g in des.groupby("library"):
            if not lib.startswith("target"):
                continue
            for tgt, gg in g.groupby("target"):
                if len(gg) < 50:
                    continue
                with torch.no_grad():
                    p = fwd(P53.encode(list(gg.sequence), cfg["channel_order"], L, ctx)).numpy()
                pred = sl * p + ic
                meas = gg.measured.to_numpy()
                gap = pred.mean() - meas.mean()
                bs = [np.mean(pred[i]) - np.mean(meas[i])
                      for i in (rng.integers(0, len(gg), len(gg)) for _ in range(1000))]
                rows.append(dict(checkpoint=name, library=lib, target=float(tgt), n=len(gg),
                                 predicted=float(pred.mean()), measured=float(meas.mean()),
                                 optimism=float(gap), lo=float(np.percentile(bs, 2.5)),
                                 hi=float(np.percentile(bs, 97.5))))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "tab_campaign_v2.csv", index=False)
    print()
    e = t[t.checkpoint == "evolution_model"]
    print("design-time model (evolution_model): optimism = calibrated prediction minus measurement")
    print(e.pivot_table(index="target", columns="library", values="optimism").round(2).to_string())
    print()
    print("pooled over libraries, by target:")
    print(e.groupby("target").agg(n=("n", "sum"), predicted=("predicted", "mean"),
                                  measured=("measured", "mean"), optimism=("optimism", "mean")).round(3).to_string())


if __name__ == "__main__":
    main()
