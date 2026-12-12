"""Step 62 - independent re-derivation of the campaign numbers.

Shares no code with code/53 or code/54. The weights are read by explicit
dataset paths rather than by a visitor, the forward pass is written with
numpy rather than torch, the one-hot order and flank are taken as given and
re-checked, and the calibration is recomputed with a different split of the
matched molecules. Agreement with results/jbhi/tab_campaign_v2.csv is the test.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import h5py

ROOT = Path(__file__).resolve().parent.parent
GEO = ROOT / "data/raw/geo"
SM = ROOT / "data/raw/repos/human_5utr_modeling/modeling/saved_models"
OUT = ROOT / "results/jbhi"
FLANK4 = "ATGG"


def relu(x):
    return np.maximum(x, 0.0)


def conv1d_valid(x, W, b):
    """x (n, L, C_in); W (k, C_in, C_out) in Keras layout."""
    k, cin, cout = W.shape
    n, L, _ = x.shape
    o = np.zeros((n, L - k + 1, cout), dtype=np.float64)
    for t in range(L - k + 1):
        o[:, t, :] = np.tensordot(x[:, t:t + k, :], W, axes=([1, 2], [0, 1]))
    return o + b


def load_evolution(path):
    with h5py.File(path, "r") as f:
        g = f["model_weights"]
        W1 = np.asarray(g["convolution1d_1/convolution1d_1_W:0"])
        b1 = np.asarray(g["convolution1d_1/convolution1d_1_b:0"])
        W2 = np.asarray(g["convolution1d_2/convolution1d_2_W:0"])
        b2 = np.asarray(g["convolution1d_2/convolution1d_2_b:0"])
        D1 = np.asarray(g["dense_1/dense_1_W:0"]); d1 = np.asarray(g["dense_1/dense_1_b:0"])
        D2 = np.asarray(g["dense_2/dense_2_W:0"]); d2 = np.asarray(g["dense_2/dense_2_b:0"])
    W1 = W1[:, 0, :, :] if W1.ndim == 4 else W1
    W2 = W2[:, 0, :, :] if W2.ndim == 4 else W2

    def fwd(seqs):
        order = "ACGT"
        n = len(seqs)
        x = np.zeros((n, 54, 4), dtype=np.float64)
        for i, s in enumerate(seqs):
            full = (str(s)[:50] + FLANK4)[:54]
            for j, ch in enumerate(full):
                p = order.find(ch)
                if p >= 0:
                    x[i, j, p] = 1.0
        h = relu(conv1d_valid(x, W1, b1))
        h = relu(conv1d_valid(h, W2, b2))
        h = h.reshape(n, -1)                      # Keras flattens (positions, channels)
        h = relu(h @ D1 + d1)
        return (h @ D2 + d2).ravel()
    return fwd


def main():
    des = pd.read_csv(GEO / "GSM3130443_designed_library.csv.gz", compression="gzip", low_memory=False)
    des["seq"] = des.utr.astype(str).str.upper().str.replace("U", "T").str[:50]
    des = des[des.seq.str.fullmatch(r"[ACGT]{50}")].copy()
    des["tgt"] = pd.to_numeric(des.info1, errors="coerce")

    reps = []
    for fn in ("GSM3130435_egfp_unmod_1.csv.gz", "GSM3130436_egfp_unmod_2.csv.gz"):
        d = pd.read_csv(GEO / fn, compression="gzip", low_memory=False)
        d.columns = [c.strip().lower() for c in d.columns]
        d["seq"] = d.utr.astype(str).str.upper().str.replace("U", "T").str[:50]
        d = d[d.seq.str.fullmatch(r"[ACGT]{50}")]
        # replicate 1 records read counts in total_reads; replicate 2 records them in total
        d["reads"] = pd.to_numeric(d["total_reads"] if "total_reads" in d.columns else d["total"],
                                   errors="coerce")
        reps.append(d.groupby("seq", as_index=False).agg(rl=("rl", "mean"), tot=("reads", "sum")))
    rnd = reps[0].merge(reps[1], on="seq", suffixes=("_1", "_2"))
    rnd = rnd[(rnd.tot_1 >= 100) & (rnd.tot_2 >= 100)].copy()
    rnd["mrl"] = (rnd.rl_1 + rnd.rl_2) / 2
    print(f"random library after filter: {len(rnd)}")

    mm = des.merge(rnd[["seq", "mrl"]], on="seq")
    # different split of the matched set from the first implementation
    h = mm.seq.map(lambda s: hash(s) % 2 == 0)
    off = float((mm.loc[h, "rl"] - mm.loc[h, "mrl"]).mean())
    off_all = float((mm.rl - mm.mrl).mean())
    print(f"matched molecules {len(mm)}; offset on half {off:.4f}, on all {off_all:.4f}")

    fwd = load_evolution(SM / "evolution_model.hdf5")
    sub = rnd.sample(3000, random_state=11)
    praw = fwd(list(sub.seq))
    sl, ic = np.polyfit(praw, sub.mrl.to_numpy(), 1)
    print(f"affine calibration on 3000 random sequences: slope {sl:.4f} intercept {ic:.4f}; "
          f"corr {np.corrcoef(praw, sub.mrl)[0,1]:.4f}")

    rows = []
    for lib, g in des[des.library.str.startswith("target")].groupby("library"):
        for t, gg in g.groupby("tgt"):
            if len(gg) < 50:
                continue
            pred = sl * fwd(list(gg.seq)) + ic
            meas = gg.rl.to_numpy() - off
            rows.append(dict(library=lib, target=float(t), n=len(gg),
                             predicted=pred.mean(), measured=meas.mean(),
                             optimism=pred.mean() - meas.mean()))
    t2 = pd.DataFrame(rows)
    t2.to_csv(OUT / "tab_campaign_cleanroom.csv", index=False)
    mine = t2.groupby("target").optimism.mean()

    ref = pd.read_csv(OUT / "tab_campaign_v2.csv")
    ref = ref[ref.checkpoint == "evolution_model"].groupby("target").optimism.mean()
    cmp = pd.DataFrame({"cleanroom": mine, "original": ref})
    cmp["diff"] = cmp.cleanroom - cmp.original
    print()
    print(cmp.round(4).to_string())
    print(f"\nmax absolute difference across targets: {cmp['diff'].abs().max():.4f} MRL units")


if __name__ == "__main__":
    main()
