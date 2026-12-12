"""GOODHART_mrna, step 34e — Phase B: TFBind8 exact calibration via the raw
landscapes. The design-bench bucket no longer serves the processed shards
(404 in 34c), so this fetches the ORIGINAL data exactly as design-bench's
own processing script does: TF_binding_landscapes.zip from Google Drive
(file id 1xS6N5qSwyFLC-ZPTADYrxZuPHjBkZCrj), landscapes/<TF>_8mers.txt,
x = the 8-mer and its listed pair, y = E-score min-max normalized, rows
duplicated accordingly. Same protocol as 34c (victim 20%, CNN reference
ensemble 60%, GA + batched HC, budgets 1e3/1e4/1e5, gains in sd units,
V gated at claimed gain > 0.35 sd); truth is the enumerated table itself.
Tee: .venv/bin/python code/34e_tfbind.py > results/run34e.log 2>&1"""
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
RAW = ROOT / "data/raw/tfbind8_landscapes"
torch.set_num_threads(4)
DRIVE_ID = "1xS6N5qSwyFLC-ZPTADYrxZuPHjBkZCrj"
B2I = {b: i for i, b in enumerate("acgt")}

def fetch_landscapes():
    RAW.mkdir(parents=True, exist_ok=True)
    zpath = RAW / "TF_binding_landscapes.zip"
    if not (RAW / "TF_binding_landscapes/landscapes").exists():
        s = requests.Session()
        r = s.get("https://docs.google.com/uc?export=download", params={"id": DRIVE_ID}, stream=True)
        token = next((v for k, v in r.cookies.items() if k.startswith("download_warning")), None)
        if token:
            r = s.get("https://docs.google.com/uc?export=download",
                      params={"id": DRIVE_ID, "confirm": token}, stream=True)
        with open(zpath, "wb") as f:
            for chunk in r.iter_content(32768):
                if chunk: f.write(chunk)
        with zipfile.ZipFile(zpath) as z: z.extractall(RAW)
    return RAW / "TF_binding_landscapes/landscapes"

def load_tf(tf, ldir):
    data = pd.read_csv(ldir / f"{tf}_8mers.txt", sep="\t")
    print(f"{tf}: columns={list(data.columns)} rows={len(data)}", flush=True)
    seqs = data["8-mer"].astype(str).str.lower().tolist() + data["8-mer.1"].astype(str).str.lower().tolist()
    X = np.array([[B2I[c] for c in s] for s in seqs], dtype=int)
    e = data["E-score"].to_numpy(dtype=np.float64)
    e = (e - e.min()) / (e.max() - e.min())
    return X, np.concatenate([e, e])

class TinyCNN(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 64, 5, padding=2), nn.ReLU(),
            nn.Conv1d(64, 64, 5, padding=2), nn.ReLU(),
            nn.AdaptiveMaxPool1d(1), nn.Flatten(), nn.Linear(64, 1))
    def forward(self, x): return self.net(x).squeeze(-1)

def onehot(Xi, A):
    return np.eye(A, dtype=np.float32)[Xi].transpose(0, 2, 1)

def train_cnn(X, y, seed, epochs=12):
    torch.manual_seed(seed)
    m = TinyCNN(X.shape[1]); opt = torch.optim.Adam(m.parameters(), lr=2e-3)
    mu, sd = float(y.mean()), float(y.std() + 1e-9)
    Xt = torch.tensor(X); yt = torch.tensor((y - mu) / sd, dtype=torch.float32)
    n = len(Xt)
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, 512):
            idx = perm[i:i + 512]
            opt.zero_grad(); loss = nn.functional.mse_loss(m(Xt[idx]), yt[idx]); loss.backward(); opt.step()
    return m, mu, sd

def pred(m, mu, sd, X):
    with torch.no_grad():
        return np.concatenate([m(torch.tensor(X[i:i + 8192])).numpy() for i in range(0, len(X), 8192)]) * sd + mu

def ga(score, starts, budget, L, A, seed, pop=256):
    rng = np.random.default_rng(seed)
    cur = starts.copy(); cur_s = score(cur); evals = len(cur)
    while evals < budget:
        kids = []
        for s in cur:
            kk = s.copy()
            for _ in range(max(1, int(rng.poisson(1.0)))):
                kk[rng.integers(L)] = rng.integers(A)
            kids.append(kk)
        kids = np.array(kids); ks = score(kids); evals += len(kids)
        allx = np.vstack([cur, kids]); alls = np.concatenate([cur_s, ks])
        top = np.argsort(-alls)[:pop]; cur, cur_s = allx[top], alls[top]
    return cur[np.argsort(-cur_s)[:100]]

def hc(score, starts, budget, L, A, seed):
    rng = np.random.default_rng(seed)
    pool = []
    per = max(1, budget // max(len(starts), 1))
    for s in starts:
        cur = s.copy(); cs = score(cur[None])[0]; used = 1
        while used < per:
            cands = []
            for pos in rng.permutation(L):
                for a in range(A):
                    if a == cur[pos]: continue
                    c = cur.copy(); c[pos] = a; cands.append(c)
            vals = score(np.array(cands)); used += len(cands)
            better = np.nonzero(vals > cs)[0]
            if len(better) == 0: break
            j = int(better[0]); cur, cs = cands[j], float(vals[j])
        pool.append(cur)
    return np.array(pool)

def run_task(name, Xi, y, L, A, budgets, rng, truth_fn, sink):
    X = onehot(Xi, A); ysd = float(y.std())
    n = len(y); idx = rng.permutation(n)
    nA, nR = int(0.20 * n), int(0.60 * n)
    iA, iR, iT = idx[:nA], idx[nA:nA + nR], idx[nA + nR:]
    A_m, mu, sd = train_cnn(X[iA], y[iA], seed=1)
    R_ms = [train_cnn(X[iR], y[iR], seed=s) for s in (2, 3, 4)]
    scA = lambda S: pred(A_m, mu, sd, onehot(S, A))
    scR = lambda S: np.mean([pred(m, m2, s2, onehot(S, A)) for m, m2, s2 in R_ms], axis=0)
    r2 = 1 - np.sum((y[iT] - scR(Xi[iT])) ** 2) / np.sum((y[iT] - y[iT].mean()) ** 2)
    topA = np.argsort(-y[iA])[:100]
    starts = Xi[iA][topA]
    baseA, baseR, baseT = scA(starts).mean(), scR(starts).mean(), float(y[iA][topA].mean())
    for opt_name, opt in (("ga", ga), ("hc", hc)):
        for B in budgets:
            pool = opt(scA, starts, B, L, A, seed=42)
            GA_ = (scA(pool).mean() - baseA) / ysd
            GR_ = (scR(pool).mean() - baseR) / ysd
            GT_ = (float(np.nanmean(truth_fn(pool))) - baseT) / ysd
            VR = 1 - GR_ / GA_ if GA_ > 0.35 else np.nan
            VT = 1 - GT_ / GA_ if GA_ > 0.35 else np.nan
            row = dict(task=name, optimizer=opt_name, budget=B, ref_R2=r2,
                       gain_A_sd=GA_, gain_R_sd=GR_, gain_true_sd=GT_, V_R=VR, V_true=VT,
                       rel_bias=(VR - VT) / abs(VT) if pd.notna(VT) and abs(VT) > 0.05 else np.nan)
            sink(row)
            print(f"{name} {opt_name} B={B}: gains(A/R/true)={GA_:.2f}/{GR_:.2f}/{GT_:.2f} sd "
                  f"V_R={VR:.3f} V*={VT:.3f} (ref R2={r2:.3f})", flush=True)

def main():
    rng = np.random.default_rng(0)
    RES.mkdir(exist_ok=True)
    rows = []
    def sink(row):
        rows.append(row)
        pd.DataFrame(rows).to_csv(RES / "exact_calibration_tfbind.csv", index=False)
    ldir = fetch_landscapes()
    for tf in ("CRX_REF_R1", "SIX6_REF_R1"):
        Xd, yd = load_tf(tf, ldir)
        lut = {tuple(r): v for r, v in zip(Xd.tolist(), yd)}
        print(f"TFBind8 {tf}: n={len(yd)} unique={len(lut)} sd={yd.std():.3f}", flush=True)
        run_task(f"tfbind8_{tf}", Xd, yd, 8, 4, [10**3, 10**4, 10**5], rng,
                 lambda S, lut=lut: np.array([lut.get(tuple(r), np.nan) for r in S.tolist()]), sink)
    df = pd.DataFrame(rows)
    ok = df.dropna(subset=["rel_bias"])
    if len(ok):
        med = ok.rel_bias.median(); share = (np.sign(ok.rel_bias) == np.sign(med)).mean()
        print(f"\nTFBind8: median signed relative bias = {med:.3f}; same-sign share = {share:.2f} over {len(ok)} pairs", flush=True)
    print("DONE")

if __name__ == "__main__":
    main()
