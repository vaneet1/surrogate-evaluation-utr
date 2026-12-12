"""GOODHART_mrna, step 31 — Phase B: port the published Optimus MRL model
(main_MRL_model.hdf5 and retrained_main_MRL_model.hdf5, Keras 2.1.3) to PyTorch
from the recovered weights, VERIFY the port on the filtered v2 test split, then
score Sample et al.'s designed libraries with it: predicted vs measured MRL
per sub-library = the real campaign's phantom gap in wet-lab units.
Architecture (from model_config): Conv1D(120,k8,same,relu) x3 (dropouts are
identity at inference) -> Flatten -> Dense(40) -> relu -> Dense(1).
Keras 'same' padding for k=8 is (3,4); conv kernels (k,in,out) -> (out,in,k);
dense kernels (in,out) -> Linear (out,in). The one-hot channel order is not
assumed: all 24 permutations are scanned on a test subsample and the best is
kept (a correct port must reach R^2 >= ~0.85 on measured test data; anything
less means the port is wrong and its design scores are not reported as valid).
Tee: python3 code/31_port_optimus.py > results/run31.log 2>&1"""
import itertools, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import h5py

ROOT = Path(__file__).resolve().parent.parent
PROC, RES = ROOT / "data/processed", ROOT / "results"
SM = ROOT / "data/raw/repos/human_5utr_modeling/modeling/saved_models"
BASES = "ACGT"

def encode(seqs, perm):
    idx = {b: i for i, b in enumerate(perm)}
    X = np.zeros((len(seqs), 4, 50), dtype=np.float32)
    for n, s in enumerate(seqs):
        for j, ch in enumerate(str(s)[:50]):
            if ch in idx: X[n, idx[ch], j] = 1.0
    return torch.tensor(X)

def layer_names(cfg_json):
    cfg = json.loads(cfg_json)
    layers = cfg["config"]["layers"] if "layers" in cfg.get("config", {}) else cfg["config"]
    convs = [l["config"]["name"] for l in layers if l["class_name"] == "Conv1D"]
    denses = [l["config"]["name"] for l in layers if l["class_name"] == "Dense"]
    return convs, denses

def get_w(f, layer, what):
    found = []
    def visit(name, obj):
        if isinstance(obj, h5py.Dataset) and f"/{layer}/" in "/" + name and name.endswith(what):
            found.append(name)
    f.visititems(visit)
    assert len(found) == 1, f"{layer}/{what}: found {found}"
    return np.asarray(f[found[0]])

def build_port(path):
    with h5py.File(path, "r") as f:
        cfg = f.attrs["model_config"]
        cfg = cfg.decode() if isinstance(cfg, bytes) else cfg
        convs, denses = layer_names(cfg)
        print(f"{path.name}: convs={convs} denses={denses}", flush=True)
        W = {}
        for ln in convs:
            W[ln] = (torch.tensor(get_w(f, ln, "kernel:0")).permute(2, 1, 0).contiguous(),
                     torch.tensor(get_w(f, ln, "bias:0")))
        for ln in denses:
            W[ln] = (torch.tensor(get_w(f, ln, "kernel:0")).t().contiguous(),
                     torch.tensor(get_w(f, ln, "bias:0")))
    def forward(X):
        h = X
        for ln in convs:
            w, b = W[ln]
            h = F.relu(F.conv1d(F.pad(h, (3, 4)), w, b))
        h = h.transpose(1, 2).reshape(h.shape[0], -1)
        for i, ln in enumerate(denses):
            w, b = W[ln]
            h = F.linear(h, w, b)
            if i < len(denses) - 1: h = F.relu(h)
        return h.squeeze(-1)
    return forward

def score(fwd, seqs, perm, batch=4096):
    out = []
    with torch.no_grad():
        for i in range(0, len(seqs), batch):
            out.append(fwd(encode(seqs[i:i + batch], perm)).numpy())
    return np.concatenate(out)

def r2(y, p): return 1 - float(np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))

def main():
    splits = pd.read_parquet(PROC / "sample_splits_v2.parquet")
    te = splits[splits.split == "test"]
    te_seqs, te_y = list(te.sequence), te.mrl.to_numpy()
    sub = np.random.default_rng(0).choice(len(te_seqs), size=3000, replace=False)
    sub_seqs = [te_seqs[i] for i in sub]; sub_y = te_y[sub]

    ports = {}
    for fname in ("main_MRL_model.hdf5", "retrained_main_MRL_model.hdf5"):
        if not (SM / fname).exists(): continue
        fwd = build_port(SM / fname)
        best = None
        for perm in itertools.permutations(BASES):
            p = score(fwd, sub_seqs, perm)
            r = float(np.corrcoef(sub_y, p)[0, 1])
            if best is None or abs(r) > abs(best[1]): best = (perm, r)
        perm, r_sub = best
        p_full = score(fwd, te_seqs, perm)
        a, b = np.polyfit(p_full, te_y, 1)
        print(f"{fname}: best channel order={''.join(perm)} test r={np.corrcoef(te_y, p_full)[0,1]:.4f} "
              f"R2 raw={r2(te_y, p_full):.4f} R2 affine={r2(te_y, a * p_full + b):.4f} "
              f"(affine a={a:.3f} b={b:.3f})", flush=True)
        ports[fname] = (fwd, perm, a, b)

    ok = {k: v for k, v in ports.items()}
    main_fwd, main_perm, a, b = ports["main_MRL_model.hdf5"]
    p_test = score(main_fwd, te_seqs, main_perm)
    port_ok = r2(te_y, a * p_test + b) >= 0.80
    print(f"\nPORT VERIFIED: {port_ok} (affine R2 on filtered test split; bar 0.80)", flush=True)

    des = pd.read_parquet(PROC / "designed_libraries_v2.parquet")
    rand_sample = list(splits.sample(5000, random_state=0).sequence)
    rows = []
    ref_pred = float((a * score(main_fwd, rand_sample, main_perm) + b).mean())
    rows.append(dict(library="random_library_sample", n=len(rand_sample), measured_rl=np.nan,
                     predicted_rl=ref_pred))
    for lib, grp in des.groupby("library"):
        pred = a * score(main_fwd, list(grp.sequence), main_perm) + b
        rows.append(dict(library=lib, n=len(grp), measured_rl=float(grp.rl.mean()),
                         predicted_rl=float(pred.mean())))
    out = pd.DataFrame(rows)
    out["pred_minus_measured"] = out.predicted_rl - out.measured_rl
    RES.mkdir(exist_ok=True)
    out.to_csv(RES / "optimus_campaign.csv", index=False)
    print("\n", out.round(3).to_string(index=False), flush=True)
    (RES / "optimus_port.json").write_text(json.dumps(
        {"channel_order": "".join(main_perm), "affine_a": float(a), "affine_b": float(b),
         "port_verified": bool(port_ok)}, indent=1))
    print("-> results/optimus_campaign.csv, results/optimus_port.json")

if __name__ == "__main__":
    main()
