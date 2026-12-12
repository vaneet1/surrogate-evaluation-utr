"""GOODHART_mrna, step 30 — Phase B: inspect the Optimus checkpoints so the
weights can be ported to PyTorch (no TensorFlow in the venv). Keras HDF5 files
store the full architecture as JSON in the model_config attribute; this dumps
it, plus every weight tensor's path and shape, for main_MRL_model.hdf5 and
evolution_model.hdf5. Also greps the repo's design notebooks for which
checkpoint each designed library was produced with.
Requires: pip install h5py. Tee: python3 code/30_optimus_inspect.py
> results/run30.log 2>&1"""
import json, re
from pathlib import Path
import h5py

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/raw"
SM = RAW / "repos/human_5utr_modeling/modeling/saved_models"

def dump(fname):
    p = SM / fname
    print(f"\n===== {fname} ({p.stat().st_size/1e6:.1f} MB) =====", flush=True)
    with h5py.File(p, "r") as f:
        cfg = f.attrs.get("model_config")
        if cfg is not None:
            cfg = cfg.decode() if isinstance(cfg, bytes) else cfg
            print("model_config:", json.dumps(json.loads(cfg), indent=1)[:4000], flush=True)
        print("backend:", f.attrs.get("backend"), "keras:", f.attrs.get("keras_version"), flush=True)
        def visit(name, obj):
            if isinstance(obj, h5py.Dataset):
                print(f"  W {name} {obj.shape} {obj.dtype}", flush=True)
        f.visititems(visit)

for fn in ("main_MRL_model.hdf5", "evolution_model.hdf5"):
    if (SM / fn).exists(): dump(fn)

print("\n===== which checkpoint did the design code use? =====", flush=True)
repo = RAW / "repos/human_5utr_modeling"
for nb in sorted(repo.rglob("*.ipynb")) + sorted(repo.rglob("*.py")):
    try: txt = nb.read_text(errors="ignore")
    except Exception: continue
    hits = set(re.findall(r"[\w/]*saved_models/[\w.]+|[\w]*model[\w]*\.hdf5", txt))
    if hits: print(nb.relative_to(repo), "->", sorted(hits), flush=True)
print("DONE")
