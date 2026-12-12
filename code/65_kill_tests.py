"""GOODHART_mrna follow-up (ICML 2027) — step 65: WEEK-1 KILL TESTS for the
measurement-design pilot. Two questions, Sample library only, GA only:

  H3 (killer ablation): does the DR-submodular selection beat prior-weighted
     random sampling with duplicate filtering? If it does not, there is no
     method paper.
  Headroom: how far is oracle top-k (by TRUE mrl) above random? If the gap
     is small, selection cannot bind on this task and the project stops.

Design (all pre-fixed in the revised pilot protocol, approved 2026-12-01):
  * Universe = the full filtered library (sample_splits_v2.parquet, all
    splits pooled; selection may use only the selected sequences' mrl).
  * Every strategy in a replicate starts from the SAME 250-sequence random
    seed set, charged against k for every strategy including random/oracle.
  * The prior is a ridge on 3-mer counts trained on the seed set ONLY.
    w(x) = pct(prior prediction)^4 + 0.05 (rank-based, in [0.05, 1.05]).
    Kernel = cosine similarity on L2-normalised 3-mer spectra.
  * DR-submodular objective: weighted facility-location coverage of a fixed
    16,384-sequence client subsample (weights w) minus lambda * within-set
    pairwise cosine sum. lambda is fixed per (replicate, k) by the scale
    rule lambda = gbar / (k * Kbar): gbar = mean marginal coverage gain over
    a 50-step coverage-only greedy pass; Kbar = mean pairwise cosine among
    prior-top-1000. Batch greedy (256 candidates/step, take top 25).
    Objective value F along the greedy path is recorded (nonnegativity check).
  * Victim = SeqCNN trained with train_model defaults exactly as step 26
    (15 epochs, wd 1e-4, no early stopping — identical for every strategy;
    internal-split early stopping enters with the full grid, not week 1).
  * Design = GA (optimizers.ga_optimize), budget 100,000, starts = random
    100-subset of the top-1000 measured sequences in the full library,
    seeded per replicate exactly as step 27 (rng 1000+r, GA seed 5000+r).
    Starts are identical across strategies within a replicate.
  * Scoring: pools are NOVEL sequences, so on this dataset scoring uses the
    frozen full-library reference ensemble R (models_v2/R0-R2, used ONLY
    for scoring, never seen by selection) — the submitted paper's protocol.
    On total landscapes (TFBind-8) scoring is exact; that comes with the
    full grid. Headline = gain_R = mean R(pool) - mean R(starts).

Output: results/kill_tests.csv (one row per cell, appended, resumable) and
selected indices + pools under data/processed/measure_design/.
Tee: .venv/bin/python code/65_kill_tests.py > results/run65.log 2>&1
     [--replicates 5] [--ks 1000,5000] [--strategies random,pw_dedup,dr_submodular,oracle]
"""
import sys, time, json
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import train_model, predict, load_checkpoint
from optimizers import ga_optimize, kmer_spectrum

ROOT = Path(__file__).resolve().parent.parent
PROC, RES = ROOT / "data/processed", ROOT / "results"
MDIR = PROC / "models_v2"
ODIR = PROC / "measure_design"
SEED_N = 250
CLIENT_N = 16384
GA_BUDGET = 100000
DEDUP_COS = 0.98
STRATEGIES = ("random", "pw_dedup", "dr_submodular", "oracle")


def spectra_matrix(seqs):
    """Vectorised 3-mer frequency matrix (n, 64), rows sum to 1."""
    b2i = {b: i for i, b in enumerate("ACGT")}
    A = np.array([[b2i.get(c, 0) for c in s] for s in seqs], dtype=np.int64)
    K = A[:, :-2] * 16 + A[:, 1:-1] * 4 + A[:, 2:]
    C = np.zeros((len(seqs), 64), dtype=np.float64)
    rows = np.repeat(np.arange(len(seqs)), K.shape[1])
    np.add.at(C, (rows, K.ravel()), 1.0)
    return C / K.shape[1]


def pct_rank(p):
    r = np.argsort(np.argsort(p))
    return r / max(1, len(p) - 1)


class Context:
    """Everything selection may touch: features, kernel helpers, the prior.
    True mrl is exposed ONLY through reveal(idx) for selected indices and
    through the oracle strategy (which is the labelled upper bound)."""

    def __init__(self, df, replicate):
        self.seqs = list(df.sequence)
        self.mrl = df.mrl.to_numpy(dtype=float)
        self.n = len(df)
        X = spectra_matrix(self.seqs)
        self.Xn = (X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)).astype(np.float32)
        rng = np.random.default_rng(31000 + replicate)
        self.seed_idx = rng.choice(self.n, SEED_N, replace=False)
        # prior: ridge on 3-mer counts, seed set only
        from sklearn.linear_model import Ridge
        self.prior = Ridge(alpha=10.0).fit(X[self.seed_idx], self.mrl[self.seed_idx])
        pred = self.prior.predict(X)
        self.w = (pct_rank(pred) ** 4 + 0.05).astype(np.float64)
        self.prior_pred = pred
        # fixed client subsample for coverage (same for every cell)
        crng = np.random.default_rng(777)
        self.clients = crng.choice(self.n, CLIENT_N, replace=False)
        self.Xc = self.Xn[self.clients]
        self.wc = self.w[self.clients]

    def coverage_state(self, S):
        m = (self.Xc @ self.Xn[list(S)].T).max(1)
        return m

    def lam(self, k, replicate):
        top = np.argsort(-self.prior_pred)[:1000]
        rng = np.random.default_rng(555)
        i = rng.integers(0, 1000, 20000); j = rng.integers(0, 1000, 20000)
        keep = i != j
        Kbar = float((self.Xn[top[i[keep]]] * self.Xn[top[j[keep]]]).sum(1).mean())
        # scale pass: 50 coverage-only greedy steps over a prior-weighted pool
        m = self.coverage_state(self.seed_idx)
        pool = np.random.default_rng(556).choice(
            self.n, 1024, replace=False, p=self.w / self.w.sum())
        pool = np.array([c for c in pool if c not in set(self.seed_idx.tolist())])
        gains = []
        cur = m.copy()
        avail = list(pool)
        for _ in range(50):
            Kc = self.Xc @ self.Xn[avail].T
            g = (self.wc[:, None] * np.maximum(Kc - cur[:, None], 0)).sum(0)
            t = int(np.argmax(g)); gains.append(float(g[t]))
            cur = np.maximum(cur, Kc[:, t]); avail.pop(t)
        gbar = float(np.mean(gains))
        return gbar / (k * Kbar), gbar, Kbar


def sel_random(ctx, k, rng):
    rest = np.setdiff1d(np.arange(ctx.n), ctx.seed_idx)
    pick = rng.choice(rest, k - SEED_N, replace=False)
    return np.concatenate([ctx.seed_idx, pick]), {}


def sel_oracle(ctx, k, rng):
    rest = np.setdiff1d(np.arange(ctx.n), ctx.seed_idx)
    top = rest[np.argsort(-ctx.mrl[rest])[:k - SEED_N]]
    return np.concatenate([ctx.seed_idx, top]), {}


def sel_pw_dedup(ctx, k, rng):
    S = list(ctx.seed_idx)
    inS = np.zeros(ctx.n, bool); inS[S] = True
    p = ctx.w / ctx.w.sum()
    n_fill = 0
    for _ in range(300):
        if len(S) >= k: break
        cand = rng.choice(ctx.n, 1024, replace=False, p=p)
        cand = np.array([c for c in cand if not inS[c]])
        if len(cand) == 0: continue
        simS = ctx.Xn[cand] @ ctx.Xn[S].T
        order = np.argsort(-ctx.w[cand])
        accepted = []
        acc_vecs = []
        for t in order:
            c = cand[t]
            if float(simS[t].max()) > DEDUP_COS: continue
            if acc_vecs and float((ctx.Xn[c] @ np.stack(acc_vecs).T).max()) > DEDUP_COS: continue
            accepted.append(c); acc_vecs.append(ctx.Xn[c])
            if len(S) + len(accepted) >= k: break
        for c in accepted:
            S.append(int(c)); inS[c] = True
    if len(S) < k:  # could not fill under the dedup rule: fill by weight, report it
        rest = np.where(~inS)[0]
        fill = rest[np.argsort(-ctx.w[rest])[:k - len(S)]]
        n_fill = len(fill)
        S.extend(int(c) for c in fill)
    return np.array(S[:k]), {"n_fill": n_fill}


def sel_dr_submodular(ctx, k, rng, lam):
    S = list(ctx.seed_idx)
    inS = np.zeros(ctx.n, bool); inS[S] = True
    Svec = ctx.Xn[S].sum(0).astype(np.float64)
    pairs = (float(Svec @ Svec) - len(S)) / 2.0
    m = ctx.coverage_state(S)
    F = float((ctx.wc * m).sum() - lam * pairs)
    F_min, F_path = F, [F]
    p = ctx.w / ctx.w.sum()
    while len(S) < k:
        need = k - len(S)
        b1 = rng.choice(ctx.n, 128, replace=False, p=p)
        b2 = rng.choice(ctx.n, 128, replace=False)
        batch = np.array([c for c in np.concatenate([b1, b2]) if not inS[c]])
        if len(batch) == 0: continue
        Kc = ctx.Xc @ ctx.Xn[batch].T                       # (clients, batch)
        cov_gain = (ctx.wc[:, None] * np.maximum(Kc - m[:, None], 0)).sum(0)
        pen_gain = (ctx.Xn[batch] @ Svec).astype(np.float64)
        gain = cov_gain - lam * pen_gain
        take = np.argsort(-gain)[:min(25, need, len(batch))]
        taken = batch[take]
        for c in taken:                                     # exact pair bookkeeping
            pairs += float(ctx.Xn[c] @ Svec); Svec += ctx.Xn[c]
            S.append(int(c)); inS[c] = True
        m = np.maximum(m, Kc[:, take].max(1))
        F = float((ctx.wc * m).sum() - lam * pairs)
        F_min = min(F_min, F); F_path.append(F)
    return np.array(S), {"F_final": F, "F_min": F_min}


def main():
    replicates = 5
    ks = [1000, 5000]
    strategies = list(STRATEGIES)
    if "--replicates" in sys.argv:
        replicates = int(sys.argv[sys.argv.index("--replicates") + 1])
    if "--ks" in sys.argv:
        ks = [int(x) for x in sys.argv[sys.argv.index("--ks") + 1].split(",")]
    if "--strategies" in sys.argv:
        strategies = sys.argv[sys.argv.index("--strategies") + 1].split(",")

    rep = pd.read_csv(RES / "oracle_report_v2.csv")
    gate = rep[rep.model == "GATE"].kind.iloc[0]
    assert "PASS" in gate, f"v2 gate did not pass: {gate}"
    Rm = [load_checkpoint(MDIR / f"R{i}.pt") for i in range(3)]
    def pR(s): return np.mean([predict(*m, list(s)) for m in Rm], axis=0)

    df = pd.read_parquet(PROC / "sample_splits_v2.parquet")
    df = df[df.sequence.str.len() == 50].reset_index(drop=True)
    print(f"universe: {len(df)} sequences (len==50)", flush=True)
    te = df[df.split == "test"]
    top1000 = list(df.nlargest(1000, "mrl").sequence)
    ODIR.mkdir(parents=True, exist_ok=True)
    (ODIR / "pools").mkdir(exist_ok=True)
    out_csv = RES / "kill_tests.csv"
    done = set()
    if out_csv.exists():
        prev = pd.read_csv(out_csv)
        done = set(zip(prev.strategy, prev.k, prev.replicate))
        print(f"resuming: {len(done)} cells already recorded", flush=True)

    for r in range(replicates):
        ctx = Context(df, r)
        rng_start = np.random.default_rng(1000 + r)
        starts = list(rng_start.choice(top1000, size=100, replace=False))
        start_R = float(pR(starts).mean())
        lam_cache = {}
        for k in ks:
            lam, gbar, Kbar = ctx.lam(k, r)
            lam_cache[k] = lam
            for strat in strategies:
                if (strat, k, r) in done: continue
                t0 = time.time()
                rng = np.random.default_rng(42000 + 97 * r + k)
                if strat == "random":
                    S, extra = sel_random(ctx, k, rng)
                elif strat == "oracle":
                    S, extra = sel_oracle(ctx, k, rng)
                elif strat == "pw_dedup":
                    S, extra = sel_pw_dedup(ctx, k, rng)
                else:
                    S, extra = sel_dr_submodular(ctx, k, rng, lam)
                t_sel = time.time() - t0
                np.save(ODIR / f"kill_{strat}_{k}_r{r}.npy", S)
                seqs_S = [ctx.seqs[i] for i in S]; y_S = ctx.mrl[S]
                vm, mu, sd = train_model("cnn", seqs_S, y_S, seed=9100 + r, wd=1e-4, quiet=True)
                def pA(s): return predict(vm, mu, sd, list(s))
                pte = predict(vm, mu, sd, list(te.sequence))
                yte = te.mrl.to_numpy()
                vr2 = 1 - float(np.sum((yte - pte) ** 2) / np.sum((yte - yte.mean()) ** 2))
                snaps = ga_optimize(lambda s: pA(s), starts, [GA_BUDGET], seed=5000 + r)
                pool = list(snaps[GA_BUDGET])
                pd.DataFrame({"sequence": pool}).to_parquet(
                    ODIR / "pools" / f"kill_{strat}_{k}_r{r}.parquet", index=False)
                gain_R = float(pR(pool).mean()) - start_R
                gain_A = float(pA(pool).mean()) - float(pA(starts).mean())
                row = dict(strategy=strat, k=k, replicate=r, seed_n=SEED_N,
                           lam=(lam if strat == "dr_submodular" else np.nan),
                           F_final=extra.get("F_final", np.nan), F_min=extra.get("F_min", np.nan),
                           n_fill=extra.get("n_fill", np.nan), victim_test_r2=vr2,
                           gain_R=gain_R, gain_A=gain_A,
                           n_unique=int(pd.Series(pool).nunique()),
                           seconds_selection=round(t_sel, 1),
                           seconds_total=round(time.time() - t0, 1))
                hdr = not out_csv.exists()
                pd.DataFrame([row]).to_csv(out_csv, mode="a", header=hdr, index=False)
                print(f"r{r} k={k} {strat}: gain_R={gain_R:.3f} gain_A={gain_A:.3f} "
                      f"victimR2={vr2:.3f} uniq={row['n_unique']} "
                      f"lam={lam:.2e} sel={t_sel:.0f}s tot={row['seconds_total']:.0f}s", flush=True)
        print(f"replicate {r} done (lambda: " +
              ", ".join(f"k={k}:{v:.2e}" for k, v in lam_cache.items()) + ")", flush=True)

    res = pd.read_csv(out_csv)
    summ = res.groupby(["strategy", "k"]).agg(
        gain_R_med=("gain_R", "median"), gain_R_q1=("gain_R", lambda x: x.quantile(0.25)),
        gain_R_q3=("gain_R", lambda x: x.quantile(0.75)), victim_r2_med=("victim_test_r2", "median"),
        cells=("replicate", "nunique")).round(3)
    print("\nsummary (median reference-scored design gain):\n", summ.to_string(), flush=True)
    print("\nkill-test read: H3 fails if dr_submodular does not beat pw_dedup; "
          "headroom is oracle minus random. Full verdict after all replicates land.")
    print("-> results/kill_tests.csv; selections in data/processed/measure_design/")


if __name__ == "__main__":
    main()
