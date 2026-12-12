"""GOODHART_mrna — shared optimization + naturalness utilities for 03/04/05/06.
An objective is any callable list[str] -> np.ndarray of scores. Optimizers count
objective evaluations and snapshot their best-100 pool at each budget checkpoint."""
import json
from collections import Counter
from pathlib import Path
import numpy as np

BASES = np.array(list("ACGT"))

def mutate(seqs, rate, rng):
    out = []
    for s in seqs:
        a = np.array(list(s))
        mask = rng.random(len(a)) < rate
        if mask.any():
            a[mask] = rng.choice(BASES, size=int(mask.sum()))
        out.append("".join(a))
    return out

def crossover(a, b, rng):
    if len(a) != len(b) or len(a) < 2:
        return a
    k = rng.integers(1, len(a))
    return a[:k] + b[k:]

def ga_optimize(objective, starts, budgets, pop_size=512, mut_rate=0.01, seed=0,
                accept=None, max_gen=100000):
    """Genetic algorithm. accept(seq)->bool is an optional pre-scoring filter
    (trust region): rejected candidates are replaced by fresh mutants and do
    NOT consume evaluation budget. Returns {budget: top-100 pool list}."""
    rng = np.random.default_rng(seed)
    pop = list(starts)
    while len(pop) < pop_size:
        pop.append(mutate([starts[rng.integers(len(starts))]], mut_rate * 5, rng)[0])
    pop = pop[:pop_size]
    evals, snaps, bi = 0, {}, 0
    budgets = sorted(budgets)
    for gen in range(max_gen):
        scores = np.asarray(objective(pop), dtype=float)
        evals += len(pop)
        order = np.argsort(-scores)
        pool = [pop[i] for i in order[:100]]
        while bi < len(budgets) and evals >= budgets[bi]:
            snaps[budgets[bi]] = pool
            bi += 1
        if bi >= len(budgets):
            break
        parents = [pop[i] for i in order[:pop_size // 2]]
        children = []
        attempts = 0
        while len(children) < pop_size - len(parents) and attempts < 20 * pop_size:
            attempts += 1
            a, b = parents[rng.integers(len(parents))], parents[rng.integers(len(parents))]
            child = mutate([crossover(a, b, rng)], mut_rate, rng)[0]
            if accept is not None and not accept(child):
                continue
            children.append(child)
        pop = parents + children
    return snaps

def hill_climb(objective, starts, budgets, seed=0):
    """Greedy single-mutant hill climbing, climbs run in sequence from the best
    starts; snapshots the global top-100 visited pool at each budget."""
    rng = np.random.default_rng(seed)
    evals, snaps, bi = 0, {}, 0
    budgets = sorted(budgets)
    visited = []  # (score, seq)
    def snap_check():
        nonlocal bi
        while bi < len(budgets) and evals >= budgets[bi]:
            top = sorted(visited, reverse=True)[:100]
            snaps[budgets[bi]] = [s for _, s in top]
            bi += 1
    for start in starts:
        cur = start
        cur_score = float(objective([cur])[0]); evals += 1
        visited.append((cur_score, cur))
        while bi < len(budgets):
            mutants, seen = [], set()
            for i, ch in enumerate(cur):
                for b in "ACGT":
                    if b != ch:
                        m = cur[:i] + b + cur[i + 1:]
                        if m not in seen:
                            seen.add(m); mutants.append(m)
            scores = np.asarray(objective(mutants), dtype=float); evals += len(mutants)
            visited.extend(zip(scores.tolist(), mutants))
            j = int(np.argmax(scores))
            snap_check()
            if scores[j] > cur_score + 1e-12:
                cur, cur_score = mutants[j], float(scores[j])
            else:
                break
        snap_check()
        if bi >= len(budgets):
            break
    while bi < len(budgets):  # budget never reached: snapshot what we have
        top = sorted(visited, reverse=True)[:100]
        snaps[budgets[bi]] = [s for _, s in top]
        bi += 1
    return snaps

# ── naturalness (3-mer spectrum) ────────────────────────────────────────────
from itertools import product as _product
KMERS = ["".join(t) for t in _product("ACGT", repeat=3)]
KIDX = {k: i for i, k in enumerate(KMERS)}

def kmer_spectrum(seq):
    v = np.zeros(len(KMERS))
    s = seq.upper()
    for i in range(len(s) - 2):
        k = s[i:i + 3]
        if k in KIDX:
            v[KIDX[k]] += 1
    return v / max(1, len(s) - 2)

def natural_reference(natural_seqs, max_n=5000, seed=0):
    rng = np.random.default_rng(seed)
    seqs = list(natural_seqs)
    if len(seqs) > max_n:
        seqs = [seqs[i] for i in rng.choice(len(seqs), max_n, replace=False)]
    V = np.stack([kmer_spectrum(s) for s in seqs])
    centroid = V.mean(0)
    dists = np.abs(V - centroid).sum(1)
    return centroid, float(np.percentile(dists, 95)), seqs

def seq_distance(seq, centroid):
    return float(np.abs(kmer_spectrum(seq) - centroid).sum())

def load_trust_region(path, natural_seqs):
    p = Path(path)
    if p.exists():
        d = json.loads(p.read_text())
        return np.array(d["centroid"]), float(d["threshold"])
    centroid, thr, _ = natural_reference(natural_seqs)
    return centroid, thr
