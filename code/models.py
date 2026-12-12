"""GOODHART_mrna — shared model code: one-hot encoding, a CNN (Optimus-style)
and a small transformer regressor, training and batched prediction.
Targets are standardized with the TRAINING slice's mean/SD, stored in each
checkpoint so cross-model gains are computed in the same (standardized) units."""
import numpy as np
import torch
import torch.nn as nn

BASES = "ACGT"
B2I = {b: i for i, b in enumerate(BASES)}
DEVICE = ("cuda" if torch.cuda.is_available()
          else "mps" if torch.backends.mps.is_available() else "cpu")


def encode(seqs, max_len=None):
    """List of ACGT strings -> float32 array (n, 4, L), zero-padded right."""
    L = max_len or max(len(s) for s in seqs)
    X = np.zeros((len(seqs), 4, L), dtype=np.float32)
    for n, s in enumerate(seqs):
        for j, ch in enumerate(s[:L]):
            if ch in B2I:
                X[n, B2I[ch], j] = 1.0
    return X


class SeqCNN(nn.Module):
    def __init__(self, in_len, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(4, hidden, 9, padding=4), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(hidden, hidden, 7, padding=3), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(hidden, hidden, 5, padding=2), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class SeqTransformer(nn.Module):
    def __init__(self, in_len, d=96, heads=4, layers=2):
        super().__init__()
        self.proj = nn.Linear(4, d)
        self.pos = nn.Parameter(torch.zeros(1, in_len, d))
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, batch_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = nn.Linear(d, 1)

    def forward(self, x):
        h = self.proj(x.transpose(1, 2)) + self.pos[:, :x.shape[2]]
        return self.head(self.enc(h).mean(1)).squeeze(-1)


class SeqKmerMLP(nn.Module):
    """Position-independent 4-mer-count MLP: a deliberately different inductive
    bias from the CNN (no position information). Used for oracle B, the
    independent judge — the small transformer failed to train on 48k samples
    (test R^2 0.085), which would have made V_B uninterpretable."""
    def __init__(self, in_len, k=4, hidden=256):
        super().__init__()
        pats = torch.zeros(4 ** k, 4, k)
        for i in range(4 ** k):
            v = i
            for j in range(k - 1, -1, -1):
                pats[i, v % 4, j] = 1.0
                v //= 4
        self.register_buffer("pats", pats)
        if hidden == 0:  # linear head = ridge-style judge (v1 MLP memorized: train MSE 0.10, test R^2 0.146)
            self.mlp = nn.Linear(4 ** k, 1)
        else:
            self.mlp = nn.Sequential(nn.Linear(4 ** k, hidden), nn.ReLU(),
                                     nn.Linear(hidden, hidden), nn.ReLU(),
                                     nn.Linear(hidden, 1))

    def forward(self, x):
        c = nn.functional.conv1d(x, self.pats)      # per position: #matching bases 0..k
        counts = (c > self.pats.shape[2] - 0.5).float().sum(-1)  # exact k-mer counts
        return self.mlp(counts).squeeze(-1)


def make_model(kind, in_len):
    if kind == "cnn":
        return SeqCNN(in_len)
    if kind == "kmer":
        return SeqKmerMLP(in_len)
    if kind == "kmerlin":
        return SeqKmerMLP(in_len, hidden=0)
    return SeqTransformer(in_len)


def train_model(kind, seqs, y, epochs=15, batch=512, lr=2e-3, seed=0, quiet=False, wd=1e-4):
    torch.manual_seed(seed)
    X = torch.tensor(encode(seqs), device=DEVICE)
    mu, sd = float(np.mean(y)), float(np.std(y) + 1e-9)
    yt = torch.tensor((np.asarray(y, dtype=np.float32) - mu) / sd, device=DEVICE)
    model = make_model(kind, X.shape[2]).to(DEVICE)
    model._in_len = X.shape[2]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    n = len(seqs)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        tot = 0.0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = nn.functional.mse_loss(model(X[idx]), yt[idx])
            loss.backward()
            opt.step()
            tot += float(loss) * len(idx)
        if not quiet:
            print(f"  {kind} seed{seed} epoch {ep + 1}/{epochs} mse={tot / n:.4f}", flush=True)
    return model, mu, sd


@torch.no_grad()
def predict(model, mu, sd, seqs, batch=2048):
    model.eval()
    out = []
    L = getattr(model, "_in_len", 50)
    for i in range(0, len(seqs), batch):
        X = torch.tensor(encode(seqs[i:i + batch], max_len=L), device=DEVICE)
        out.append(model(X).cpu().numpy() * sd + mu)
    return np.concatenate(out)


def save_checkpoint(path, model, kind, mu, sd, in_len):
    torch.save(dict(state=model.state_dict(), kind=kind, mu=mu, sd=sd, in_len=in_len), path)


def load_checkpoint(path):
    ck = torch.load(path, map_location=DEVICE, weights_only=False)
    model = make_model(ck["kind"], ck["in_len"]).to(DEVICE)
    model.load_state_dict(ck["state"])
    model._in_len = ck["in_len"]
    model.eval()
    return model, ck["mu"], ck["sd"]
