"""Training: Gaussian negative log-likelihood on pre-event coherence sequences."""
import math
import numpy as np
import torch
from sklearn.metrics import r2_score


def gaussian_nll(mu, logvar, target):
    """Mean Gaussian NLL. Matches 0.5*(logvar + (t-mu)^2/exp(logvar) + log 2pi)."""
    return 0.5 * (logvar + (target - mu) ** 2 / torch.exp(logvar) + math.log(2 * math.pi)).mean()


def train_model(model, X, y, cfg, seed=None, verbose=False):
    """Train a probabilistic forecaster. X [N,w_in,1], y [N] (logit space).

    Returns (model, history) where history = {'train': [...], 'val': [...]}.
    """
    t = cfg["train"]
    torch.manual_seed(cfg["seed"] if seed is None else seed)
    # Reproducibility (Phase 1C): deterministic cuDNN kernels so a seeded run is
    # repeatable on the same hardware. (Bit-exactness across GPU models is still not
    # guaranteed — threshold metrics are therefore reported with across-seed ranges.)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    n = Xt.shape[0]
    perm = torch.randperm(n)
    Xt, yt = Xt[perm], yt[perm]
    n_val = int(t["val_frac"] * n)
    Xv, yv = Xt[:n_val].to(device), yt[:n_val].to(device)
    Xtr, ytr = Xt[n_val:].to(device), yt[n_val:].to(device)

    opt = torch.optim.Adam(model.parameters(), lr=t["lr"])
    bs = t["batch_size"]
    history = {"train": [], "val": []}
    for epoch in range(t["epochs"]):
        model.train()
        idx = torch.randperm(Xtr.shape[0], device=device)
        tot = 0.0
        for b in range(0, Xtr.shape[0], bs):
            j = idx[b : b + bs]
            opt.zero_grad()
            mu, lv = model(Xtr[j])
            loss = gaussian_nll(mu, lv, ytr[j])
            loss.backward()
            opt.step()
            tot += loss.item() * len(j)
        tr = tot / Xtr.shape[0]
        model.eval()
        with torch.no_grad():
            _vmu, _vlv = [], []
            for _b in range(0, Xv.shape[0], 8192):
                _m, _l = model(Xv[_b:_b + 8192]); _vmu.append(_m); _vlv.append(_l)
            vl = float(gaussian_nll(torch.cat(_vmu), torch.cat(_vlv), yv))
        history["train"].append(tr)
        history["val"].append(vl)
        if verbose:
            print(f"epoch {epoch+1:02d}  train_nll={tr:.4f}  val_nll={vl:.4f}")
    return model, history


def r2_on_val(model, X, y, cfg, val_frac=0.2, seed=None):
    """R^2 of predicted mean vs observed on a held-out split of PRE-event windows."""
    torch.manual_seed(cfg["seed"] if seed is None else seed)
    device = next(model.parameters()).device
    n = X.shape[0]
    rng = np.random.default_rng(cfg["seed"] if seed is None else seed)
    idx = rng.permutation(n)[: int(val_frac * n)]
    Xv = torch.tensor(X[idx], dtype=torch.float32, device=device)
    model.eval()
    with torch.no_grad():
        mu, _ = model(Xv)
    return float(r2_score(y[idx], mu.cpu().numpy()))
