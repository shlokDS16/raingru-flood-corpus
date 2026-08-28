"""Deep ensembles for calibrated uncertainty (Lakshminarayanan et al. 2017).

Train N forecasters from different seeds; combine into a predictive distribution whose
variance is aleatoric (mean of members' predicted variances) + epistemic (variance of
members' means). This yields a better-calibrated anomaly z-score than a single model.
"""
import numpy as np
import torch
import train as TR


class DeepEnsemble:
    def __init__(self, models):
        self.models = models

    @classmethod
    def train(cls, build_fn, X, y, cfg, n_members=5, base_seed=0, verbose=False):
        models = []
        for i in range(n_members):
            m, _ = TR.train_model(build_fn(), X, y, cfg, seed=base_seed + i, verbose=verbose)
            models.append(m)
        return cls(models)

    def predict_musigma(self, X, bs=8192):
        """Return combined predictive mean and standard deviation (numpy)."""
        device = next(self.models[0].parameters()).device
        Xt = torch.tensor(X, dtype=torch.float32, device=device)
        mus, vars = [], []
        for m in self.models:
            m.eval()
            mm, vv = [], []
            with torch.no_grad():
                for b in range(0, Xt.shape[0], bs):
                    mu, lv = m(Xt[b:b + bs]); mm.append(mu.cpu().numpy()); vv.append(np.exp(lv.cpu().numpy()))
            mus.append(np.concatenate(mm))
            vars.append(np.concatenate(vv))
        mus = np.stack(mus)                      # [M, N]
        vars = np.stack(vars)                    # [M, N]
        mu_bar = mus.mean(0)
        total_var = vars.mean(0) + mus.var(0)    # aleatoric + epistemic
        return mu_bar, np.sqrt(np.maximum(total_var, 1e-12))
