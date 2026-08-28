"""RNN-GRU coherence forecasters (probabilistic, next-step).

PlainGRU     - the Stephenson et al. (2022) style baseline: a GRU whose final state
               feeds two linear heads predicting the mean and log-variance of the next
               coherence value (logit space).
EnhancedGRU  - "our touch": a bidirectional GRU (Schuster & Paliwal 1997) with a
               temporal-attention pooling layer (Vaswani et al. 2017) over all time
               steps, feeding the same Gaussian heads. Uncertainty (log-variance) is
               predicted so the anomaly z-score is calibrated by the model's confidence.

Both: forward(x [B, T, C]) -> (mu [B], logvar [B]).  C = 1 (coherence only) or
1 + K with exogenous covariate channels (Phase 1C: rain forcing, target-aligned —
see coherence.make_*_windows(cov=...)), so the forecaster predicts the coherence
EXPECTED GIVEN the forcing and the z-score flags only the excess disruption.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class PlainGRU(nn.Module):
    def __init__(self, hidden=64, layers=2, logvar_clamp=(-8.0, 8.0), input_size=1):
        super().__init__()
        self.gru = nn.GRU(input_size=input_size, hidden_size=hidden, num_layers=layers, batch_first=True)
        self.head_mu = nn.Linear(hidden, 1)
        self.head_lv = nn.Linear(hidden, 1)
        self.clamp = logvar_clamp

    def forward(self, x):
        out, _ = self.gru(x)                 # [B, T, H]
        last = out[:, -1, :]                 # [B, H]
        mu = self.head_mu(last).squeeze(-1)
        lv = self.head_lv(last).squeeze(-1).clamp(*self.clamp)
        return mu, lv


class TemporalAttention(nn.Module):
    """Additive attention pooling over the time axis. Returns (context, weights)."""
    def __init__(self, dim):
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, h):                    # h [B, T, dim]
        w = F.softmax(self.score(h).squeeze(-1), dim=1)   # [B, T]
        ctx = torch.bmm(w.unsqueeze(1), h).squeeze(1)     # [B, dim]
        return ctx, w


class EnhancedGRU(nn.Module):
    def __init__(self, hidden=64, layers=2, logvar_clamp=(-8.0, 8.0), input_size=1):
        super().__init__()
        self.gru = nn.GRU(input_size=input_size, hidden_size=hidden, num_layers=layers,
                          batch_first=True, bidirectional=True)
        self.attn = TemporalAttention(2 * hidden)
        self.head_mu = nn.Linear(2 * hidden, 1)
        self.head_lv = nn.Linear(2 * hidden, 1)
        self.clamp = logvar_clamp

    def forward(self, x):
        out, _ = self.gru(x)                 # [B, T, 2H]
        ctx, _ = self.attn(out)              # [B, 2H]
        mu = self.head_mu(ctx).squeeze(-1)
        lv = self.head_lv(ctx).squeeze(-1).clamp(*self.clamp)
        return mu, lv


class TransformerForecaster(nn.Module):
    """Temporal Transformer encoder + attention pooling → Gaussian heads (ablation comparator)."""
    def __init__(self, hidden=64, layers=2, nhead=4, logvar_clamp=(-8.0, 8.0), input_size=1):
        super().__init__()
        self.inp = nn.Linear(input_size, hidden)
        enc = nn.TransformerEncoderLayer(d_model=hidden, nhead=nhead, dim_feedforward=2 * hidden,
                                         batch_first=True, dropout=0.0)
        self.enc = nn.TransformerEncoder(enc, num_layers=layers)
        self.attn = TemporalAttention(hidden)
        self.head_mu = nn.Linear(hidden, 1)
        self.head_lv = nn.Linear(hidden, 1)
        self.clamp = logvar_clamp

    def forward(self, x):
        h = self.enc(self.inp(x))            # [B, T, hidden]
        ctx, _ = self.attn(h)                # [B, hidden]
        mu = self.head_mu(ctx).squeeze(-1)
        lv = self.head_lv(ctx).squeeze(-1).clamp(*self.clamp)
        return mu, lv


def count_params(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def build_model(kind, cfg, input_size=1):
    m = cfg["model"]
    clamp = tuple(m["logvar_clamp"])
    if kind == "plain":
        return PlainGRU(m["hidden"], m["layers"], clamp, input_size)
    if kind == "enhanced":
        return EnhancedGRU(m["hidden"], m["layers"], clamp, input_size)
    if kind == "transformer":
        nhead = m.get("nhead", 4)
        return TransformerForecaster(m["hidden"], m["layers"], nhead, clamp, input_size)
    raise ValueError("kind must be 'plain', 'enhanced', or 'transformer'")
