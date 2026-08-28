"""Anomaly detection from forecast residuals.

z = (mu_pred - x_obs) / sigma_pred   (Stephenson et al. 2022, Eq. 8)
Positive z  => observed coherence is BELOW the model's expectation => coherence loss
=> potential flood/damage. An Otsu adaptive threshold (floored at z_min) turns the
continuous z map into a binary damage-proxy mask.
"""
import numpy as np
import torch
from skimage.filters import threshold_otsu


def z_scores(model, X, y_obs, shape):
    """Return the z-score map [H, W]. X [P,w_in,1], y_obs [P] (logit space)."""
    device = next(model.parameters()).device
    model.eval()
    Xt = torch.tensor(X, dtype=torch.float32, device=device)
    mus, lvs = [], []
    with torch.no_grad():
        for _b in range(0, Xt.shape[0], 8192):
            _m, _l = model(Xt[_b:_b + 8192]); mus.append(_m.cpu().numpy()); lvs.append(_l.cpu().numpy())
    mu = np.concatenate(mus)
    sigma = np.exp(0.5 * np.concatenate(lvs))
    sigma = np.maximum(sigma, 1e-6)
    z = (mu - y_obs) / sigma
    return z.reshape(shape)


def z_from_prediction(mu, sigma, y_obs, shape):
    """z-score map from precomputed predictive mean/std (e.g., a DeepEnsemble). Positive = coherence loss."""
    sigma = np.maximum(np.asarray(sigma, dtype=np.float64), 1e-6)
    z = (np.asarray(mu, dtype=np.float64) - np.asarray(y_obs, dtype=np.float64)) / sigma
    return z.reshape(shape)


def predict_pixel_series(model, logit_series, w_in, cov_series=None):
    """Rolling next-step forecast for one pixel. Returns (idx, mu, sigma) in logit space
    for each t in [w_in, T). cov_series (optional): per-epoch covariate for this pixel,
    target-aligned like coherence.make_*_windows (value at window position j = cov at
    the NEXT epoch), required when the model was trained with an exogenous channel."""
    device = next(model.parameters()).device
    T = len(logit_series)
    idx, mus, sds = [], [], []
    model.eval()
    with torch.no_grad():
        for t in range(w_in, T):
            win = np.asarray(logit_series[t - w_in:t], dtype=np.float32)[None, :, None]
            if cov_series is not None:
                cwin = np.asarray(cov_series[t - w_in + 1:t + 1],
                                  dtype=np.float32)[None, :, None]
                win = np.concatenate([win, cwin], axis=2)
            mu, lv = model(torch.tensor(win, device=device))
            idx.append(t)
            mus.append(float(mu.cpu().numpy()[0]))
            sds.append(float(np.exp(0.5 * lv.cpu().numpy()[0])))
    return np.array(idx), np.array(mus), np.array(sds)


def adaptive_threshold(z, method="otsu", z_min=2.0):
    """Binarize a z map. Returns (mask, threshold_value)."""
    z = np.asarray(z, dtype=np.float64)
    finite = z[np.isfinite(z)]
    if method == "otsu" and finite.size and np.ptp(finite) > 1e-9:
        thr = max(float(threshold_otsu(finite)), float(z_min))
    else:
        thr = float(z_min)
    return z > thr, thr
