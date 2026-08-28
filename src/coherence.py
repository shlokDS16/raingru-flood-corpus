"""Coherence I/O and preprocessing.

- logit_sq / inv_logit_sq: the logit transform of *squared* coherence used by
  Stephenson et al. (2022), Eq. 7:  x = ln( gamma^2 / (1 - gamma^2) ).
- make_training_windows / make_detect_windows: turn a coherence stack into fixed-length
  per-pixel sequences for the GRU (next-step forecasting).
- load_stack: synthetic dict passthrough, or read a directory of coherence GeoTIFFs
  (real data; rasterio imported lazily so the core has no geospatial dependency).
"""
import os
import glob
import numpy as np


def logit_sq(coh, eps=1e-4):
    """Logit of squared coherence. Maps coherence in (0,1) to the real line."""
    g2 = np.clip(np.asarray(coh, dtype=np.float64) ** 2, eps, 1.0 - eps)
    return np.log(g2 / (1.0 - g2))


def inv_logit_sq(x):
    """Inverse of logit_sq: returns coherence in (0,1)."""
    g2 = 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))
    return np.sqrt(g2)


def _cov_flat(cov, T, H, W):
    """Normalize a covariate to [P, T]. Accepts a scene series [T] (broadcast to all
    pixels) or a per-pixel raster stack [T, H, W]."""
    cov = np.asarray(cov, dtype=np.float64)
    if cov.ndim == 1:
        if cov.shape[0] != T:
            raise ValueError(f"covariate series length {cov.shape[0]} != stack T {T}")
        return np.broadcast_to(cov[None, :], (H * W, T))
    if cov.shape == (T, H, W):
        return cov.reshape(T, H * W).T
    raise ValueError(f"covariate must be [T] or [T,H,W]; got {cov.shape}")


def make_training_windows(logit_stack, w_in, co_index, cov=None):
    """Sliding windows fully inside the PRE-event period.

    For each pixel and each k with k+w_in <= co_index-1, input = series[k:k+w_in],
    target = series[k+w_in]. Returns X [N, w_in, C], y [N].

    cov (optional, Phase 1C): exogenous forcing per epoch — a scene series [T] or a
    raster stack [T,H,W] (e.g., IMERG rain accumulated over each pair window).
    The covariate channel is TARGET-ALIGNED: channel value at window position j is
    cov[k+j+1], i.e. the forcing on the NEXT transition, so the final position carries
    the forcing at the predicted epoch. The model then learns the coherence expected
    GIVEN the forcing (rain-conditioned forecasting); the z-score flags only the excess.
    """
    T, H, W = logit_stack.shape
    flat = logit_stack.reshape(T, H * W).T          # [P, T], P = H*W
    cflat = _cov_flat(cov, T, H, W) if cov is not None else None
    X, y = [], []
    last_target = co_index - 1                        # targets must be pre-event
    for k in range(0, last_target - w_in + 1):
        win = flat[:, k : k + w_in][:, :, None]       # [P, w_in, 1]
        if cflat is not None:
            cwin = cflat[:, k + 1 : k + w_in + 1][:, :, None]   # target-aligned
            win = np.concatenate([win, cwin], axis=2)           # [P, w_in, 2]
        X.append(win)
        y.append(flat[:, k + w_in])                   # [P]
    X = np.concatenate(X, axis=0)                     # [N, w_in, C]
    y = np.concatenate(y, axis=0)                     # [N]
    return X.astype(np.float32), y.astype(np.float32)


def make_detect_windows(logit_stack, w_in, co_index, cov=None):
    """Per-pixel detection window: the last w_in PRE-event epochs predict the co-event epoch.

    Returns X [P, w_in, C] and observed co-event values y_obs [P] (logit space), P = H*W.
    cov: same convention as make_training_windows — the covariate channel is target-aligned,
    so its last position carries the forcing AT the co-event epoch (known independently of
    the SAR observation, e.g. satellite rainfall)."""
    T, H, W = logit_stack.shape
    flat = logit_stack.reshape(T, H * W).T            # [P, T]
    X = flat[:, co_index - w_in : co_index][:, :, None]
    if cov is not None:
        cflat = _cov_flat(cov, T, H, W)
        cwin = cflat[:, co_index - w_in + 1 : co_index + 1][:, :, None]
        X = np.concatenate([X, cwin], axis=2)
    y_obs = flat[:, co_index]
    return X.astype(np.float32), y_obs.astype(np.float32), (H, W)


def normalize_covariate(cov, co_index, eps=1e-6):
    """Standardize a covariate using PRE-event epochs only (indices 0..co_index-1), so no
    co-event information leaks into the normalization. Global (scene-level) statistics are
    used for both [T] and [T,H,W] inputs to keep the channel scale consistent.
    Returns (normalized covariate, {'mean':…, 'std':…})."""
    cov = np.asarray(cov, dtype=np.float64)
    pre = cov[:co_index]
    m, s = float(np.nanmean(pre)), float(np.nanstd(pre))
    s = max(s, eps)
    return (cov - m) / s, {"mean": m, "std": s}


def load_rain_series(path, n_expected=None):
    """Load a per-epoch rain series: .npy array, or CSV/TXT with the value in the last
    column (an optional first column may hold dates/labels). Index t must be the rain
    accumulated over the (t-1, t) pair window — same convention as the coherence stack."""
    if path.endswith(".npy"):
        r = np.load(path).astype(np.float64).ravel()
    else:
        raw = np.genfromtxt(path, delimiter=",", dtype=str)
        raw = np.atleast_2d(raw)
        col = raw[:, -1]
        if not _is_float(col[0]):                     # header row
            col = col[1:]
        r = np.array([float(v) for v in col], dtype=np.float64)
    if n_expected is not None and r.size != n_expected:
        raise ValueError(f"rain series has {r.size} epochs; expected {n_expected} "
                         f"(one value per coherence pair, in temporal order)")
    return r


def _is_float(s):
    try:
        float(s); return True
    except (TypeError, ValueError):
        return False


def load_stack(source):
    """Return a dict with 'stack' [T,H,W] in [0,1] and 'dates'.

    - dict input: passthrough (synthetic).
    - str path to a directory of *_corr.tif coherence rasters: read & stack (real data).
      Files are sorted by name; name your files so lexical order == temporal order.
    """
    if isinstance(source, dict):
        return source
    if isinstance(source, str) and os.path.isdir(source):
        import rasterio  # lazy: only needed for real data
        files = sorted(glob.glob(os.path.join(source, "*_corr.tif")) or
                       glob.glob(os.path.join(source, "*.tif")))
        if not files:
            raise FileNotFoundError(f"No .tif coherence rasters in {source}")
        arrs = []
        for f in files:
            with rasterio.open(f) as ds:
                arrs.append(ds.read(1).astype(np.float64))
        stack = np.stack(arrs, axis=0)
        stack = np.nan_to_num(np.clip(stack, 0.0, 1.0), nan=0.0)
        return {"stack": stack, "dates": [os.path.basename(f) for f in files],
                "co_index": len(files) - 1, "synthetic": False}
    raise ValueError("source must be a synthetic dict or a directory path of coherence rasters")
