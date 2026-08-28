"""Classical Coherence Change Detection (CCD) baseline.

Coherence loss = gamma^2(pre-event) - gamma^2(co-event)  (Stephenson/Al-Lith Eq. 2).
Positive loss => coherence dropped => potential damage. A threshold (fixed or Otsu)
turns the continuous loss into a binary damage-proxy mask.
"""
import numpy as np
from skimage.filters import threshold_otsu


def coherence_loss(pre, co):
    """Elementwise gamma^2(pre) - gamma^2(co)."""
    pre = np.asarray(pre, dtype=np.float64)
    co = np.asarray(co, dtype=np.float64)
    return pre ** 2 - co ** 2


def threshold(loss, method="otsu", value=0.22):
    """Binarize a coherence-loss map. Returns (mask, threshold_value)."""
    loss = np.asarray(loss, dtype=np.float64)
    if method == "fixed":
        thr = float(value)
    elif method == "otsu":
        finite = loss[np.isfinite(loss)]
        # Otsu needs some spread; fall back to the fixed value on a degenerate map.
        thr = float(threshold_otsu(finite)) if finite.size and np.ptp(finite) > 1e-9 else float(value)
    else:
        raise ValueError("method must be 'otsu' or 'fixed'")
    return loss > thr, thr
