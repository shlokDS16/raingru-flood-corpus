"""Quantitative validation — the rigor the source demonstrations lacked.

binary_metrics: precision, recall, F1, IoU(=CSI), Cohen's kappa, overall accuracy + counts.
auc_score:      ROC-AUC of the continuous anomaly score vs the reference (threshold-free).
apply_water_mask: drop detections over permanent water so metrics reflect *new* flooding.
"""
import numpy as np
from sklearn.metrics import roc_auc_score


def binary_metrics(pred_mask, ref_mask):
    p = np.asarray(pred_mask, dtype=bool).ravel()
    r = np.asarray(ref_mask, dtype=bool).ravel()
    tp = int(np.sum(p & r)); fp = int(np.sum(p & ~r))
    fn = int(np.sum(~p & r)); tn = int(np.sum(~p & ~r))
    n = tp + fp + fn + tn
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) else 0.0
    acc = (tp + tn) / n if n else 0.0
    pe = (((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n)) if n else 0.0
    kappa = (acc - pe) / (1 - pe) if (1 - pe) > 1e-12 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "iou": iou,
            "kappa": kappa, "accuracy": acc, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def auc_score(score, ref_mask):
    """ROC-AUC of a continuous score (e.g., z or coherence-loss) against the reference."""
    s = np.asarray(score, dtype=np.float64).ravel()
    r = np.asarray(ref_mask, dtype=bool).ravel()
    ok = np.isfinite(s)
    s, r = s[ok], r[ok]
    if r.min() == r.max():        # only one class present
        return float("nan")
    return float(roc_auc_score(r.astype(int), s))


def apply_water_mask(mask, water):
    """Zero out detections where `water` (permanent water) is True."""
    if water is None:
        return np.asarray(mask, dtype=bool)
    return np.asarray(mask, dtype=bool) & ~np.asarray(water, dtype=bool)


def pr_auc(score, ref_mask):
    """Area under the precision-recall curve (average precision) — robust to class imbalance."""
    from sklearn.metrics import average_precision_score
    s = np.asarray(score, dtype=np.float64).ravel()
    r = np.asarray(ref_mask, dtype=bool).ravel()
    ok = np.isfinite(s); s, r = s[ok], r[ok]
    if r.min() == r.max():
        return float("nan")
    return float(average_precision_score(r.astype(int), s))


def bootstrap_ci(pred_mask, ref_mask, metric="f1", n=1000, seed=0, alpha=0.05):
    """Nonparametric bootstrap confidence interval for a binary metric.
    Returns {point, lo, hi} at the (1-alpha) level."""
    p = np.asarray(pred_mask, dtype=bool).ravel()
    r = np.asarray(ref_mask, dtype=bool).ravel()
    rng = np.random.default_rng(seed)
    N = p.size
    vals = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, N, N)
        vals[i] = binary_metrics(p[idx], r[idx])[metric]
    return {"point": binary_metrics(p, r)[metric],
            "lo": float(np.percentile(vals, 100 * alpha / 2)),
            "hi": float(np.percentile(vals, 100 * (1 - alpha / 2)))}


def regression_calibration(mu, sigma, y, levels=(0.5, 0.8, 0.9, 0.95)):
    """Calibration of a Gaussian forecaster: empirical vs nominal central-interval coverage.
    A well-calibrated model has empirical coverage ~ nominal at each level.
    Returns {level: empirical_coverage, ..., 'calibration_error': mean|emp-nom|}."""
    from scipy.stats import norm
    mu = np.asarray(mu, dtype=np.float64)
    sigma = np.maximum(np.asarray(sigma, dtype=np.float64), 1e-9)
    y = np.asarray(y, dtype=np.float64)
    out, errs = {}, []
    for L in levels:
        zc = norm.ppf(0.5 + L / 2.0)
        cov = float(np.mean(np.abs(y - mu) <= zc * sigma))
        out[float(L)] = cov
        errs.append(abs(cov - L))
    out["calibration_error"] = float(np.mean(errs))
    return out
