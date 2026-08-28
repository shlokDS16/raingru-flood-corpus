"""Figure generation (matplotlib, Agg backend). Every synthetic figure carries a
'SYNTHETIC DEMONSTRATION' banner so it can never be mistaken for a real result.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BANNER = "SYNTHETIC DEMONSTRATION — not a real result"


def _finalize(fig, title, outpath, synthetic, top=0.90):
    fig.suptitle(title, fontsize=12, y=0.98)
    fig.tight_layout(rect=[0, 0.05, 1, top + 0.06])
    if synthetic:
        fig.text(0.5, 0.012, BANNER, ha="center", va="bottom", fontsize=8.5,
                 color="white", bbox=dict(boxstyle="round", fc="#b00020", ec="none"))
    fig.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return outpath


def map_panel(maps, outpath, title="Damage-proxy maps", synthetic=True, cmap="Reds"):
    """maps: ordered dict name -> 2D array (bool or float)."""
    n = len(maps)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3.6))
    if n == 1:
        axes = [axes]
    for ax, (name, arr) in zip(axes, maps.items()):
        arr = np.asarray(arr, dtype=float)
        ax.imshow(arr, cmap=cmap, vmin=0, vmax=max(1e-9, np.nanmax(arr)))
        ax.set_title(name, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    return _finalize(fig, title, outpath, synthetic)


def zscore_hist(z, ref_mask, outpath, synthetic=True):
    z = np.asarray(z).ravel(); r = np.asarray(ref_mask, bool).ravel()
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.hist(z[~r], bins=60, alpha=0.6, label="reference: undamaged", color="#4c78a8", density=True)
    ax.hist(z[r], bins=60, alpha=0.6, label="reference: damaged", color="#e45756", density=True)
    ax.set_xlabel("anomaly z-score  (predicted − observed) / σ")
    ax.set_ylabel("density"); ax.legend(fontsize=8)
    return _finalize(fig, "z-score separation", outpath, synthetic)


def roc_panel(scores, outpath, synthetic=True):
    """scores: name -> (score_array, ref_mask)."""
    from sklearn.metrics import roc_curve, roc_auc_score
    fig, ax = plt.subplots(figsize=(4.8, 4.6))
    for name, (s, ref) in scores.items():
        s = np.asarray(s).ravel(); r = np.asarray(ref, bool).ravel()
        ok = np.isfinite(s); s, r = s[ok], r[ok]
        if r.min() == r.max():
            continue
        fpr, tpr, _ = roc_curve(r.astype(int), s)
        ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(r.astype(int), s):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.6)
    ax.set_xlabel("false-positive rate"); ax.set_ylabel("true-positive rate")
    ax.legend(fontsize=8, loc="best")
    return _finalize(fig, "ROC — anomaly score", outpath, synthetic)


def metric_bars(metrics, outpath, keys=("f1", "iou", "kappa"), synthetic=True):
    """metrics: name -> dict with keys."""
    names = list(metrics.keys())
    x = np.arange(len(keys)); w = 0.8 / max(1, len(names))
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    for i, nm in enumerate(names):
        ax.bar(x + i * w, [metrics[nm].get(k, 0) for k in keys], w, label=nm)
    ax.set_xticks(x + w * (len(names) - 1) / 2); ax.set_xticklabels([k.upper() for k in keys])
    ax.set_ylim(0, 1.05); ax.set_ylabel("score"); ax.legend(fontsize=8)
    return _finalize(fig, "Validation metrics by method", outpath, synthetic)


def reliability_curve(cal, outpath, synthetic=True, label="ensemble"):
    """cal = validate.regression_calibration output. Plots nominal vs empirical coverage."""
    levels = sorted(k for k in cal if isinstance(k, float))
    emp = [cal[k] for k in levels]
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.6, label="ideal")
    ax.plot(levels, emp, "-o", color="#4c78a8", label=f"{label} (ECE={cal['calibration_error']:.3f})")
    ax.set_xlabel("nominal coverage"); ax.set_ylabel("empirical coverage")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.legend(fontsize=8, loc="best")
    return _finalize(fig, "Uncertainty calibration (reliability)", outpath, synthetic)


def pr_curve(scores, outpath, synthetic=True):
    """scores: name -> (score_array, ref_mask)."""
    from sklearn.metrics import precision_recall_curve, average_precision_score
    fig, ax = plt.subplots(figsize=(4.8, 4.6))
    for name, (s, ref) in scores.items():
        s = np.asarray(s).ravel(); r = np.asarray(ref, bool).ravel()
        ok = np.isfinite(s); s, r = s[ok], r[ok]
        if r.min() == r.max():
            continue
        pr, rc, _ = precision_recall_curve(r.astype(int), s)
        ax.plot(rc, pr, label=f"{name} (AP={average_precision_score(r.astype(int), s):.3f})")
    ax.set_xlabel("recall"); ax.set_ylabel("precision"); ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8, loc="best")
    return _finalize(fig, "Precision–Recall", outpath, synthetic)


def envelope_plot(curves, outpath, synthetic=True):
    """Applicability envelope: detection skill (AUC) vs baseline coherence.
    curves: label -> envelope_curve() output (finite bins plotted)."""
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    for label, c in curves.items():
        x = np.asarray(c["centers"], float); y = np.asarray(c["auc"], float)
        ok = np.isfinite(y)
        ax.plot(x[ok], y[ok], "-o", ms=4, label=label)
    ax.axhline(0.5, color="k", ls="--", lw=0.8, alpha=0.6)
    ax.text(0.02, 0.505, "chance", fontsize=7, alpha=0.7)
    ax.set_xlabel("baseline (pre-event mean) coherence")
    ax.set_ylabel("ROC-AUC of anomaly score")
    ax.set_ylim(0.3, 1.0); ax.legend(fontsize=8, loc="best")
    return _finalize(fig, "Applicability envelope — skill vs baseline coherence",
                     outpath, synthetic)


def pixel_timeseries(obs_coh, pred_idx, mu_logit, sd_logit, co_index, outpath,
                     inv_fn, synthetic=True):
    """obs_coh: full observed coherence series [T]; pred_* from detect.predict_pixel_series."""
    T = len(obs_coh)
    mu_coh = inv_fn(mu_logit)
    lo = inv_fn(mu_logit - 2 * sd_logit); hi = inv_fn(mu_logit + 2 * sd_logit)
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    ax.plot(range(T), obs_coh, "-o", ms=3, color="#333333", label="observed coherence")
    ax.plot(pred_idx, mu_coh, "-", color="#4c78a8", label="RNN predicted mean")
    ax.fill_between(pred_idx, lo, hi, color="#4c78a8", alpha=0.2, label="±2σ")
    ax.axvline(co_index, color="#e45756", ls="--", lw=1)
    ax.plot([co_index], [obs_coh[co_index]], "*", ms=13, color="#e45756", label="co-event (observed)")
    ax.set_xlabel("epoch"); ax.set_ylabel("coherence"); ax.set_ylim(0, 1)
    ax.legend(fontsize=8, loc="lower left")
    return _finalize(fig, "Coherence time series — sample damaged pixel", outpath, synthetic)
