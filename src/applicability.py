"""Applicability envelope (Phase 1C, contribution C2).

Quantifies WHERE coherence-based damage proxies can be trusted: detection skill as a
function of pre-event (baseline) coherence — the effect measured in the 2018/2019
Kerala diagnostic (skill rises monotonically with baseline coherence in both events)
and asserted qualitatively by the UN-SPIDER coherence recommended practice.

- baseline_stats:    per-pixel pre-event coherence statistics.
- stratified_metrics: AUC / PR-AUC / flood share per baseline-coherence stratum.
- envelope_curve:    skill-vs-baseline curve on quantile bins (the paper figure).
- fit_envelope / applicability_map: pool curves from TRAINING events, then predict a
  per-pixel expected-skill map for a NEW event from its baseline coherence alone —
  the deliverable "can you trust coherence here?" product.
"""
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score


def baseline_stats(stack, co_index):
    """Per-pixel statistics over the PRE-event epochs [0, co_index).
    Returns dict of 2D arrays: mean, std, cv (std/mean)."""
    pre = np.asarray(stack, dtype=np.float64)[:co_index]
    m = pre.mean(axis=0)
    s = pre.std(axis=0)
    return {"mean": m, "std": s, "cv": s / np.maximum(m, 1e-6)}


def _bin_auc(score, ref, sel, min_flood=30):
    """AUC/PR-AUC of score vs ref restricted to boolean selection sel.
    Returns (auc, pr_auc, n, n_flood); NaNs when a class is missing/too small."""
    s = score[sel]
    r = ref[sel]
    n, nf = int(sel.sum()), int(r.sum())
    if nf < min_flood or nf == n or n == 0:
        return float("nan"), float("nan"), n, nf
    ok = np.isfinite(s)
    s, r = s[ok], r[ok]
    if r.min() == r.max():
        return float("nan"), float("nan"), n, nf
    return (float(roc_auc_score(r.astype(int), s)),
            float(average_precision_score(r.astype(int), s)), n, nf)


def stratified_metrics(score, ref, strat, edges, min_flood=30):
    """Skill per stratum of `strat` (e.g., baseline mean coherence) with explicit bin
    `edges` [e0, e1, ..., eK]. Returns a list of per-bin dicts."""
    score = np.asarray(score, dtype=np.float64).ravel()
    ref = np.asarray(ref, dtype=bool).ravel()
    strat = np.asarray(strat, dtype=np.float64).ravel()
    total_flood = max(int(ref.sum()), 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (strat >= lo) & (strat < hi)
        auc, pr, n, nf = _bin_auc(score, ref, sel, min_flood)
        out.append({"lo": float(lo), "hi": float(hi), "n": n, "frac_aoi": n / strat.size,
                    "n_flood": nf, "flood_share": nf / total_flood,
                    "auc": auc, "pr_auc": pr})
    return out


def envelope_curve(score, ref, base_mean, n_bins=8, min_flood=30):
    """Skill vs baseline coherence on EQUAL-COUNT (quantile) bins of base_mean.
    Returns {'centers': [...], 'auc': [...], 'pr_auc': [...], 'bins': stratified list}."""
    b = np.asarray(base_mean, dtype=np.float64).ravel()
    qs = np.quantile(b, np.linspace(0, 1, n_bins + 1))
    qs[-1] += 1e-9                                     # include the max in the last bin
    qs = np.unique(qs)                                 # collapse degenerate edges
    bins = stratified_metrics(score, ref, b, qs, min_flood)
    centers = [0.5 * (d["lo"] + d["hi"]) for d in bins]
    return {"centers": centers,
            "auc": [d["auc"] for d in bins],
            "pr_auc": [d["pr_auc"] for d in bins],
            "bins": bins}


def fit_envelope(curves):
    """Pool envelope curves from one or more TRAINING events into a single monotonic-x
    lookup: sorted (baseline coherence -> expected AUC), NaN bins dropped.
    Returns {'x': [...], 'y': [...]} for use with applicability_map."""
    xs, ys = [], []
    for c in curves:
        for x, y in zip(c["centers"], c["auc"]):
            if np.isfinite(y):
                xs.append(float(x)); ys.append(float(y))
    if not xs:
        raise ValueError("no finite envelope points to fit")
    order = np.argsort(xs)
    xs = np.asarray(xs)[order]; ys = np.asarray(ys)[order]
    # average duplicate/near-duplicate x by simple grouping on rounded x
    xr = np.round(xs, 3)
    ux = np.unique(xr)
    y_avg = np.array([ys[xr == u].mean() for u in ux])
    return {"x": ux.tolist(), "y": y_avg.tolist()}


def applicability_map(base_mean, envelope):
    """Per-pixel expected skill (AUC) for a NEW event, interpolated from a fitted
    envelope on the pixel's baseline coherence. Extrapolation is clamped to the end
    values. Returns a 2D array — the 'where can coherence be trusted' map."""
    x = np.asarray(envelope["x"], dtype=np.float64)
    y = np.asarray(envelope["y"], dtype=np.float64)
    b = np.asarray(base_mean, dtype=np.float64)
    return np.interp(b, x, y, left=y[0], right=y[-1])
