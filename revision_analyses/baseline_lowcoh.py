"""Static baseline check (2026-12-01, CPU; added at revision stage, NOT preregistered).
AUC of the pre-event mean coherence alone (score = -base_mean) against each event's reference, on the same pixels as
the saved within-event arrays (outputs_maps_<ev>/arrays.npz), with the 16 x 16 pixel block bootstrap (1,000 draws,
rng 2026) and, for comparison, the seed-42 forecaster and CCD scores on the same pixels.
Usage (repository root): python revision_analyses/baseline_lowcoh.py [out json]"""
import json, os, sys
import numpy as np
from scipy.stats import rankdata
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))  # repository root

def wauc(order_cache, y, w):
    o, bounds = order_cache
    wp = np.add.reduceat((w * y)[o], bounds); wn = np.add.reduceat((w * ~y)[o], bounds)
    cn = np.cumsum(wn) - wn
    return float(np.sum(wp * (cn + 0.5 * wn)) / (wp.sum() * wn.sum()))

def cache(s):
    o = np.argsort(s, kind="mergesort"); v = s[o]
    return o, np.flatnonzero(np.r_[True, v[1:] != v[:-1]])

out = {}
for ev in ("k18", "k19", "sikkim", "hyd", "assam"):
    a = np.load(os.path.join(ROOT, f"outputs_maps_{ev}", "arrays.npz"))
    ref, base = a["ref"].astype(bool), a["base_mean"]
    scores = {"low_pre_coh": -base, "ccd": a["ccd_loss"], "BiGRU-A_s42": a["z_enh"], "RainGRU_s42": a["z_rain"]}
    ok = np.isfinite(base)
    for s in scores.values():
        ok &= np.isfinite(s)
    H, W = ref.shape
    blk = (np.arange(H)[:, None] // 16) * (W // 16 + 1) + np.arange(W)[None, :] // 16
    _, bid = np.unique(blk[ok], return_inverse=True); nb = bid.max() + 1
    y = ref[ok]; C = {k: cache(v[ok]) for k, v in scores.items()}
    rng = np.random.default_rng(2026); draws = {k: [] for k in C}
    for _ in range(1000):
        w = rng.multinomial(nb, np.full(nb, 1 / nb))[bid].astype(float)
        for k in C:
            draws[k].append(wauc(C[k], y, w))
    r = {"n": int(ok.sum()), "positives": int(y.sum()), "share": float(y.mean())}
    for k in C:
        d = np.array(draws[k])
        r[k] = {"auc": wauc(C[k], y, np.ones(y.size)), "ci": [float(q) for q in np.nanpercentile(d, [2.5, 97.5])]}
        if k != "low_pre_coh":
            e = np.array(draws["low_pre_coh"]) - d
            r[k]["low_minus_this_ci"] = [float(q) for q in np.nanpercentile(e, [2.5, 97.5])]
    out[ev] = r
    print(ev, f"n={r['n']} share={r['share']:.4f}", " | ".join(f"{k} {r[k]['auc']:.3f} [{r[k]['ci'][0]:.3f},{r[k]['ci'][1]:.3f}]" for k in C))
json.dump({"note": __doc__, "events": out}, open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "baseline_lowcoh.json"), "w"), indent=2)
