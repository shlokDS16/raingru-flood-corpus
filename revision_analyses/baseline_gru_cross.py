"""Static baseline against the cross-event plain GRU ensembles of D17 (2026-12-01, CPU; added at revision stage,
NOT preregistered).  Same method as baseline_seedmeans.py part (b): the five base seeds (10 to 50) of every case, from
the saved transfer arrays (z, ref and the recipient's base_mean in one file), and the 16 x 16 pixel block bootstrap
(1,000 draws, rng 2026) of static minus the seed-mean-z AUC.
Usage (repository root): python revision_analyses/baseline_gru_cross.py . <out json>
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments"))
from stats_block_bootstrap import prep, wauc

ROOT, OUT = sys.argv[1], sys.argv[2]
CASES = {
    "K18->K19": ("d17_k18_k19_gru", "A_to_B"), "K19->K18": ("d17_k18_k19_gru", "B_to_A"),
    "K18->Sikkim": ("d17_k18_sikkim_gru", "A_to_B"), "Sikkim->K18": ("d17_k18_sikkim_gru", "B_to_A"),
    "K18->Hyd": ("d17_k18_hyd_gru", "A_to_B"), "Hyd->K18": ("d17_k18_hyd_gru", "B_to_A"),
    "Assam->K18": ("d17_assam_k18_gru", "A_to_B"), "K18->Assam": ("d17_assam_k18_gru", "B_to_A"),
}
rng = np.random.default_rng(2026)


def auc(s, y):
    g, ng = prep(s, y)
    return wauc(g, ng, y, np.ones_like(y))


def boot_diff(ref, static, zmean, n=1000):
    ok = np.isfinite(zmean) & np.isfinite(static)
    H, W = ref.shape
    rr, cc = np.nonzero(ok)
    blk = (rr // 16) * ((W + 15) // 16) + cc // 16
    ub, bidx = np.unique(blk, return_inverse=True)
    y = ref[ok].astype(float)
    gs, gz = prep(static[ok], y), prep(zmean[ok].astype(float), y)
    d = np.empty(n)
    for i in range(n):
        w = rng.multinomial(len(ub), np.full(len(ub), 1.0 / len(ub)))[bidx].astype(float)
        d[i] = wauc(*gs, y, w) - wauc(*gz, y, w)
    return [float(q) for q in np.percentile(d, [2.5, 97.5])], float(wauc(*gs, y, np.ones_like(y)) - wauc(*gz, y, np.ones_like(y)))


res = {"note": __doc__, "cross": {}}
m = np.load(f"{ROOT}/outputs_maps_sikkim/arrays.npz")  # pre-event mean coherence, reference against the rest of the grid
b_, r_ = m["base_mean"].astype(float), m["ref"] > 0
res["sikkim_pre_coh"] = {"ref_mean": float(b_[r_ & np.isfinite(b_)].mean()),
                         "rest_mean": float(b_[~r_ & np.isfinite(b_)].mean())}
for case, (folder, d) in CASES.items():
    fa, sa, zs = [], [], []
    for s in (10, 20, 30, 40, 50):
        a = np.load(f"{ROOT}/outputs_r1/{folder}/arrays_{d}_seed{s}.npz")
        z, ref, st_ = a["z"].astype(float), a["ref"] > 0, -a["base_mean"].astype(float)
        ok = np.isfinite(z) & np.isfinite(st_)
        y = ref[ok].astype(float)
        fa.append(auc(z[ok], y)); sa.append(auc(st_[ok], y)); zs.append(z)
    fa, sa = np.array(fa), np.array(sa)
    ci, d0 = boot_diff(ref, st_, np.nanmean(np.stack(zs), 0))
    res["cross"][case] = {"auc_mean": float(fa.mean()), "auc_min": float(fa.min()), "auc_max": float(fa.max()),
                          "static_auc": float(sa.mean()), "static_auc_range": [float(sa.min()), float(sa.max())],
                          "static_minus_mean": float(sa.mean() - fa.mean()), "static_minus_seed_min": float((sa - fa).min()),
                          "boot_static_minus_seedmean_z": d0, "boot_ci95": ci}
    r = res["cross"][case]
    print(case, "mean", round(r["auc_mean"], 4), "seeds", round(r["auc_min"], 3), round(r["auc_max"], 3), "static",
          round(r["static_auc"], 3), "diff", round(r["static_minus_mean"], 3), "min", round(r["static_minus_seed_min"], 3),
          "boot", np.round(ci, 3), flush=True)
json.dump(res, open(OUT, "w"), indent=1)
