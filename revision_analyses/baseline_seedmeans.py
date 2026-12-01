"""Static baseline against the multi-seed forecasters (2026-12-01, CPU; added at revision stage, NOT preregistered).
Extends baseline_lowcoh.py, whose forecaster values are seed 42 only.
(a) Within events: AUC of minus the pre-event mean coherence (score fixed as low coherence first) against the AUC of each
    of the ten E1 seeds (42, 100 to 108) of GRU, BiGRU-A and RainGRU, on the same pixels (finite z of that seed), from
    outputs_r1/e1_*/arrays_seed*.npz; plus the 16 x 16 block bootstrap (1,000 draws, rng 2026) of
    static minus the seed-mean-z AUC (the E1 chance-test convention).
(b) Across events: the same comparison for the five E2 base seeds (10 to 50) of every cross-event case and arm, from the
    saved transfer arrays (z, ref and the recipient's base_mean in one file), so pixels are identical by construction.
Usage (repository root): python revision_analyses/baseline_seedmeans.py . <out json>
"""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments"))
from stats_block_bootstrap import prep, wauc  # same weighted AUC as the seed-42 chance test and Supplement S19

ROOT, OUT = sys.argv[1], sys.argv[2]
EV = {"k18": ["e1_k18"], "k19": ["e1_k19"], "sikkim": ["e1_sikkim_a", "e1_sikkim_b"],
      "hyd": ["e1_hyd"], "assam": ["e1_assam_a", "e1_assam_b"]}
MODELS = {"GRU": "z_PlainGRU", "BiGRU-A": "z_EnhancedGRU", "RainGRU": "z_RainGRU"}
CASES = {
    "K18->K19": ("e3_k1819_real", "e3_k1819_uncond", "A_to_B"), "K19->K18": ("e3_k1819_real", "e3_k1819_uncond", "B_to_A"),
    "K18->Sikkim": ("e2_k18_sikkim_rain", "e2_k18_sikkim_uncond", "A_to_B"),
    "Sikkim->K18": ("e2_k18_sikkim_rain", "e2_k18_sikkim_uncond", "B_to_A"),
    "K18->Hyd": ("e2_k18_hyd_rain", "e2_k18_hyd_uncond", "A_to_B"), "Hyd->K18": ("e2_k18_hyd_rain", "e2_k18_hyd_uncond", "B_to_A"),
    "Assam->K18": ("e3_assam_k18_real", "e3_assam_k18_uncond", "A_to_B"),
    "K18->Assam": ("e3_assam_k18_real", "e3_assam_k18_uncond", "B_to_A"),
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


res = {"note": __doc__, "within": {}, "cross": {}}
for ev, folders in EV.items():
    base = np.load(f"{ROOT}/outputs_r1/{folders[0]}/arrays.npz")
    ref, static = base["ref"] > 0, -base["base_mean"].astype(float)
    files = sorted(f for d in folders for f in glob.glob(f"{ROOT}/outputs_r1/{d}/arrays_seed*.npz"))
    e = {"n_seeds_files": len(files)}
    for m, key in MODELS.items():
        rows, zs = [], []
        for f in files:
            a = np.load(f); assert (a["ref"] == ref).all()
            z = a[key].astype(float); zs.append(z)
            ok = np.isfinite(z) & np.isfinite(static)
            y = ref[ok].astype(float)
            rows.append((os.path.basename(f), auc(z[ok], y), auc(static[ok], y)))
        # the b halves repeat seed 42; keep one row per seed (as E1)
        seen, uniq = set(), []
        for r, z in zip(rows, zs):
            if r[0] not in seen:
                seen.add(r[0]); uniq.append((r, z))
        fa = np.array([r[1] for r, _ in uniq]); sa = np.array([r[2] for r, _ in uniq])
        ci, d0 = boot_diff(ref, static, np.nanmean(np.stack([z for _, z in uniq]), 0))
        e[m] = {"n_seeds": len(uniq), "auc_mean": float(fa.mean()), "auc_min": float(fa.min()), "auc_max": float(fa.max()),
                "static_auc": float(sa.mean()), "static_minus_mean": float(sa.mean() - fa.mean()),
                "static_minus_seed_min": float((sa - fa).min()), "static_minus_seed_max": float((sa - fa).max()),
                "boot_static_minus_seedmean_z": d0, "boot_ci95": ci}
        print(ev, m, len(uniq), "mean", round(fa.mean(), 3), "static", round(sa.mean(), 3),
              "diff", round(sa.mean() - fa.mean(), 3), "seed range", round((sa - fa).min(), 3), round((sa - fa).max(), 3),
              "boot", np.round(ci, 3), flush=True)
    res["within"][ev] = e
for case, (fc, fu, d) in CASES.items():
    rec = {}
    for arm, f in (("cond", fc), ("uncond", fu)):
        fa, sa, zs = [], [], []
        for s in (10, 20, 30, 40, 50):
            a = np.load(f"{ROOT}/outputs_r1/{f}/arrays_{d}_seed{s}.npz")
            z, ref, st_ = a["z"].astype(float), a["ref"] > 0, -a["base_mean"].astype(float)
            ok = np.isfinite(z) & np.isfinite(st_)
            y = ref[ok].astype(float)
            fa.append(auc(z[ok], y)); sa.append(auc(st_[ok], y)); zs.append(z)
        fa, sa = np.array(fa), np.array(sa)
        ci, d0 = boot_diff(ref, st_, np.nanmean(np.stack(zs), 0))
        rec[arm] = {"auc_mean": float(fa.mean()), "static_auc": float(sa.mean()), "static_auc_range": [float(sa.min()), float(sa.max())],
                    "static_minus_mean": float(sa.mean() - fa.mean()), "static_minus_seed_min": float((sa - fa).min()),
                    "boot_static_minus_seedmean_z": d0, "boot_ci95": ci}
        print(case, arm, "mean", round(fa.mean(), 3), "static", round(sa.mean(), 3), "diff", round(sa.mean() - fa.mean(), 3),
              "min", round((sa - fa).min(), 3), "boot", np.round(ci, 3), flush=True)
    res["cross"][case] = rec
json.dump(res, open(OUT, "w"), indent=1)
