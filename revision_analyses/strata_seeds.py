"""CPU only, added at revision stage (NOT preregistered; 1 December 2026).
Stratum AUCs (edges 0.45, 0.60 on the pre-event mean coherence, as src/pipeline.py) for every E1 training seed
(42, 100 to 108) of BiGRU-A and RainGRU, from the saved per-seed z maps in outputs_r1/e1_*.
Also: (a) check that seed 42 reproduces Table 4 (outputs_maps_*/metrics.json); (b) high minus low stratum, paired
over seeds (t and exact Wilcoxon, Holm over five events), and the 16 x 16 block bootstrap (1,000 draws, rng 2026)
of the seed-mean z map (stratum AUC recomputed in every draw).
Usage (repository root): python revision_analyses/strata_seeds.py . <out json>
"""
import glob, json, os, sys
import numpy as np
import scipy.stats as st
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
from stats_block_bootstrap import wauc, prep  # same weighted AUC as the seed-42 chance test

EDGES = [0.0, 0.45, 0.60, 1.0001]
EV = {"k18": ["e1_k18"], "k19": ["e1_k19"], "sikkim": ["e1_sikkim_a", "e1_sikkim_b"],
      "hyd": ["e1_hyd"], "assam": ["e1_assam_a", "e1_assam_b"]}
MODELS = {"BiGRU-A": "z_EnhancedGRU", "RainGRU": "z_RainGRU"}
MAPKEY = {"BiGRU-A": "EnhancedGRU", "RainGRU": "RainGRU"}


def auc_sel(z, ref, sel, min_flood=30):
    s, r = z[sel], ref[sel]
    ok = np.isfinite(s); s, r = s[ok], r[ok]
    if r.sum() < min_flood or r.all():
        return float("nan")
    g, ng = prep(s, r)
    return wauc(g, ng, r.astype(float), np.ones_like(s, dtype=float))


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); out = np.empty(m); run = 0.0
    for i, k in enumerate(o):
        run = max(run, min(1.0, (m - i) * p[k])); out[k] = run
    return out.tolist()


def main(root, outp):
    rng = np.random.default_rng(2026)
    res = {"note": __doc__, "events": {}}
    for ev, folders in EV.items():
        base = np.load(f"{root}/outputs_r1/{folders[0]}/arrays.npz")
        bm, ref = base["base_mean"], base["ref"] > 0
        strat = np.digitize(bm, EDGES[1:-1])  # 0 low, 1 mid, 2 high
        files = sorted(f for d in folders for f in glob.glob(f"{root}/outputs_r1/{d}/arrays_seed*.npz"))
        mp = json.load(open(f"{root}/outputs_maps_{ev}/metrics.json"))["stratified"]
        mref = np.load(f"{root}/outputs_maps_{ev}/arrays.npz")["ref"] > 0
        e = {"ref_equal_maps": bool((mref == ref).all()), "n_ref": int(ref.sum()),
             "share": [float((ref & (strat == k)).sum() / ref.sum()) for k in range(3)], "models": {}}
        for mname, key in MODELS.items():
            per, zs = {}, []
            for f in files:
                a = np.load(f); assert (a["ref"] == ref).all()
                sd = os.path.basename(f)[len("arrays_seed"):-4]
                z = a[key].astype(float); zs.append(z)
                per[sd] = [auc_sel(z, ref, strat == k) for k in range(3)]
            arr = np.array([per[s] for s in sorted(per)])
            hl = arr[:, 2] - arr[:, 0]
            zm = np.nanmean(np.stack(zs), axis=0)
            # block bootstrap of the seed-mean z: high and low stratum AUC per draw
            ok = np.isfinite(zm); H, W = ref.shape
            rr, cc = np.nonzero(ok); blk = (rr // 16) * ((W + 15) // 16) + cc // 16
            ub, bidx = np.unique(blk, return_inverse=True)
            y, s, sg = ref[ok].astype(float), zm[ok], strat[ok]
            pts, grp = [], []
            for k in range(3):
                m = sg == k; g, ng = prep(s[m], y[m]); grp.append((m, g, ng))
                pts.append(wauc(g, ng, y[m], np.ones(m.sum())))
            boot = np.full((1000, 3), np.nan)
            for i in range(1000):
                w = rng.multinomial(len(ub), np.full(len(ub), 1.0 / len(ub)))[bidx].astype(float)
                for k, (m, g, ng) in enumerate(grp):
                    ym, wm = y[m], w[m]
                    if (wm * ym).sum() > 0 and (wm * (1 - ym)).sum() > 0:
                        boot[i, k] = wauc(g, ng, ym, wm)
            d = boot[:, 2] - boot[:, 0]; d = d[np.isfinite(d)]
            e["models"][mname] = {
                "per_seed": per, "seed42_table4": [mp[MAPKEY[mname]][k]["auc"] for k in range(3)],
                "mean": np.nanmean(arr, 0).tolist(), "sd": np.nanstd(arr, 0, ddof=1).tolist(),
                "ci95_halfwidth": (st.t.ppf(0.975, len(arr) - 1) * np.nanstd(arr, 0, ddof=1) / np.sqrt(len(arr))).tolist(),
                "high_minus_low_mean": float(hl.mean()), "high_minus_low_min": float(hl.min()),
                "high_minus_low_max": float(hl.max()), "n_seeds": len(arr),
                "p_t": float(st.ttest_1samp(hl, 0).pvalue), "p_wilcoxon": float(st.wilcoxon(hl).pvalue),
                "seedmean_z_strata": pts, "seedmean_hl": pts[2] - pts[0],
                "boot_hl_ci95": np.percentile(d, [2.5, 97.5]).tolist(),
                "boot_hl_p": float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))}
            print(ev, mname, np.round(e["models"][mname]["mean"], 3), "s42", np.round(per["42"], 3),
                  "t4", np.round(e["models"][mname]["seed42_table4"], 3), "hl", round(hl.mean(), 3),
                  "boot", np.round(e["models"][mname]["boot_hl_ci95"], 3), flush=True)
        res["events"][ev] = e
    for mname in MODELS:
        evs = list(EV)
        for key in ("p_t", "p_wilcoxon"):
            h = holm([res["events"][v]["models"][mname][key] for v in evs])
            for v, hv in zip(evs, h):
                res["events"][v]["models"][mname][key + "_holm"] = hv
    json.dump(res, open(outp, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
