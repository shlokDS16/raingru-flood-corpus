"""R1-E1 analysis (preregistered in 04_EXPERIMENT_PLAN_P2.md, section E1). CPU only.

Multi-seed within-event performance (Table 4). Training seeds 42, 100 to 108 (n = 10); configuration seed 42.
Per event and model (GRU = PlainGRU, BiGRU-A = EnhancedGRU, RainGRU; CCD deterministic):
  mean, SD, 95% CI (t, df = n - 1) of AUC and PR-AUC, from the pipeline's seeds.json (cross-checked against an AUC
  recomputed here from arrays_seed<s>.npz).
Tests per event, paired across seeds: RainGRU - BiGRU-A and BiGRU-A - GRU, two-sided paired t-test and Wilcoxon
  signed-rank; each recurrent model - CCD as a one-sample t-test against the CCD value. Holm correction within each
  family of five events (family = contrast x metric x test).
Decision rule (fixed in the plan): a text claim resting on a difference under 0.05 AUC is kept only if the paired
  test survives Holm at 0.05. Applied here conservatively: "survives" = paired t AND Wilcoxon both Holm p < 0.05.
Chance test: spatial block bootstrap (16 x 16 px blocks, 1,000 resamples, rng 2026) of the seed-mean AUC: in each
  draw the same block weights score every seed's z map, and the AUC is averaged over seeds. Distinguishable from 0.5
  only if the 95% percentile interval excludes 0.5. CCD (one map) gets the same interval.
Usage (repository root): CUDA_VISIBLE_DEVICES=-1 python experiments/analyse_e1.py . <out json> [--allow-partial]
"""
import json
import os
import sys

import numpy as np
import scipy.stats as st

B, NBOOT, RNG = 16, 1000, 2026
SEEDS = [42] + list(range(100, 109))
EVENTS = {"k18": ["e1_k18"], "k19": ["e1_k19"], "hyd": ["e1_hyd"],
          "assam": ["e1_assam_a", "e1_assam_b"], "sikkim": ["e1_sikkim_a", "e1_sikkim_b"]}
MODELS = {"GRU": "PlainGRU", "BiGRU-A": "EnhancedGRU", "RainGRU": "RainGRU"}
ZKEY = {"PlainGRU": "z_PlainGRU", "EnhancedGRU": "z_EnhancedGRU", "RainGRU": "z_RainGRU"}
CONTRASTS = [("RainGRU", "BiGRU-A"), ("BiGRU-A", "GRU")]


def prep(score):
    u, inv = np.unique(score, return_inverse=True)
    return inv, len(u)


def wauc(g, ng, y, w):
    pw = np.bincount(g, weights=w * y, minlength=ng)
    nw = np.bincount(g, weights=w * (1 - y), minlength=ng)
    below = np.cumsum(nw) - nw
    return float((pw * (below + 0.5 * nw)).sum() / (pw.sum() * nw.sum()))


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    return adj.tolist()


def summary(v):
    v = np.asarray(v, float)
    n = len(v)
    m, sd = float(v.mean()), float(v.std(ddof=1)) if n > 1 else float("nan")
    h = float(st.t.ppf(0.975, n - 1) * sd / np.sqrt(n)) if n > 1 else float("nan")
    return {"n": n, "mean": m, "sd": sd, "ci95": [m - h, m + h], "min": float(v.min()), "max": float(v.max())}


def load_event(root, ev, allow_partial):
    per = {m: {} for m in MODELS.values()}
    ccd, jobs = None, []
    for job in EVENTS[ev]:
        d = os.path.join(root, "outputs_r1", job)
        if not (os.path.exists(os.path.join(d, "DONE")) and os.path.exists(os.path.join(d, "seeds.json"))):
            if allow_partial:
                continue
            raise SystemExit(f"{job} not finished (no DONE/seeds.json); use --allow-partial for a provisional run")
        s = json.load(open(os.path.join(d, "seeds.json")))
        if s.get("config_seed") != 42:
            raise SystemExit(f"{job}: config_seed {s.get('config_seed')} != 42")
        if ccd is None:
            ccd = s["ccd"]
        elif abs(ccd["auc"] - s["ccd"]["auc"]) > 1e-9:
            raise SystemExit(f"{job}: CCD differs between job parts")
        for m in per:
            for seed, v in s["models"][m].items():
                if int(seed) in per[m]:
                    raise SystemExit(f"{job}: duplicate seed {seed}")
                per[m][int(seed)] = (v["auc"], v["pr_auc"], d)
        jobs.append(job)
    return per, ccd, jobs


def main(root, outp, allow_partial):
    rng = np.random.default_rng(RNG)
    res = {"method": __doc__.strip().splitlines()[0], "seeds_planned": SEEDS, "events": {}, "tests": {},
           "decision_rule": "kept if |diff| >= 0.05 or (paired t AND Wilcoxon Holm p < 0.05); else 'no detectable "
                            "difference'", "complete": True}
    raw_p = {}
    for ev in EVENTS:
        per, ccd, jobs = load_event(root, ev, allow_partial)
        seeds = sorted(set.intersection(*[set(per[m]) for m in per])) if jobs else []
        if seeds != SEEDS:
            res["complete"] = False
        if not seeds:
            res["events"][ev] = {"status": "no finished job"}
            continue
        E = {"jobs": jobs, "seeds": seeds, "ccd": ccd, "models": {}, "paired": {}, "vs_ccd": {}, "bootstrap": {}}
        for name, key in MODELS.items():
            auc = [per[key][s][0] for s in seeds]
            pr = [per[key][s][1] for s in seeds]
            E["models"][name] = {"auc": summary(auc), "pr_auc": summary(pr),
                                 "per_seed_auc": dict(zip(map(str, seeds), auc))}
        for a, b in CONTRASTS:
            for met, idx in (("auc", 0), ("pr_auc", 1)):
                va = np.array([per[MODELS[a]][s][idx] for s in seeds])
                vb = np.array([per[MODELS[b]][s][idx] for s in seeds])
                d = va - vb
                t = st.ttest_rel(va, vb) if len(seeds) > 1 else None
                w = st.wilcoxon(va, vb) if len(seeds) > 1 and np.any(d != 0) else None
                k = f"{a}-{b}|{met}"
                E["paired"][k] = {"diff": summary(d), "p_t": float(t.pvalue) if t else None,
                                  "p_wilcoxon": float(w.pvalue) if w else None}
                raw_p.setdefault(k + "|t", {})[ev] = E["paired"][k]["p_t"]
                raw_p.setdefault(k + "|w", {})[ev] = E["paired"][k]["p_wilcoxon"]
        for name, key in MODELS.items():
            for met, idx in (("auc", 0), ("pr_auc", 1)):
                v = np.array([per[key][s][idx] for s in seeds])
                t = st.ttest_1samp(v, ccd[met]) if len(seeds) > 1 else None
                k = f"{name}-CCD|{met}"
                E["vs_ccd"][k] = {"diff_mean": float(v.mean() - ccd[met]), "p_t": float(t.pvalue) if t else None}
                raw_p.setdefault(k + "|t", {})[ev] = E["vs_ccd"][k]["p_t"]
        # block bootstrap of the seed-mean AUC, plus cross-check of per-seed AUC
        d0 = per[MODELS["GRU"]][seeds[0]][2]
        base = np.load(os.path.join(d0, "arrays.npz"))
        ref = base["ref"]
        zs = {name: [np.load(os.path.join(per[key][s][2], f"arrays_seed{s}.npz"))[ZKEY[key]] for s in seeds]
              for name, key in MODELS.items()}
        for s_i, s in enumerate(seeds):
            r2 = np.load(os.path.join(per[MODELS["GRU"]][s][2], f"arrays_seed{s}.npz"))["ref"]
            if not np.array_equal(np.nan_to_num(r2.astype(float), nan=-1), np.nan_to_num(ref.astype(float), nan=-1)):
                raise SystemExit(f"{ev}: reference differs for seed {s}")
        ok = np.isfinite(ref.astype(float)) & np.isfinite(base["ccd_loss"])
        for name in zs:
            for z in zs[name]:
                ok &= np.isfinite(z)
        H, W = ref.shape
        rr, cc = np.nonzero(ok)
        blk = (rr // B) * ((W + B - 1) // B) + cc // B
        ub, bidx = np.unique(blk, return_inverse=True)
        y = (ref[ok] > 0).astype(float)
        one = np.ones_like(y)
        groups = {name: [prep(z[ok].astype(float)) for z in zs[name]] for name in zs}
        groups["CCD"] = [prep(base["ccd_loss"][ok].astype(float))]
        maxdev = 0.0
        for name, key in MODELS.items():
            for s, g in zip(seeds, groups[name]):
                maxdev = max(maxdev, abs(wauc(*g, y, one) - per[key][s][0]))
        E["crosscheck_max_abs_auc_diff_vs_seeds_json"] = maxdev
        point = {name: float(np.mean([wauc(*g, y, one) for g in gl])) for name, gl in groups.items()}
        boot = {name: np.full(NBOOT, np.nan) for name in groups}
        for i in range(NBOOT):
            cnt = rng.multinomial(len(ub), np.full(len(ub), 1.0 / len(ub)))
            w = cnt[bidx].astype(float)
            if (w * y).sum() == 0 or (w * (1 - y)).sum() == 0:
                continue
            for name, gl in groups.items():
                boot[name][i] = np.mean([wauc(*g, y, w) for g in gl])
        for name in groups:
            b = boot[name][np.isfinite(boot[name])]
            lo, hi = np.percentile(b, [2.5, 97.5])
            E["bootstrap"][name] = {"seed_mean_auc": point[name], "ci95": [float(lo), float(hi)],
                                    "excludes_0.5": bool(lo > 0.5 or hi < 0.5), "n_draws": int(len(b))}
        E["n_pixels"], E["n_pos"], E["n_blocks"] = int(ok.sum()), int(y.sum()), int(len(ub))
        res["events"][ev] = E
        print(ev, "n_seeds", len(seeds), {n: round(v["auc"]["mean"], 3) for n, v in E["models"].items()},
              "CCD", round(ccd["auc"], 3), "crosscheck", f"{maxdev:.1e}", flush=True)
    # Holm within each family of five events
    for fam, d in raw_p.items():
        evs = [e for e in d if d[e] is not None]
        adj = holm([d[e] for e in evs]) if evs else []
        res["tests"][fam] = {e: {"p": d[e], "p_holm": a} for e, a in zip(evs, adj)}
    for ev, E in res["events"].items():
        if "paired" not in E:
            continue
        for k, v in E["paired"].items():
            pt = res["tests"].get(k + "|t", {}).get(ev, {}).get("p_holm")
            pw = res["tests"].get(k + "|w", {}).get(ev, {}).get("p_holm")
            v["p_t_holm"], v["p_wilcoxon_holm"] = pt, pw
            surv = pt is not None and pw is not None and pt < 0.05 and pw < 0.05
            v["survives_holm_both"] = surv
            v["claim_kept"] = bool(abs(v["diff"]["mean"]) >= 0.05 or surv)
        for k, v in E["vs_ccd"].items():
            v["p_t_holm"] = res["tests"].get(k + "|t", {}).get(ev, {}).get("p_holm")
    json.dump(res, open(outp, "w"), indent=1)
    print("complete" if res["complete"] else "PROVISIONAL: not all ten seeds of every event are finished")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], "--allow-partial" in sys.argv)
