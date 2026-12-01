"""R1 P2b analyses (CPU only): E4 archive-depth truncation, E3c rain controls on the Assam 2020 <-> Kerala 2018 hub
cases, E2 multi-seed cross-event validation (eight hub cases), E5 rain window (12-day total vs 3-day).
Preregistered in 04_EXPERIMENT_PLAN_P2.md (sections E2 to E5, amendments A1 and A2). Reads outputs only; writes JSON
into experiments/logs/. Never touches the GPU, pipeline sources, or the queues.

Usage (python WITHOUT -I; from any directory):
    python -P analyse_p2b.py {e4|e3c|e2|e5|all} [--allow-partial] [--out PATH] [--outputs DIR] [--root DIR]
Output: logs/<name>_analysis.json when every needed job is finished; with --allow-partial and missing jobs the file is
logs/<name>_analysis_PROVISIONAL_<yyyymmdd>.json. Without --allow-partial a missing job aborts that analysis (exit 1)
and nothing is written. 'all' runs the four analyses one after another.

Statistics (same helpers and conventions as analyse_e1.py / analyse_e3.py, imported from them):
 - n = 5 per arm, so the exact two-sided Wilcoxon p cannot go below 0.0625: the preregistered test for E2, E3, E4
   and E5 is the PAIRED t-test (df = 4); Holm is applied over the stated family; the Wilcoxon p is printed for
   information only.
 - Mean, SD, 95% t CI (df = n - 1). Spatial block bootstrap: 16 x 16 px blocks, 1,000 draws, rng 2026 (re-seeded for
   every case, so a result does not depend on which other jobs exist); a draw weights the same blocks for every seed
   and the AUC is averaged over seeds; "distinguishable from 0.5" only if the 95% percentile interval excludes 0.5;
   p for H0 AUC = 0.5 by shift-to-null (as R1-S1). Per-seed AUCs are recomputed from the saved z maps and checked
   against seeds.json / transfer_seeds.json.
"""
import argparse
import datetime
import json
import os
import re
import sys

import numpy as np
import scipy.stats as st

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyse_e1 as E1  # noqa: E402  (prep, wauc, holm, summary, MODELS)
import analyse_e3 as E3  # noqa: E402  (control_block, rule, tci, spread, z_of, ROOT, OUT)

ROOT = E3.ROOT
OUT = E3.OUT
LOGS = os.path.join(HERE, "logs")
B, NBOOT, RNG = E1.B, E1.NBOOT, E1.RNG
S5W = [42, 100, 101, 102, 103]          # within-event seeds of E3b, E4, E5 (n = 5)
S5T = [10, 20, 30, 40, 50]              # transfer ensemble base seeds of E2, E3, E5 (n = 5)
MODELS = E1.MODELS                      # GRU / BiGRU-A / RainGRU -> pipeline keys
BI, RN = "EnhancedGRU", "RainGRU"
HOLM_NOTE = ("n = 5: exact Wilcoxon p >= 0.0625, so the preregistered test is the paired t-test with Holm over the "
             "stated family (Wilcoxon shown for information)")
REF_TIF = {"k18": "data/periyar2018_flood_ref_grid.tif", "k19": "data/periyar2019_flood_ref.tif",
           "assam": "data/assam2020_flood_ref.tif", "hyd": "data/hyderabad2020_flood_ref.tif",
           "sikkim": "data/sikkim2023_change_ref.tif"}


LOGCHECK = True   # False when --outputs points to a copy (the job logs belong to the real outputs_r1)


class Missing(Exception):
    """A job needed by the analysis has not finished (no DONE marker / results file)."""


# ----------------------------------------------------------------------------------------------- helpers
def fnum(x, nd=3, sign=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "nan"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def fp(p):
    if p is None or not np.isfinite(p):
        return "nan"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def jdump(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def done(job, fn):
    d = os.path.join(OUT, job)
    return os.path.exists(os.path.join(d, "DONE")) and os.path.exists(os.path.join(d, fn))


def holm_padded(pdict, planned):
    """Holm over the planned family; unfinished members enter as p = 1 (most conservative: a later, smaller p can only
    lower the others' adjusted values, never raise them). Returns adjusted p for the members that have a p."""
    ps = [1.0 if (pdict.get(k) is None or not np.isfinite(pdict.get(k))) else float(pdict[k]) for k in planned]
    adj = E1.holm(ps)
    return {k: a for k, a in zip(planned, adj) if pdict.get(k) is not None and np.isfinite(pdict.get(k))}


def paired(a, b):
    """a - b over paired values (dicts or arrays aligned): summary, paired t and exact Wilcoxon p."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    t = st.ttest_rel(a, b) if len(a) > 1 else None
    w = st.wilcoxon(a, b) if len(a) > 1 and np.any(d != 0) else None
    return {"diff": E1.summary(d), "p_t": None if t is None else float(t.pvalue),
            "p_wilcoxon_exact": None if w is None else float(w.pvalue)}


def load_within(job, seeds):
    """seeds.json of a within-event job -> {model key: {seed: (auc, pr_auc)}}, ccd, dir."""
    if not done(job, "seeds.json"):
        raise Missing(job)
    d = os.path.join(OUT, job)
    s = json.load(open(os.path.join(d, "seeds.json")))
    if s.get("config_seed") != 42:
        raise SystemExit(f"{job}: config_seed {s.get('config_seed')} != 42")
    per = {}
    for key in MODELS.values():
        if key not in s["models"]:
            raise SystemExit(f"{job}: model {key} missing from seeds.json (keys {list(s['models'])})")
        lack = [x for x in seeds if str(x) not in s["models"][key]]
        if lack:
            raise SystemExit(f"{job}: seeds {lack} missing for {key}")
        per[key] = {x: (s["models"][key][str(x)]["auc"], s["models"][key][str(x)]["pr_auc"]) for x in seeds}
    return {"job": job, "dir": d, "models": per, "ccd": s["ccd"]}


_TR = {}


def load_transfer(job, seeds, rain_conditioned=None, rain_control="none"):
    """transfer_seeds.json of a transfer job -> {direction: {seed: metrics}}; checks flags against the job's role."""
    if (job, tuple(seeds)) in _TR:
        return _TR[(job, tuple(seeds))]
    if not done(job, "transfer_seeds.json"):
        raise Missing(job)
    d = os.path.join(OUT, job)
    s = json.load(open(os.path.join(d, "transfer_seeds.json")))
    tj = json.load(open(os.path.join(d, "transfer.json")))
    if rain_conditioned is not None and bool(tj.get("rain_conditioned")) != rain_conditioned:
        raise SystemExit(f"{job}: rain_conditioned={tj.get('rain_conditioned')} but this analysis expects {rain_conditioned}")
    if s.get("rain_control") != rain_control:
        raise SystemExit(f"{job}: rain_control={s.get('rain_control')} but this analysis expects {rain_control}")
    if s.get("n_ensemble") != 5:
        raise SystemExit(f"{job}: n_ensemble {s.get('n_ensemble')} != 5")
    out = {}
    for dr in ("A_to_B", "B_to_A"):
        lack = [x for x in seeds if str(x) not in s["cases"][dr]]
        if lack:
            raise SystemExit(f"{job}: base seeds {lack} missing for {dr}")
        out[dr] = {x: s["cases"][dr][str(x)] for x in seeds}
    res = {"job": job, "dir": d, "cases": out, "meta": {k: s.get(k) for k in ("rain_control", "rain_perm_seed", "n_ensemble")}}
    _TR[(job, tuple(seeds))] = res
    return res


def auc_of(score, y):
    """AUC of a score vector against binary y (ties 0.5); equals sklearn roc_auc_score."""
    g, ng = E1.prep(score)
    return E1.wauc(g, ng, y, np.ones_like(y))


def check_ref(ref, tif):
    """Number of reference positives of a saved array must equal that of the reference raster of the intended event
    (catches a swapped A/B direction)."""
    import rasterio
    with rasterio.open(os.path.join(ROOT, tif)) as r:
        a = r.read(1)
    if a.shape != ref.shape or int((a > 0).sum()) != int(ref.sum()):
        raise SystemExit(f"reference mismatch with {tif}: array {ref.shape}/{int(ref.sum())} vs raster "
                         f"{a.shape}/{int((a > 0).sum())}")


def block_boot(zsets, ref, diffs=(), seeds_label=None):
    """Spatial block bootstrap of the SEED-MEAN AUC for each named set of z maps (list of arrays, one per seed).
    The same block weights score every seed and every set (so differences are paired). Returns per-set point, 95%
    percentile CI, excludes-0.5 flag and shift-to-null p versus 0.5; per-pair differences; per-seed recomputed AUCs."""
    rng = np.random.default_rng(RNG)
    ok = np.isfinite(ref.astype(float))
    for zl in zsets.values():
        for z in zl:
            ok &= np.isfinite(z)
    H, W = ref.shape
    rr, cc = np.nonzero(ok)
    blk = (rr // B) * ((W + B - 1) // B) + cc // B
    ub, bidx = np.unique(blk, return_inverse=True)
    y = (ref[ok] > 0).astype(float)
    one = np.ones_like(y)
    groups = {n: [E1.prep(z[ok].astype(float)) for z in zl] for n, zl in zsets.items()}
    per_seed = {n: [E1.wauc(*g, y, one) for g in gl] for n, gl in groups.items()}
    point = {n: float(np.mean(v)) for n, v in per_seed.items()}
    boot = {n: np.full(NBOOT, np.nan) for n in groups}
    for i in range(NBOOT):
        cnt = rng.multinomial(len(ub), np.full(len(ub), 1.0 / len(ub)))
        w = cnt[bidx].astype(float)
        if (w * y).sum() == 0 or (w * (1 - y)).sum() == 0:
            continue
        for n, gl in groups.items():
            boot[n][i] = np.mean([E1.wauc(*g, y, w) for g in gl])
    out = {"auc": {}, "diff": {}, "per_seed_auc_recomputed": per_seed,
           "n_pixels": int(ok.sum()), "n_pos": int(y.sum()), "n_blocks": int(len(ub))}
    for n in groups:
        b = boot[n][np.isfinite(boot[n])]
        lo, hi = np.percentile(b, [2.5, 97.5])
        p05 = float(min(1.0, 2 * min(((b - point[n] + 0.5) >= point[n]).mean(),
                                    ((b - point[n] + 0.5) <= point[n]).mean())))
        out["auc"][n] = {"seed_mean_auc": point[n], "ci95": [float(lo), float(hi)], "boot_sd": float(b.std(ddof=1)),
                         "excludes_0.5": bool(lo > 0.5 or hi < 0.5), "p_vs_0.5": p05, "n_draws": int(len(b))}
    for a, c in diffs:
        d = boot[a] - boot[c]
        d = d[np.isfinite(d)]
        lo, hi = np.percentile(d, [2.5, 97.5])
        out["diff"][f"{a}-{c}"] = {"diff": point[a] - point[c], "ci95": [float(lo), float(hi)],
                                   "p_block_bootstrap": float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))}
    return out


def out_path(name, args, missing):
    if args.out:
        return args.out
    if missing:
        return os.path.join(LOGS, f"{name}_analysis_PROVISIONAL_{datetime.date.today():%Y%m%d}.json")
    return os.path.join(LOGS, f"{name}_analysis.json")


def needed_jobs(name):
    """(job, results file) pairs a complete analysis needs."""
    if name == "e4":
        return [(e["full"], "seeds.json") for e in E4_EV.values()] +                [(f"e4_{ev}_{c}", "seeds.json") for ev in E4_EV for c in E4_COND]
    if name in ("e3c", "e3_k1819_via_p2b"):
        pre = E3_SPECS["assam_k18" if name == "e3c" else "k1819"]["prefix"]
        return [(f"{pre}_{x}", "transfer_seeds.json") for x in ["real", "uncond", "constant", "coevmean"] + [f"shuffle_p{k}" for k in range(1, 6)]]
    if name == "e2":
        return [(j, "transfer_seeds.json") for c in E2_CASES for j in (c[1], c[2])]
    if name == "e5":
        return [(e[2], "seeds.json") for e in E5_WITHIN] + [(e[3], "seeds.json") for e in E5_WITHIN] +                [("e3_k1819_real", "transfer_seeds.json"), ("e3_k1819_uncond", "transfer_seeds.json"), ("e5_k1819_total", "transfer_seeds.json")]
    raise KeyError(name)


def precheck(name, args):
    miss = sorted({j for j, f in needed_jobs(name) if not done(j, f)})
    if miss and not args.allow_partial:
        raise SystemExit(f"[{name}] REFUSED: unfinished jobs {miss}; wait for the queue or use --allow-partial for a "
                         f"PROVISIONAL file (nothing written)")
    return miss


def finish(name, res, args, missing):
    res["complete"] = not missing
    res["missing_jobs"] = sorted(set(missing))
    if missing and not args.allow_partial:
        raise SystemExit(f"[{name}] REFUSED: unfinished jobs {sorted(set(missing))}; wait for the queue or use "
                         f"--allow-partial for a PROVISIONAL file")
    p = out_path(name, args, missing)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        json.dump(res, f, indent=1, default=jdump)
    print(f"[{name}] {'COMPLETE' if not missing else 'PROVISIONAL (missing: ' + ', '.join(sorted(set(missing))) + ')'}"
          f" -> {p}")


# ----------------------------------------------------------------------------------------------- E4
E4_EV = {"k18": {"label": "Kerala 2018", "full": "e1_k18", "stack": "data/coherence"},
         "assam": {"label": "Assam 2020", "full": "e1_assam_a", "stack": "data/coherence_assam"},
         "sikkim": {"label": "Sikkim 2023", "full": "e1_sikkim_a", "stack": "data/coherence_sikkim"}}
E4_START = ["e0", "e6", "e12"]
E4_COND = ["d12_e0", "d12_e6", "d12_e12", "d19_e0"]
E4_MOD = {"BiGRU-A": BI, "RainGRU": RN}
E4_COLS = ["d12_e0", "d12_e6", "d12_e12", "d12_avg", "d19_e0"]


def e4_expected_range(cond, C):
    return {"d12_e0": (C - 12, C), "d12_e6": (C - 18, C - 6), "d12_e12": (C - 24, C - 12), "d19_e0": (C - 19, C)}[cond]


def e4_check_log(job, ev, cond):
    """The job log must show the intended --train-epochs block and the real co_index (amendment A1)."""
    p = os.path.join(LOGS, "jobs", f"{job}.log")
    if not LOGCHECK or not os.path.exists(p):
        return "log check skipped"
    txt = open(p, errors="replace").read()
    m = re.search(r"train-epochs (\d+):(\d+) .*co_index=(\d+)", txt)
    if not m:
        raise SystemExit(f"{job}: no 'train-epochs ... co_index' line in the job log")
    s, e, c = map(int, m.groups())
    n = len([f for f in os.listdir(os.path.join(ROOT, E4_EV[ev]["stack"])) if f.endswith("_corr.tif")]) - 1 \
        if os.path.isdir(os.path.join(ROOT, E4_EV[ev]["stack"])) else c
    if c != n:
        raise SystemExit(f"{job}: co_index {c} in log != {n} pairs - 1 on disk")
    if (s, e) != e4_expected_range(cond, c):
        raise SystemExit(f"{job}: train-epochs {s}:{e} != expected {e4_expected_range(cond, c)}")
    return f"{s}:{e} (co_index {c})"


def e4_event(ev, miss, dom):
    spec = E4_EV[ev]
    R = {"label": spec["label"], "jobs": {}, "models": {}, "domain": None}
    try:
        full = load_within(spec["full"], S5W)
    except Missing:
        miss.append(spec["full"])
        R["status"] = f"full-archive job {spec['full']} missing"
        return R
    R["jobs"]["full"] = spec["full"]
    R["ccd"] = full["ccd"]
    conds = {}
    for c in E4_COND:
        job = f"e4_{ev}_{c}"
        try:
            conds[c] = load_within(job, S5W)
            R["jobs"][c] = {"job": job, "train_epochs": e4_check_log(job, ev, c)}
        except Missing:
            miss.append(job)
    R["conds_present"] = sorted(conds)
    R["d12_starts_present"] = [s for s in E4_START if f"d12_{s}" in conds]
    R["d12_complete"] = len(R["d12_starts_present"]) == 3
    max_dev = 0.0
    for mname, key in E4_MOD.items():
        per = {"full": {s: full["models"][key][s][0] for s in S5W}}
        pr = {"full": {s: full["models"][key][s][1] for s in S5W}}
        for c, j in conds.items():
            per[c] = {s: j["models"][key][s][0] for s in S5W}
            pr[c] = {s: j["models"][key][s][1] for s in S5W}
        sts = [f"d12_{s}" for s in E4_START if f"d12_{s}" in conds]
        if sts:
            per["d12_avg"] = {s: float(np.mean([per[c][s] for c in sts])) for s in S5W}
            pr["d12_avg"] = {s: float(np.mean([pr[c][s] for c in sts])) for s in S5W}
        M = {"per_seed_auc": per, "auc": {c: E1.summary(list(v.values())) for c, v in per.items()},
             "pr_auc": {c: E1.summary(list(v.values())) for c, v in pr.items()}, "contrast_full_minus_depth": {}}
        for c in per:
            if c == "full":
                continue
            r = paired([per["full"][s] for s in S5W], [per[c][s] for s in S5W])
            r["gap_ge_0.05"] = bool(r["diff"]["mean"] >= 0.05)
            M["contrast_full_minus_depth"][c] = r
        R["models"][mname] = M
    # cross-check per-seed AUC (and domain AUC) from the saved z maps
    R["crosscheck_max_abs_auc_diff_vs_seeds_json"] = None
    jobs_all = {"full": (full, spec["full"])}
    jobs_all.update({c: (j, f"e4_{ev}_{c}") for c, j in conds.items()})
    dev, domres = 0.0, {}
    for c, (j, _) in jobs_all.items():
        for mname, key in E4_MOD.items():
            for s in S5W:
                a = np.load(os.path.join(j["dir"], f"arrays_seed{s}.npz"))
                ref = a["ref"] > 0
                z = a["z_" + key]
                ok = np.isfinite(z)
                v = auc_of(z[ok].astype(float), ref[ok].astype(float))
                dev = max(dev, abs(v - j["models"][key][s][0]))
                if ev == "sikkim" and dom is not None:
                    okd = ok & dom
                    domres.setdefault(mname, {}).setdefault(c, {})[s] = auc_of(z[okd].astype(float), ref[okd].astype(float))
                    if c == "full" and s == S5W[0] and mname == "BiGRU-A":
                        R["domain_n_pixels"], R["domain_n_pos"] = int(okd.sum()), int(ref[okd].sum())
                        R["domain_n_pos_outside"] = int(ref[ok & ~dom].sum())
    R["crosscheck_max_abs_auc_diff_vs_seeds_json"] = dev
    if ev == "sikkim":
        if dom is None:
            R["domain"] = "NOT DONE: sikkim2023_domain.tif or rasterio unavailable"
        elif not conds:
            R["domain"] = "NOT DONE: no finished E4 Sikkim job yet"
        else:
            a0 = np.load(os.path.join(full["dir"], "arrays.npz"))
            okc = np.isfinite(a0["ccd_loss"]) & dom
            ccd_dom = auc_of(a0["ccd_loss"][okc].astype(float), (a0["ref"] > 0)[okc].astype(float))
            D = {"ccd_domain_auc": ccd_dom, "models": {}}
            for mname, byc in domres.items():
                per = {c: v for c, v in byc.items()}
                sts = [f"d12_{s}" for s in E4_START if f"d12_{s}" in conds]
                if sts:
                    per["d12_avg"] = {s: float(np.mean([byc[c][s] for c in sts])) for s in S5W}
                MD = {"per_seed_auc": per, "auc": {c: E1.summary(list(v.values())) for c, v in per.items()},
                      "contrast_full_minus_depth": {}}
                for c in per:
                    if c != "full":
                        MD["contrast_full_minus_depth"][c] = paired([per["full"][s] for s in S5W], [per[c][s] for s in S5W])
                D["models"][mname] = MD
            D["note"] = ("AUC with negatives restricted to the accepted E4 domain (sikkim2023_domain.tif band 1); "
                         "single event, descriptive: raw paired-t p, no Holm family")
            R["domain"] = D
    return R


def e4_reading(res):
    """Preregistered reading (A1): depth-12 lower than the full archive by >= 0.05 AUC (seed mean) in >= 2 of the 3
    events AND the paired test survives Holm (family = the three events, per model and per start definition)."""
    events = list(E4_EV)
    rd = {"rule": ("KEPT only if, in at least two of the three events, mean(full archive) - mean(depth 12) >= 0.05 AUC "
                   "and the paired t-test (full vs depth 12, same seeds) survives Holm over the three events; "
                   "otherwise WITHDRAWN. Depth 12 = mean over the three start points per seed (primary); each start "
                   "alone is a sensitivity reading. Both models must satisfy it (conservative; see OPEN)."),
          "models": {}}
    for mname in E4_MOD:
        sens = {}
        for col in ("d12_avg", "d12_e0", "d12_e6", "d12_e12"):
            p = {}
            for ev in events:
                M = res["events"][ev].get("models", {}).get(mname)
                ok_ev = M is not None and (res["events"][ev].get("d12_complete") if col == "d12_avg" else col in M["contrast_full_minus_depth"])
                pv = M["contrast_full_minus_depth"][col]["p_t"] if ok_ev else None
                p[ev] = pv if (pv is not None and np.isfinite(pv)) else None
            adj = holm_padded(p, events)
            rows, sup, pending = {}, 0, 0
            for ev in events:
                if p[ev] is None:
                    rows[ev] = None
                    pending += 1
                    continue
                c = res["events"][ev]["models"][mname]["contrast_full_minus_depth"][col]
                s = bool(c["gap_ge_0.05"] and adj[ev] < 0.05)
                sup += s
                rows[ev] = {"gap_full_minus_depth": c["diff"]["mean"], "gap_ge_0.05": c["gap_ge_0.05"], "p_t": c["p_t"],
                            "p_holm": adj[ev], "supports": s}
                c["p_t_holm"] = adj[ev]
                c["supports_depth_claim"] = s
            if pending == 0:
                v = "KEPT" if sup >= 2 else "WITHDRAWN"
            else:
                v = "UNDECIDED (%d event(s) pending; %d supporting so far)" % (pending, sup)
            sens[col] = {"events": rows, "n_supporting": sup, "n_pending": pending, "verdict": v}
        rd["models"][mname] = sens
    ver = {m: rd["models"][m]["d12_avg"]["verdict"].split(" ")[0] for m in rd["models"]}
    if all(v == "KEPT" for v in ver.values()):
        rd["verdict"] = "KEPT"
    elif all(v in ("KEPT", "WITHDRAWN") for v in ver.values()):
        rd["verdict"] = "WITHDRAWN"
    else:
        rd["verdict"] = "UNDECIDED (not all events and starts finished)"
    rd["per_model_verdict"] = ver
    return rd


def run_e4(args):
    precheck("e4", args)
    miss = []
    dom = None
    try:
        import rasterio
        with rasterio.open(os.path.join(ROOT, "data", "sikkim2023_domain.tif")) as r:
            dom = r.read(1) > 0
    except Exception as e:  # noqa: BLE001
        print("[e4] domain mask unavailable:", e)
    res = {"experiment": "E4 controlled archive-depth truncation (A1: depth 12 and 19)", "seeds": S5W,
           "note": HOLM_NOTE, "events": {}}
    for ev in E4_EV:
        res["events"][ev] = e4_event(ev, miss, dom)
    res["reading"] = e4_reading(res)
    # print
    for ev, R in res["events"].items():
        print(f"\n== E4 {R['label']}  (full archive = {E4_EV[ev]['full']}; seeds 42,100-103; present: {R.get('conds_present')})")
        for mname, M in R.get("models", {}).items():
            cols = ["full"] + [c for c in E4_COLS if c in M["auc"]]
            nm = lambda c: c + ("*" if c == "d12_avg" and not R.get("d12_complete") else "")  # noqa: E731
            print(f"  {mname:8s} AUC mean (sd): " + "  ".join(f"{nm(c)} {fnum(M['auc'][c]['mean'])} ({fnum(M['auc'][c]['sd'])})" for c in cols)
                  + ("   (* mean over the finished starts only)" if "d12_avg" in cols and not R.get("d12_complete") else ""))
            for c in cols[1:]:
                k = M["contrast_full_minus_depth"][c]
                extra = f" holm {fp(k.get('p_t_holm'))}" if "p_t_holm" in k else ""
                print(f"      full-{nm(c):9s} {fnum(k['diff']['mean'], 3, True)} [{fnum(k['diff']['ci95'][0], 3, True)}, "
                      f"{fnum(k['diff']['ci95'][1], 3, True)}] p_t {fp(k['p_t'])}{extra}  gap>=0.05: {'yes' if k['gap_ge_0.05'] else 'no'}")
        if R.get("crosscheck_max_abs_auc_diff_vs_seeds_json") is not None:
            print(f"  crosscheck max |AUC from z maps - seeds.json| = {R['crosscheck_max_abs_auc_diff_vs_seeds_json']:.1e}")
        if ev == "sikkim":
            D = R.get("domain")
            if isinstance(D, dict):
                print(f"  Sikkim domain-restricted AUC (n_px {R.get('domain_n_pixels')}, positives {R.get('domain_n_pos')}, "
                      f"positives outside domain {R.get('domain_n_pos_outside')}); CCD {fnum(D['ccd_domain_auc'])}")
                for mname, MD in D["models"].items():
                    print(f"    {mname:8s} " + "  ".join(f"{c} {fnum(v['mean'])}" for c, v in MD["auc"].items()) +
                          "  | full-d12avg " + (fnum(MD['contrast_full_minus_depth']['d12_avg']['diff']['mean'], 3, True)
                                                 if 'd12_avg' in MD['contrast_full_minus_depth'] else "n/a"))
            else:
                print("  Sikkim domain-restricted AUC: NOT DONE" + (f" ({D})" if D else " (Sikkim jobs unfinished)"))
    rd = res["reading"]
    print("\n== E4 preregistered reading (depth claim):", rd["rule"])
    for m, sens in rd["models"].items():
        for col, s in sens.items():
            ev_txt = "; ".join(f"{ev}: " + ("pending" if r is None else f"gap {fnum(r['gap_full_minus_depth'], 3, True)}, p_t {fp(r['p_t'])}, holm {fp(r['p_holm'])}, "
                               f"{'supports' if r['supports'] else 'no'}") for ev, r in s["events"].items())
            print(f"  {m:8s} {col:8s} {s['verdict']}  [{ev_txt}]")
    print(f"  DEPTH CLAIM: {rd['verdict']}  (per model, depth-12 average: {rd['per_model_verdict']})")
    finish("e4", res, args, miss)


# ----------------------------------------------------------------------------------------------- E2
# (label, conditioned job, unconditioned job, direction, test event key); order and labels of the cross-event table of the article
E2_CASES = [
    ("Kerala 2018 -> Kerala 2019", "e3_k1819_real", "e3_k1819_uncond", "A_to_B", "k19"),
    ("Kerala 2019 -> Kerala 2018", "e3_k1819_real", "e3_k1819_uncond", "B_to_A", "k18"),
    ("Kerala 2018 -> Sikkim 2023", "e2_k18_sikkim_rain", "e2_k18_sikkim_uncond", "A_to_B", "sikkim"),
    ("Sikkim 2023 -> Kerala 2018", "e2_k18_sikkim_rain", "e2_k18_sikkim_uncond", "B_to_A", "k18"),
    ("Kerala 2018 -> Hyderabad 2020", "e2_k18_hyd_rain", "e2_k18_hyd_uncond", "A_to_B", "hyd"),
    ("Hyderabad 2020 -> Kerala 2018", "e2_k18_hyd_rain", "e2_k18_hyd_uncond", "B_to_A", "k18"),
    ("Kerala 2018 -> Assam 2020", "e3_assam_k18_real", "e3_assam_k18_uncond", "B_to_A", "assam"),
    ("Assam 2020 -> Kerala 2018", "e3_assam_k18_real", "e3_assam_k18_uncond", "A_to_B", "k18"),
]


def e2_case(label, jc, ju, d, test_ev, miss, boot=True):
    R = {"label": label, "cond_job": jc, "uncond_job": ju, "direction": d, "test_event": test_ev}
    try:
        C = load_transfer(jc, S5T, rain_conditioned=True)
    except Missing:
        miss.append(jc)
        C = None
    try:
        U = load_transfer(ju, S5T, rain_conditioned=False)
    except Missing:
        miss.append(ju)
        U = None
    if C is None or U is None:
        R["status"] = "missing " + ", ".join(j for j, x in ((jc, C), (ju, U)) if x is None)
        return R
    for met in ("auc", "pr_auc"):
        c = [C["cases"][d][s][met] for s in S5T]
        u = [U["cases"][d][s][met] for s in S5T]
        R[met] = {"uncond": E1.summary(u), "cond": E1.summary(c), "per_seed_uncond": dict(zip(map(str, S5T), u)),
                  "per_seed_cond": dict(zip(map(str, S5T), c))}
        R[met].update(paired(c, u))   # cond - uncond, paired by base seed
        R[met]["diff_label"] = "conditioned minus unconditioned, paired by ensemble base seed"
    if boot:
        zc, zu, refs = [], [], []
        dev = 0.0
        for s in S5T:
            ac = np.load(os.path.join(C["dir"], f"arrays_{d}_seed{s}.npz"))
            au = np.load(os.path.join(U["dir"], f"arrays_{d}_seed{s}.npz"))
            if not np.array_equal(ac["ref"], au["ref"]):
                raise SystemExit(f"{label}: reference differs between conditioned and unconditioned arrays (seed {s})")
            zc.append(ac["z"])
            zu.append(au["z"])
            refs.append(ac["ref"])
        check_ref(refs[0], REF_TIF[test_ev])
        bb = block_boot({"uncond": zu, "cond": zc}, refs[0] > 0, diffs=[("cond", "uncond")])
        for nm, arr in (("uncond", [U["cases"][d][s]["auc"] for s in S5T]), ("cond", [C["cases"][d][s]["auc"] for s in S5T])):
            dev = max(dev, max(abs(a - b) for a, b in zip(bb["per_seed_auc_recomputed"][nm], arr)))
        bb["crosscheck_max_abs_auc_diff_vs_transfer_seeds_json"] = dev
        R["block_bootstrap"] = bb
    return R


def e2_finalise(cases):
    """Holm over the eight cases of the paired t-tests (AUC and PR-AUC separately); fills the table rows."""
    labels = [c[0] for c in E2_CASES]
    for met in ("auc", "pr_auc"):
        p = {lab: (cases[lab][met]["p_t"] if met in cases[lab] else None) for lab in labels}
        adj = holm_padded(p, labels)
        for lab in labels:
            if lab in adj:
                cases[lab][met]["p_t_holm"] = adj[lab]
                cases[lab][met]["survives_holm_0.05"] = bool(adj[lab] < 0.05)
    rows = []
    for lab in labels:
        c = cases[lab]
        if "auc" not in c:
            rows.append({"label": lab, "status": c.get("status")})
            continue
        rows.append({"label": lab, "uncond_auc": c["auc"]["uncond"]["mean"], "uncond_pr": c["pr_auc"]["uncond"]["mean"],
                     "cond_auc": c["auc"]["cond"]["mean"], "cond_pr": c["pr_auc"]["cond"]["mean"],
                     "delta_auc": c["auc"]["diff"]["mean"]})
    return rows


def e2_print(cases, rows):
    print("\n== E2 seed-mean table in the row order of the manuscript's hub-case table (unrounded delta; n = 5 base seeds)")
    print("  | Transfer direction | Unconditioned AUC / PR | RainGRU-conditioned AUC / PR | dAUC |")
    for r in rows:
        if "uncond_auc" not in r:
            print(f"  | {r['label']} | not available: {r['status']} |")
            continue
        print(f"  | {r['label']} | {fnum(r['uncond_auc'])} / {fnum(r['uncond_pr'])} | {fnum(r['cond_auc'])} / "
              f"{fnum(r['cond_pr'])} | {fnum(r['delta_auc'], 3, True)} |")
    print("\n== E2 detail (AUC): mean, SD, 95% CI; paired difference with paired t (Holm over eight cases); block bootstrap vs 0.5")
    for lab, c in cases.items():
        if "auc" not in c:
            print(f"  {lab}: {c.get('status')}")
            continue
        a = c["auc"]
        u, k = a["uncond"], a["cond"]
        line = (f"  {lab:30s} uncond {fnum(u['mean'])} sd {fnum(u['sd'])} CI [{fnum(u['ci95'][0])}, {fnum(u['ci95'][1])}] | "
                f"cond {fnum(k['mean'])} sd {fnum(k['sd'])} CI [{fnum(k['ci95'][0])}, {fnum(k['ci95'][1])}] | "
                f"diff {fnum(a['diff']['mean'], 3, True)} [{fnum(a['diff']['ci95'][0], 3, True)}, {fnum(a['diff']['ci95'][1], 3, True)}] "
                f"p_t {fp(a['p_t'])} holm {fp(a.get('p_t_holm'))} (wilcoxon {fp(a['p_wilcoxon_exact'])})")
        print(line)
        bb = c.get("block_bootstrap")
        if bb:
            bu, bc = bb["auc"]["uncond"], bb["auc"]["cond"]
            print(f"      block bootstrap seed-mean z: uncond {fnum(bu['seed_mean_auc'])} [{fnum(bu['ci95'][0])}, {fnum(bu['ci95'][1])}] "
                  f"{'DISTINCT from' if bu['excludes_0.5'] else 'not distinct from'} 0.5 (p {fp(bu['p_vs_0.5'])}); cond {fnum(bc['seed_mean_auc'])} "
                  f"[{fnum(bc['ci95'][0])}, {fnum(bc['ci95'][1])}] {'DISTINCT from' if bc['excludes_0.5'] else 'not distinct from'} 0.5 "
                  f"(p {fp(bc['p_vs_0.5'])}); crosscheck {bb['crosscheck_max_abs_auc_diff_vs_transfer_seeds_json']:.1e}")


def run_e2(args):
    precheck("e2", args)
    miss = []
    res = {"experiment": "E2 multi-seed cross-event validation, eight hub cases", "base_seeds": S5T, "note": HOLM_NOTE,
           "cases": {}}
    for lab, jc, ju, d, te in E2_CASES:
        res["cases"][lab] = e2_case(lab, jc, ju, d, te, miss)
    res["table_rows"] = e2_finalise(res["cases"])
    e2_print(res["cases"], res["table_rows"])
    finish("e2", res, args, miss)


# ----------------------------------------------------------------------------------------------- E3c
E3_SPECS = {
    "assam_k18": {"label": "Assam 2020 <-> Kerala 2018", "prefix": "e3_assam_k18", "out": "e3c",
                  "dirs": {"A_to_B": ("Assam 2020 -> Kerala 2018", "data/coherence", "k18"),
                           "B_to_A": ("Kerala 2018 -> Assam 2020", "data/coherence_assam", "assam")}},
    # regression check of this code against analyse_e3.py (K18 <-> K19); not part of the preregistered set
    "k1819": {"label": "Kerala 2018 <-> Kerala 2019 (regression check against analyse_e3.py)", "prefix": "e3_k1819",
              "out": "e3_k1819_via_p2b", "dirs": {"A_to_B": ("K18->K19", "data/coherence_event2", "k19"),
                                                    "B_to_A": ("K19->K18", "data/coherence", "k18")}},
}
E3_ARMS = [("real", "real", True), ("uncond", "uncond", False), ("constant", "constant", True),
           ("coevmean", "coevmean", True)]


def e3_arm_values(prefix, metric, miss):
    vals, have = {}, {}
    for arm, suf, rc in E3_ARMS:
        job = f"{prefix}_{suf}"
        ctl = {"real": "none", "uncond": "none", "constant": "constant", "coevmean": "coevent_mean"}[arm]
        try:
            T = load_transfer(job, S5T, rain_conditioned=rc, rain_control=ctl)
            vals[arm] = {d: [T["cases"][d][s][metric] for s in S5T] for d in ("A_to_B", "B_to_A")}
        except Missing:
            miss.append(job)
    sh = {d: [] for d in ("A_to_B", "B_to_A")}
    sh_ok = True
    for k, s in enumerate(S5T, start=1):
        job = f"{prefix}_shuffle_p{k}"
        try:
            T = load_transfer(job, [s], rain_conditioned=True, rain_control="shuffle")
            for d in sh:
                sh[d].append(T["cases"][d][s][metric])
        except Missing:
            miss.append(job)
            sh_ok = False
    if sh_ok:
        vals["shuffle"] = sh
    return vals


def e3_block(vals, d):
    """Mirror of analyse_e3.control_block + rule when every arm exists; reduced, flagged version otherwise."""
    blk = {"per_arm_mean_sd_ci95": {a: E3.tci(vals[a][d]) for a in vals},
           "per_arm_per_seed": {a: vals[a][d] for a in vals}}
    full = all(a in vals for a in ("real", "uncond", "constant", "shuffle", "coevmean"))
    if full:
        blk.update(E3.control_block(vals, d))
        return blk, True
    blk["provisional_reduced"] = True
    if "real" in vals and "uncond" in vals:
        real, unc = np.array(vals["real"][d]), np.array(vals["uncond"][d])
        g_real = real - unc
        blk["real_gain_paired"] = g_real.tolist()
        blk["real_gain_mean_sd_ci95"] = E3.tci(g_real)
        blk["real_gain_t_p"] = float(st.ttest_1samp(g_real, 0).pvalue)
        for arm in ("constant", "shuffle", "coevmean"):
            if arm in vals:
                g = np.array(vals[arm][d]) - unc
                blk[arm] = {"gain_vs_uncond_paired": g.tolist(), "gain_mean_sd_ci95": E3.tci(g),
                            "share_of_real_gain": float(g.mean() / g_real.mean()),
                            "p_gain_vs_0": float(st.ttest_1samp(g, 0).pvalue)}
    return blk, False


def e3_mechanism(prefix, d, stack, seeds, miss):
    """Same computation as analyse_e3.mechanism, parametrised by job prefix and test stack."""
    jr, ju = f"{prefix}_real", f"{prefix}_uncond"
    if not (done(jr, "transfer_seeds.json") and done(ju, "transfer_seeds.json")):
        return None
    coh, AP, V = E3.coherence, E3.AP, E3.V
    stk = coh.load_stack(os.path.join(ROOT, stack))
    bs = AP.baseline_stats(stk["stack"], stk["co_index"])
    per_seed = {}
    for s in seeds:
        c = np.load(os.path.join(OUT, jr, f"musigma_{d}_seed{s}.npz"))
        u = np.load(os.path.join(OUT, ju, f"musigma_{d}_seed{s}.npz"))
        arr = np.load(os.path.join(OUT, jr, f"arrays_{d}_seed{s}.npz"))
        ref = arr["ref"]
        assert np.allclose(c["y_obs"], u["y_obs"]), "y_obs differs between arms"
        y = c["y_obs"]
        zc, zu = E3.z_of(c["mu"], c["sd"], y), E3.z_of(u["mu"], u["sd"], y)
        auc_c, auc_u = V.auc_score(zc, ref), V.auc_score(zu, ref)
        auc_mc_su = V.auc_score(E3.z_of(c["mu"], u["sd"], y), ref)
        auc_mu_sc = V.auc_score(E3.z_of(u["mu"], c["sd"], y), ref)
        dmu = (c["mu"] - u["mu"]).astype(np.float64)
        dsd = (c["sd"] - u["sd"]).astype(np.float64)
        dz = zc - zu
        ok = np.isfinite(dz) & np.isfinite(bs["mean"]) & np.isfinite(bs["std"])
        rho_mean = st.spearmanr(dz[ok], bs["mean"][ok])
        rho_std = st.spearmanr(dz[ok], bs["std"][ok])
        per_seed[str(s)] = {
            "z_recomputed_max_abs_diff_vs_saved": float(np.nanmax(np.abs(zc - arr["z"]))),
            "auc_cond": auc_c, "auc_uncond": auc_u, "auc_condmean_uncondsd": auc_mc_su, "auc_uncondmean_condsd": auc_mu_sc,
            "mean_part": auc_mc_su - auc_u, "variance_part": auc_mu_sc - auc_u, "total_gain": auc_c - auc_u,
            "dmu_logit": E3.spread(dmu), "dsd_logit": E3.spread(dsd), "dz": E3.spread(dz),
            "dmu_mean_ref_vs_nonref": [float(np.nanmean(dmu[ref])), float(np.nanmean(dmu[~ref]))],
            "dz_mean_ref_vs_nonref": [float(np.nanmean(dz[ref])), float(np.nanmean(dz[~ref]))],
            "spearman_dz_baseline_mean": [float(rho_mean.statistic), float(rho_mean.pvalue)],
            "spearman_dz_preevent_std": [float(rho_std.statistic), float(rho_std.pvalue)]}
    summ = {}
    for k in ("auc_cond", "auc_uncond", "auc_condmean_uncondsd", "auc_uncondmean_condsd", "mean_part", "variance_part", "total_gain"):
        summ[k] = E3.tci([per_seed[str(s)][k] for s in seeds])
    for k in ("dmu_logit", "dsd_logit", "dz"):
        summ[k + "_pixel_sd_mean_over_seeds"] = float(np.mean([per_seed[str(s)][k]["sd"] for s in seeds]))
        summ[k + "_pixel_mean_mean_over_seeds"] = float(np.mean([per_seed[str(s)][k]["mean"] for s in seeds]))
    summ["spearman_dz_baseline_mean_over_seeds"] = E3.tci([per_seed[str(s)]["spearman_dz_baseline_mean"][0] for s in seeds])
    summ["spearman_dz_preevent_std_over_seeds"] = E3.tci([per_seed[str(s)]["spearman_dz_preevent_std"][0] for s in seeds])
    return {"test_stack": stack, "co_index": int(stk["co_index"]), "summary": summ, "per_seed": per_seed}


def run_e3c(args, case="assam_k18"):
    spec = E3_SPECS[case]
    pre = spec["prefix"]
    precheck(spec["out"], args)
    if case != "assam_k18" and not args.out:
        raise SystemExit("e3c-check-k1819 is a code regression check: give --out <scratch path>")
    miss = []
    res = {"experiment": f"E3c rain-covariate controls, {spec['label']} (same analysis and preregistered reading as "
                         "analyse_e3.py)", "base_seeds": S5T, "directions": {d: v[0] for d, v in spec["dirs"].items()},
           "note": "shuffle permutation k paired with base seed 10k; gain = arm minus unconditioned, same base seed"}
    for metric in ("auc", "pr_auc"):
        vals = e3_arm_values(pre, metric, miss if metric == "auc" else [])
        res[metric] = {}
        for d in spec["dirs"]:
            if not vals:
                res[metric][d] = {"status": "no finished job"}
                continue
            blk, full = e3_block(vals, d)
            if full and metric == "auc":
                blk["preregistered_rule"] = E3.rule(blk)
            res[metric][d] = blk
    res["mechanism"] = {}
    for d, (lab, stack, te) in spec["dirs"].items():
        if done(f"{pre}_real", "transfer_seeds.json"):   # direction guard: the saved reference must be the test event's
            check_ref(np.load(os.path.join(OUT, f"{pre}_real", f"arrays_{d}_seed{S5T[0]}.npz"))["ref"], REF_TIF[te])
        m = e3_mechanism(pre, d, stack, S5T, miss)
        res["mechanism"][d] = m if m is not None else "NOT DONE: real/uncond jobs unfinished"
    # E2 numbers of the same hub cases (unconditioned vs conditioned)
    res["e2_view"] = {}
    for lab, jc, ju, d, te in E2_CASES:
        if jc.startswith(pre + "_"):
            tmp = []
            res["e2_view"][d] = e2_case(lab, jc, ju, d, te, tmp, boot=False)
    # print
    for d, (lab, stack, te) in spec["dirs"].items():
        a = res["auc"].get(d, {})
        print(f"\n== E3c {lab}")
        if "per_arm_mean_sd_ci95" not in a:
            print("  no finished arm")
            continue
        for arm, v in a["per_arm_mean_sd_ci95"].items():
            print(f"  {arm:9s} AUC mean {fnum(v[0], 4)} sd {fnum(v[1], 4)} CI [{fnum(v[2], 4)}, {fnum(v[3], 4)}]")
        if "real_gain_mean_sd_ci95" in a:
            g = a["real_gain_mean_sd_ci95"]
            print(f"  real gain {fnum(g[0], 4, True)} [{fnum(g[2], 4, True)}, {fnum(g[3], 4, True)}] p {a['real_gain_t_p']:.2g}")
            for arm in ("constant", "shuffle", "coevmean"):
                if arm in a:
                    b = a[arm]
                    ex = (f" p(vs real) {b['p_vs_real']:.2g} p(<half) {b['p_below_half_one_sided']:.2g}" if "p_vs_real" in b else "")
                    print(f"  {arm:9s} gain {fnum(b['gain_mean_sd_ci95'][0], 4, True)} [{fnum(b['gain_mean_sd_ci95'][2], 4, True)}, "
                          f"{fnum(b['gain_mean_sd_ci95'][3], 4, True)}] share {fnum(b['share_of_real_gain'], 2, True)} p(vs0) {b['p_gain_vs_0']:.2g}{ex}")
        if "preregistered_rule" in a:
            print("  RULE:", a["preregistered_rule"]["verdict"])
        else:
            print("  RULE: NOT EVALUABLE yet (needs real, uncond, constant, shuffle p1-p5 and coevmean)")
        m = res["mechanism"][d]
        if isinstance(m, dict):
            s_ = m["summary"]
            for k in ("auc_cond", "auc_uncond", "auc_condmean_uncondsd", "auc_uncondmean_condsd", "mean_part", "variance_part", "total_gain"):
                print(f"  mech {k:24s} {fnum(s_[k][0], 4, True)} [{fnum(s_[k][2], 4, True)}, {fnum(s_[k][3], 4, True)}]")
            for k in ("dmu_logit", "dsd_logit", "dz"):
                print(f"  mech {k}: pixel mean {fnum(s_[k + '_pixel_mean_mean_over_seeds'], 4, True)}, pixel sd {fnum(s_[k + '_pixel_sd_mean_over_seeds'], 4)}")
            print(f"  spearman dz~baseline mean {fnum(s_['spearman_dz_baseline_mean_over_seeds'][0], 3, True)}; "
                  f"dz~pre-event std {fnum(s_['spearman_dz_preevent_std_over_seeds'][0], 3, True)}; max |z recomputed - saved| "
                  f"{max(v['z_recomputed_max_abs_diff_vs_saved'] for v in m['per_seed'].values())}")
        else:
            print("  mechanism:", m)
        e2v = res["e2_view"].get(d)
        if e2v and "auc" in e2v:
            x = e2v["auc"]
            print(f"  E2 view: uncond {fnum(x['uncond']['mean'])} sd {fnum(x['uncond']['sd'])}, cond {fnum(x['cond']['mean'])} sd {fnum(x['cond']['sd'])}, "
                  f"diff {fnum(x['diff']['mean'], 3, True)} [{fnum(x['diff']['ci95'][0], 3, True)}, {fnum(x['diff']['ci95'][1], 3, True)}] p_t {fp(x['p_t'])}")
    finish(spec["out"], res, args, miss)


# ----------------------------------------------------------------------------------------------- E5
E5_WITHIN = [("k18", "Kerala 2018", "e1_k18", "e5_k18_total"), ("k19", "Kerala 2019", "e1_k19", "e5_k19_total"),
             ("sikkim", "Sikkim 2023", "e1_sikkim_a", "e5_sikkim_total"), ("hyd", "Hyderabad 2020", "e1_hyd", "e5_hyd_total"),
             ("assam", "Assam 2020", "e1_assam_a", "e5_assam_total")]


def run_e5(args):
    precheck("e5", args)
    miss = []
    res = {"experiment": "E5 rain window: 12-day pair total vs 3-day antecedent (RainGRU), paired by training seed / base seed",
           "note": HOLM_NOTE + "; primary Holm families: the five within-event contrasts, and the two transfer directions; "
                   "a family of all seven is given as a conservative alternative",
           "within": {}, "transfer": {}}
    for ev, lab, j3, jt in E5_WITHIN:
        R = {"label": lab, "job_3day": j3, "job_total": jt}
        try:
            a3 = load_within(j3, S5W)
        except Missing:
            miss.append(j3)
            a3 = None
        try:
            at = load_within(jt, S5W)
        except Missing:
            miss.append(jt)
            at = None
        if a3 is None or at is None:
            R["status"] = "missing " + ", ".join(j for j, x in ((j3, a3), (jt, at)) if x is None)
            res["within"][ev] = R
            continue
        for met, idx in (("auc", 0), ("pr_auc", 1)):
            b3 = [a3["models"][BI][s][idx] for s in S5W]
            r3 = [a3["models"][RN][s][idx] for s in S5W]
            rt = [at["models"][RN][s][idx] for s in S5W]
            bt = [at["models"][BI][s][idx] for s in S5W]
            M = {"bigru_a_3day_job": E1.summary(b3), "rain_3day": E1.summary(r3), "rain_total": E1.summary(rt),
                 "gain_3day_vs_bigru_a": E1.summary(np.array(r3) - np.array(b3)),
                 "gain_total_vs_bigru_a": E1.summary(np.array(rt) - np.array(bt)),
                 "per_seed_rain_3day": dict(zip(map(str, S5W), r3)), "per_seed_rain_total": dict(zip(map(str, S5W), rt))}
            M["total_minus_3day"] = paired(rt, r3)
            M["determinism_bigru_a_max_abs_delta_total_job_vs_3day_job"] = float(np.max(np.abs(np.array(bt) - np.array(b3))))
            R[met] = M
        res["within"][ev] = R
    for d, lab in (("A_to_B", "Kerala 2018 -> Kerala 2019"), ("B_to_A", "Kerala 2019 -> Kerala 2018")):
        R = {"label": lab}
        T3 = Tu = None
        try:
            T3 = load_transfer("e3_k1819_real", S5T, rain_conditioned=True)
        except Missing:
            miss.append("e3_k1819_real")
        try:
            Tu = load_transfer("e3_k1819_uncond", S5T, rain_conditioned=False)
        except Missing:
            miss.append("e3_k1819_uncond")
        try:
            Tt = load_transfer("e5_k1819_total", S5T, rain_conditioned=True)
        except Missing:
            miss.append("e5_k1819_total")
            Tt = None
        if T3 is None or Tt is None or Tu is None:
            R["status"] = "missing jobs"
            res["transfer"][d] = R
            continue
        for met in ("auc", "pr_auc"):
            r3 = [T3["cases"][d][s][met] for s in S5T]
            rt = [Tt["cases"][d][s][met] for s in S5T]
            un = [Tu["cases"][d][s][met] for s in S5T]
            M = {"uncond": E1.summary(un), "rain_3day": E1.summary(r3), "rain_total": E1.summary(rt),
                 "gain_3day_vs_uncond": E1.summary(np.array(r3) - np.array(un)),
                 "gain_total_vs_uncond": E1.summary(np.array(rt) - np.array(un)),
                 "per_seed_rain_3day": dict(zip(map(str, S5T), r3)), "per_seed_rain_total": dict(zip(map(str, S5T), rt))}
            M["total_minus_3day"] = paired(rt, r3)
            R[met] = M
        res["transfer"][d] = R
    # Holm
    for met in ("auc", "pr_auc"):
        pw = {ev: (res["within"][ev][met]["total_minus_3day"]["p_t"] if met in res["within"][ev] else None) for ev, *_ in E5_WITHIN}
        pt = {d: (res["transfer"][d][met]["total_minus_3day"]["p_t"] if met in res["transfer"][d] else None) for d in res["transfer"]}
        aw = holm_padded(pw, [e[0] for e in E5_WITHIN])
        at_ = holm_padded(pt, list(pt))
        p7 = {**{"w_" + k: v for k, v in pw.items()}, **{"t_" + k: v for k, v in pt.items()}}
        a7 = holm_padded(p7, list(p7))
        for ev in aw:
            x = res["within"][ev][met]["total_minus_3day"]
            x["p_t_holm"] = aw[ev]
            x["p_t_holm_family7"] = a7["w_" + ev]
        for d in at_:
            x = res["transfer"][d][met]["total_minus_3day"]
            x["p_t_holm"] = at_[d]
            x["p_t_holm_family7"] = a7["t_" + d]
    print("\n== E5 within-event (RainGRU, AUC; seeds 42,100-103). 3-day = E1 runs, total = e5 runs")
    for ev, lab, *_ in E5_WITHIN:
        R = res["within"][ev]
        if "auc" not in R:
            print(f"  {lab:16s} {R.get('status')}")
            continue
        m = R["auc"]
        x = m["total_minus_3day"]
        print(f"  {lab:16s} BiGRU-A {fnum(m['bigru_a_3day_job']['mean'])} | RainGRU 3-day {fnum(m['rain_3day']['mean'])} (gain {fnum(m['gain_3day_vs_bigru_a']['mean'], 3, True)}) | "
              f"total {fnum(m['rain_total']['mean'])} (gain {fnum(m['gain_total_vs_bigru_a']['mean'], 3, True)}) | total-3day {fnum(x['diff']['mean'], 3, True)} "
              f"[{fnum(x['diff']['ci95'][0], 3, True)}, {fnum(x['diff']['ci95'][1], 3, True)}] p_t {fp(x['p_t'])} holm {fp(x.get('p_t_holm'))} "
              f"holm7 {fp(x.get('p_t_holm_family7'))} | BiGRU-A determinism {m['determinism_bigru_a_max_abs_delta_total_job_vs_3day_job']:.1e}")
    print("== E5 transfer Kerala 2018 <-> Kerala 2019 (ensemble 5, AUC; base seeds 10-50). 3-day = e3_k1819_real")
    for d, R in res["transfer"].items():
        if "auc" not in R:
            print(f"  {R['label']:28s} {R.get('status')}")
            continue
        m = R["auc"]
        x = m["total_minus_3day"]
        print(f"  {R['label']:28s} uncond {fnum(m['uncond']['mean'])} | 3-day {fnum(m['rain_3day']['mean'])} (gain {fnum(m['gain_3day_vs_uncond']['mean'], 3, True)}) | "
              f"total {fnum(m['rain_total']['mean'])} (gain {fnum(m['gain_total_vs_uncond']['mean'], 3, True)}) | total-3day {fnum(x['diff']['mean'], 3, True)} "
              f"[{fnum(x['diff']['ci95'][0], 3, True)}, {fnum(x['diff']['ci95'][1], 3, True)}] p_t {fp(x['p_t'])} holm {fp(x.get('p_t_holm'))} holm7 {fp(x.get('p_t_holm_family7'))}")
    finish("e5", res, args, miss)


# ----------------------------------------------------------------------------------------------- main
RUN = {"e4": run_e4, "e3c": run_e3c, "e2": run_e2, "e5": run_e5}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=list(RUN) + ["all", "e3c-check-k1819"])
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--out", help="output JSON path (single analysis only)")
    ap.add_argument("--outputs", help="outputs_r1 directory (default: outputs_r1)")
    args = ap.parse_args()
    global OUT, LOGCHECK
    if args.outputs:
        OUT = os.path.abspath(args.outputs)
        LOGCHECK = False
    if args.cmd == "e3c-check-k1819":
        return run_e3c(args, "k1819")
    if args.cmd != "all":
        return RUN[args.cmd](args)
    if args.out:
        raise SystemExit("--out is not allowed with 'all'")
    fails = []
    for name in ("e4", "e3c", "e2", "e5"):
        try:
            RUN[name](args)
        except SystemExit as e:
            print(e)
            fails.append(name)
    if fails:
        print("REFUSED or failed:", fails)
        sys.exit(1)


if __name__ == "__main__":
    main()
