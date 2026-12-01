"""R1-E3a: preregistered analysis of the E3 rain-covariate controls (04_EXPERIMENT_PLAN_P2.md, section E3).

Case: Kerala 2018 <-> Kerala 2019 transfer (ensemble 5). A = Kerala 2018 (data/coherence), B = Kerala 2019
(data/coherence_event2); A_to_B = train on K18, test on K19; B_to_A = train on K19, test on K18.
Arms (base seeds 10,20,30,40,50; n = 5, paired by base seed): real, uncond, constant, coevmean;
shuffle permutation k (k = 1..5) is paired with base seed 10k (only the seed-10k ensemble of each shuffle job is
used; the default seed-10 ensemble that every job also trains is not part of the preregistered pairing).

Preregistered reading: if C-constant or C-shuffle reproduces at least half of the real gain (paired, n = 5) the
mechanism is not rain information; if only the real series gives the gain and C-coevent-mean removes it, the
rain-information mechanism is supported for that case.

Mechanism (real vs uncond, from --dump-musigma): (i) per-pixel change in forecast mean and sd and its spread across
pixels; (ii) AUC of hybrid scores (conditioned mean with unconditioned sd, and the reverse); (iii) Spearman
correlation of the per-pixel change in z with baseline coherence and pre-event coherence variability.

Run (repository root): CUDA_VISIBLE_DEVICES=-1 python experiments/analyse_e3.py   (CPU only; reads outputs, writes logs/e3_k1819_analysis.json)
"""
import json
import os
import sys

import numpy as np
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
import coherence  # noqa: E402
import applicability as AP  # noqa: E402
import validate as V  # noqa: E402

OUT = os.path.join(ROOT, "outputs_r1")
SEEDS = [10, 20, 30, 40, 50]
DIRS = {"A_to_B": "K18->K19", "B_to_A": "K19->K18"}
TEST_STACK = {"A_to_B": "data/coherence_event2", "B_to_A": "data/coherence"}


def seeds_json(job):
    with open(os.path.join(OUT, job, "transfer_seeds.json")) as f:
        return json.load(f)["cases"]


def arm_values(metric):
    vals = {}
    for arm, job in (("real", "e3_k1819_real"), ("uncond", "e3_k1819_uncond"),
                     ("constant", "e3_k1819_constant"), ("coevmean", "e3_k1819_coevmean")):
        c = seeds_json(job)
        vals[arm] = {d: [c[d][str(s)][metric] for s in SEEDS] for d in DIRS}
    vals["shuffle"] = {d: [] for d in DIRS}
    for k, s in enumerate(SEEDS, start=1):
        c = seeds_json(f"e3_k1819_shuffle_p{k}")
        for d in DIRS:
            vals["shuffle"][d].append(c[d][str(s)][metric])
    return vals


def tci(x):
    x = np.asarray(x, float)
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    h = stats.t.ppf(0.975, len(x) - 1) * se
    return [float(m), float(x.std(ddof=1)), float(m - h), float(m + h)]


def control_block(vals, d):
    real, unc = np.array(vals["real"][d]), np.array(vals["uncond"][d])
    g_real = real - unc
    res = {"real_gain_paired": g_real.tolist(), "real_gain_mean_sd_ci95": tci(g_real),
           "real_gain_t_p": float(stats.ttest_1samp(g_real, 0).pvalue)}
    for arm in ("constant", "shuffle", "coevmean"):
        c = np.array(vals[arm][d])
        g = c - unc
        res[arm] = {
            "auc_per_seed": c.tolist(),
            "gain_vs_uncond_paired": g.tolist(),
            "gain_mean_sd_ci95": tci(g),
            "share_of_real_gain": float(g.mean() / g_real.mean()),
            "share_per_seed": (g / g_real).tolist(),
            "p_gain_vs_0": float(stats.ttest_1samp(g, 0).pvalue),
            "p_vs_real": float(stats.ttest_rel(c, real).pvalue),
            # one-sided: is the control gain below half the real gain (paired)?
            "p_below_half_one_sided": float(stats.ttest_1samp(g - 0.5 * g_real, 0, alternative="less").pvalue),
        }
    return res


def rule(block):
    reproduces = [a for a in ("constant", "shuffle") if block[a]["share_of_real_gain"] >= 0.5]
    coev_removes = block["coevmean"]["share_of_real_gain"] < 0.5
    if reproduces:
        verdict = "NOT RAIN INFORMATION (C-%s reproduces >= half of the real gain)" % "/".join(reproduces)
    elif coev_removes:
        verdict = "RAIN-INFORMATION MECHANISM SUPPORTED (only the real series gives the gain; C-coevent-mean removes it)"
    else:
        verdict = ("NEITHER preregistered condition met: C-constant and C-shuffle give < half of the gain, but "
                   "C-coevent-mean does not remove it (the preregistered rule does not classify this outcome)")
    return {"constant_or_shuffle_reproduce_half": reproduces, "coevmean_removes_gain": bool(coev_removes),
            "verdict": verdict}


def spread(x):
    x = x[np.isfinite(x)]
    q = np.percentile(x, [5, 25, 50, 75, 95])
    return {"mean": float(x.mean()), "sd": float(x.std()), "p05": float(q[0]), "p25": float(q[1]),
            "median": float(q[2]), "p75": float(q[3]), "p95": float(q[4])}


def z_of(mu, sd, y):
    return (mu.astype(np.float64) - y.astype(np.float64)) / np.maximum(sd.astype(np.float64), 1e-6)


def mechanism(d):
    st = coherence.load_stack(os.path.join(ROOT, TEST_STACK[d]))
    bs = AP.baseline_stats(st["stack"], st["co_index"])
    per_seed = {}
    for s in SEEDS:
        c = np.load(os.path.join(OUT, "e3_k1819_real", f"musigma_{d}_seed{s}.npz"))
        u = np.load(os.path.join(OUT, "e3_k1819_uncond", f"musigma_{d}_seed{s}.npz"))
        ref = np.load(os.path.join(OUT, "e3_k1819_real", f"arrays_{d}_seed{s}.npz"))["ref"]
        assert np.allclose(c["y_obs"], u["y_obs"]), "y_obs differs between arms"
        y = c["y_obs"]
        zc, zu = z_of(c["mu"], c["sd"], y), z_of(u["mu"], u["sd"], y)
        z_saved = np.load(os.path.join(OUT, "e3_k1819_real", f"arrays_{d}_seed{s}.npz"))["z"]
        auc_c, auc_u = V.auc_score(zc, ref), V.auc_score(zu, ref)
        auc_mc_su = V.auc_score(z_of(c["mu"], u["sd"], y), ref)   # conditioned mean, unconditioned sd
        auc_mu_sc = V.auc_score(z_of(u["mu"], c["sd"], y), ref)   # unconditioned mean, conditioned sd
        dmu = (c["mu"] - u["mu"]).astype(np.float64)
        dsd = (c["sd"] - u["sd"]).astype(np.float64)
        dz = zc - zu
        ok = np.isfinite(dz) & np.isfinite(bs["mean"]) & np.isfinite(bs["std"])
        rho_mean = stats.spearmanr(dz[ok], bs["mean"][ok])
        rho_std = stats.spearmanr(dz[ok], bs["std"][ok])
        per_seed[str(s)] = {
            "z_recomputed_max_abs_diff_vs_saved": float(np.nanmax(np.abs(zc - z_saved))),
            "auc_cond": auc_c, "auc_uncond": auc_u,
            "auc_condmean_uncondsd": auc_mc_su, "auc_uncondmean_condsd": auc_mu_sc,
            "mean_part": auc_mc_su - auc_u, "variance_part": auc_mu_sc - auc_u, "total_gain": auc_c - auc_u,
            "dmu_logit": spread(dmu), "dsd_logit": spread(dsd), "dz": spread(dz),
            "dmu_mean_ref_vs_nonref": [float(np.nanmean(dmu[ref])), float(np.nanmean(dmu[~ref]))],
            "dz_mean_ref_vs_nonref": [float(np.nanmean(dz[ref])), float(np.nanmean(dz[~ref]))],
            "spearman_dz_baseline_mean": [float(rho_mean.statistic), float(rho_mean.pvalue)],
            "spearman_dz_preevent_std": [float(rho_std.statistic), float(rho_std.pvalue)],
        }
    summ = {}
    for k in ("auc_cond", "auc_uncond", "auc_condmean_uncondsd", "auc_uncondmean_condsd",
              "mean_part", "variance_part", "total_gain"):
        summ[k] = tci([per_seed[str(s)][k] for s in SEEDS])
    for k in ("dmu_logit", "dsd_logit", "dz"):
        summ[k + "_pixel_sd_mean_over_seeds"] = float(np.mean([per_seed[str(s)][k]["sd"] for s in SEEDS]))
        summ[k + "_pixel_mean_mean_over_seeds"] = float(np.mean([per_seed[str(s)][k]["mean"] for s in SEEDS]))
    summ["spearman_dz_baseline_mean_over_seeds"] = tci([per_seed[str(s)]["spearman_dz_baseline_mean"][0] for s in SEEDS])
    summ["spearman_dz_preevent_std_over_seeds"] = tci([per_seed[str(s)]["spearman_dz_preevent_std"][0] for s in SEEDS])
    return {"test_stack": TEST_STACK[d], "co_index": int(st["co_index"]), "summary": summ, "per_seed": per_seed}


def main():
    out = {"note": __doc__.split("\n\n")[0], "seeds": SEEDS, "directions": DIRS}
    for metric in ("auc", "pr_auc"):
        vals = arm_values(metric)
        out[metric] = {}
        for d in DIRS:
            blk = {"per_arm_mean_sd_ci95": {a: tci(vals[a][d]) for a in vals},
                   "per_arm_per_seed": {a: vals[a][d] for a in vals}}
            blk.update(control_block(vals, d))
            if metric == "auc":
                blk["preregistered_rule"] = rule(blk)
            out[metric][d] = blk
    out["mechanism"] = {d: mechanism(d) for d in DIRS}
    dst = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", "e3_k1819_analysis.json")
    with open(dst, "w") as f:
        json.dump(out, f, indent=1)
    for d, lab in DIRS.items():
        a = out["auc"][d]
        print(f"== {lab}")
        for arm, v in a["per_arm_mean_sd_ci95"].items():
            print(f"  {arm:9s} AUC mean {v[0]:.4f} sd {v[1]:.4f} CI [{v[2]:.4f}, {v[3]:.4f}]")
        print(f"  real gain {a['real_gain_mean_sd_ci95'][0]:+.4f} [{a['real_gain_mean_sd_ci95'][2]:+.4f}, "
              f"{a['real_gain_mean_sd_ci95'][3]:+.4f}] p {a['real_gain_t_p']:.2g}")
        for arm in ("constant", "shuffle", "coevmean"):
            b = a[arm]
            print(f"  {arm:9s} gain {b['gain_mean_sd_ci95'][0]:+.4f} [{b['gain_mean_sd_ci95'][2]:+.4f}, "
                  f"{b['gain_mean_sd_ci95'][3]:+.4f}] share {b['share_of_real_gain']:+.2f} p(vs0) "
                  f"{b['p_gain_vs_0']:.2g} p(vs real) {b['p_vs_real']:.2g} p(<half) {b['p_below_half_one_sided']:.2g}")
        print("  RULE:", a["preregistered_rule"]["verdict"])
        m = out["mechanism"][d]["summary"]
        for k in ("auc_cond", "auc_uncond", "auc_condmean_uncondsd", "auc_uncondmean_condsd", "mean_part",
                  "variance_part", "total_gain"):
            print(f"  mech {k:24s} {m[k][0]:+.4f} [{m[k][2]:+.4f}, {m[k][3]:+.4f}]")
        for k in ("dmu_logit", "dsd_logit", "dz"):
            print(f"  mech {k}: pixel mean {m[k + '_pixel_mean_mean_over_seeds']:+.4f}, "
                  f"pixel sd {m[k + '_pixel_sd_mean_over_seeds']:.4f}")
        print(f"  spearman dz~baseline mean {m['spearman_dz_baseline_mean_over_seeds'][0]:+.3f}; "
              f"dz~pre-event std {m['spearman_dz_preevent_std_over_seeds'][0]:+.3f}")
        print("  max |z recomputed - saved|:",
              max(v["z_recomputed_max_abs_diff_vs_saved"] for v in out["mechanism"][d]["per_seed"].values()))
    print("written", dst)


if __name__ == "__main__":
    main()
