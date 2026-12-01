"""R1 revision, P2 step 2 (preregistered in 04_EXPERIMENT_PLAN_P2.md, E1 'Chance test'): spatial block bootstrap
AUC intervals, test against 0.5 and paired model differences on the saved SEED-42 arrays, plus pixel-wise DeLong
reported only for contrast (anti-conservative: ~1e5 spatially autocorrelated pixels treated as independent).

Blocks: 16 x 16 pixels, resampled with replacement (1,000 resamples, rng seed 2026). A block bootstrap draw is a
multinomial weight per block; weighted AUC is computed exactly with tie groups.
Usage (repository root): python experiments/stats_block_bootstrap.py . <out json>
"""
import json, sys
import numpy as np
import scipy.stats as st

B, NBOOT, RNG = 16, 1000, 2026


def prep(score, y):
    """Sort once; return group id per pixel (ties share a group) and number of groups."""
    u, inv = np.unique(score, return_inverse=True)
    return inv, len(u)


def wauc(g, ng, y, w):
    """Weighted Mann-Whitney AUC with ties counted 1/2."""
    pw = np.bincount(g, weights=w * y, minlength=ng)
    nw = np.bincount(g, weights=w * (1 - y), minlength=ng)
    below = np.cumsum(nw) - nw
    return float((pw * (below + 0.5 * nw)).sum() / (pw.sum() * nw.sum()))


def delong(y, a, b):
    """Fast DeLong (Sun and Xu 2014) for two correlated AUCs; returns AUC_a, AUC_b, two-sided p."""
    def comps(s):
        p, n = s[y == 1], s[y == 0]
        allr = st.rankdata(np.r_[p, n]); pr = st.rankdata(p); nr = st.rankdata(n)
        m, k = len(p), len(n)
        v10 = (allr[:m] - pr) / k; v01 = 1 - (allr[m:] - nr) / m
        return v10.mean(), v10, v01
    A1, a10, a01 = comps(a); A2, b10, b01 = comps(b)
    s10 = np.cov(np.vstack([a10, b10])); s01 = np.cov(np.vstack([a01, b01]))
    m, k = (y == 1).sum(), (y == 0).sum()
    var = (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / m + (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / k
    return A1, A2, float(2 * st.norm.sf(abs((A1 - A2) / np.sqrt(var))))


def analyse(scores, ref, pairs, rng):
    ok = np.isfinite(ref.astype(float))
    for s in scores.values():
        ok &= np.isfinite(s)
    H, W = ref.shape
    rr, cc = np.nonzero(ok)
    blk = (rr // B) * ((W + B - 1) // B) + cc // B
    ub, bidx = np.unique(blk, return_inverse=True)
    y = ref[ok].astype(float)
    sc = {k: v[ok].astype(float) for k, v in scores.items()}
    grp = {k: prep(v, y) for k, v in sc.items()}
    one = np.ones_like(y)
    point = {k: wauc(*grp[k], y, one) for k in sc}
    boot = {k: np.empty(NBOOT) for k in sc}
    for i in range(NBOOT):
        cnt = rng.multinomial(len(ub), np.full(len(ub), 1.0 / len(ub)))
        w = cnt[bidx].astype(float)
        if (w * y).sum() == 0 or (w * (1 - y)).sum() == 0:
            for k in sc: boot[k][i] = np.nan
            continue
        for k in sc:
            boot[k][i] = wauc(*grp[k], y, w)
    out = {"n_pixels": int(ok.sum()), "n_pos": int(y.sum()), "n_blocks": int(len(ub)), "auc": {}, "diff": {}}
    for k in sc:
        b = boot[k][np.isfinite(boot[k])]
        lo, hi = np.percentile(b, [2.5, 97.5])
        # two-sided bootstrap p for H0: AUC = 0.5 (shift-to-null percentile method)
        p05 = float(min(1.0, 2 * min(((b - point[k] + 0.5) >= point[k]).mean(),
                                    ((b - point[k] + 0.5) <= point[k]).mean())))
        out["auc"][k] = {"auc": point[k], "ci95": [float(lo), float(hi)], "boot_sd": float(b.std(ddof=1)),
                         "excludes_0.5": bool(lo > 0.5 or hi < 0.5), "p_vs_0.5": p05}
    for a, bb in pairs:
        d = boot[a] - boot[bb]; d = d[np.isfinite(d)]
        dp = point[a] - point[bb]
        lo, hi = np.percentile(d, [2.5, 97.5])
        pb = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
        _, _, pdl = delong(y.astype(int), sc[a], sc[bb])
        out["diff"][f"{a}-{bb}"] = {"diff": dp, "ci95": [float(lo), float(hi)], "p_block_bootstrap": pb,
                                    "p_delong_pixelwise_ANTICONSERVATIVE": pdl}
    return out


def main(root, outp):
    rng = np.random.default_rng(RNG)
    res = {"method": f"spatial block bootstrap, {B}x{B} px blocks, {NBOOT} resamples, rng {RNG}; seed-42 arrays",
           "within": {}, "transfer_maps_rerun": {}}
    names = {"z_plain": "GRU", "z_enh": "BiGRU-A", "z_rain": "RainGRU", "ccd_loss": "CCD"}
    pairs = [("RainGRU", "BiGRU-A"), ("BiGRU-A", "GRU"), ("BiGRU-A", "CCD"), ("RainGRU", "CCD")]
    for ev in ["k18", "k19", "sikkim", "hyd", "assam"]:
        a = np.load(f"{root}/outputs_maps_{ev}/arrays.npz")
        scores = {names[k]: a[k] for k in names}
        res["within"][ev] = analyse(scores, a["ref"] > 0, pairs, rng)
        print(ev, {k: round(v["auc"], 3) for k, v in res["within"][ev]["auc"].items()}, flush=True)
    # The only transfer arrays on disk: outputs_maps_transfer_{rain,uncond} (K18 <-> K19 maps re-run;
    # A_to_B conditioned AUC 0.644 here versus 0.649 in the first cross-event table, so these are a re-run, not that run).
    for d in ["A_to_B", "B_to_A"]:
        c = np.load(f"{root}/outputs_maps_transfer_rain/arrays_{d}.npz")
        u = np.load(f"{root}/outputs_maps_transfer_uncond/arrays_{d}.npz")
        assert (c["ref"] == u["ref"]).all()
        res["transfer_maps_rerun"][d] = analyse({"cond": c["z"], "uncond": u["z"]}, c["ref"] > 0,
                                                [("cond", "uncond")], rng)
        print(d, {k: round(v["auc"], 3) for k, v in res["transfer_maps_rerun"][d]["auc"].items()}, flush=True)
    json.dump(res, open(outp, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
