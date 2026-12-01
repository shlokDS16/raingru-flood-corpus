"""R1 E6 (preregistered: 04_EXPERIMENT_PLAN_P2.md amendment A2). Agreement of the study reference maps and the seed-42
z-score maps with independent Sentinel-2 layers exported by gee/gee_r1_e6_independent.js.

Usage: python experiments/analyse_e6_independent.py <repository root> <dir with r1_e6_*.tif> <out json>
"""
import json, sys
import numpy as np
import rasterio
from sklearn.metrics import average_precision_score
from stats_block_bootstrap import analyse, RNG

LAYERS = {  # event: (tif, fraction band name)
    "k18": ("r1_e6_k18_s2.tif", "flood_frac"),
    "k19": ("r1_e6_k19_s2.tif", "flood_frac"),
    "sikkim": ("r1_e6_sikkim_s2.tif", "change_frac"),
}
NAMES = {"z_enh": "BiGRU-A", "z_rain": "RainGRU", "ccd_loss": "CCD"}
PAIRS = [("RainGRU", "BiGRU-A"), ("BiGRU-A", "CCD")]


def overlap(ref, ind):
    tp = int((ref & ind).sum()); fp = int((~ref & ind).sum()); fn = int((ref & ~ind).sum())
    return {"n_ref": int(ref.sum()), "n_indep": int(ind.sum()), "tp": tp,
            "iou": tp / max(1, tp + fp + fn), "f1": 2 * tp / max(1, 2 * tp + fp + fn),
            "share_ref_in_indep": tp / max(1, int(ref.sum())), "share_indep_in_ref": tp / max(1, int(ind.sum()))}


def evaluate(a, valid, ind, rng):
    ref = (a["ref"] > 0)
    out = {"n_valid": int(valid.sum()), "overlap": overlap(ref[valid], ind[valid])}
    scores = {}
    for k, nm in NAMES.items():
        s = a[k].astype(float).copy(); s[~valid] = np.nan; scores[nm] = s
    yref = np.where(valid, ind, np.nan).astype(float)  # independent layer as the label; NaN outside valid
    out["vs_indep"] = analyse(scores, yref, PAIRS, rng)
    ok = valid.copy()
    for s in scores.values():
        ok &= np.isfinite(s)
    out["pr_auc_vs_indep"] = {nm: float(average_precision_score(ind[ok], s[ok])) for nm, s in scores.items()}
    out["prevalence_indep"] = float(ind[ok].mean())
    return out


def main(root, tifdir, outp):
    rng = np.random.default_rng(RNG)
    res = {"rule": "A2: valid if valid_frac >= 0.5; flagged if frac/valid_frac >= 0.5; usable if valid covers >= 20% "
                   "of the AOI and >= 20% of the study reference positives", "events": {}}
    for ev, (tif, band) in LAYERS.items():
        a = np.load(f"{root}/outputs_maps_{ev}/arrays.npz")
        with rasterio.open(f"{tifdir}/{tif}") as r:
            names = list(r.descriptions)
            vf = r.read(names.index("valid_frac") + 1).astype(float)
            ff = r.read(names.index(band) + 1).astype(float)
        assert vf.shape == a["ref"].shape, (ev, vf.shape, a["ref"].shape)
        vf = np.nan_to_num(vf); ff = np.nan_to_num(ff)
        valid = vf >= 0.5
        ind = np.zeros_like(valid)
        ind[valid] = (ff[valid] / vf[valid]) >= 0.5
        ref = a["ref"] > 0
        cov_aoi = float(valid.mean()); cov_pos = float(valid[ref].mean())
        e = {"valid_share_aoi": cov_aoi, "valid_share_ref_pos": cov_pos,
             "usable": bool(cov_aoi >= 0.2 and cov_pos >= 0.2)}
        if e["usable"]:
            e["aoi"] = evaluate(a, valid, ind, rng)
            if ev == "sikkim":
                with rasterio.open(f"{root}/data/sikkim2023_domain.tif") as r:
                    dom = r.read(1) > 0
                e["domain"] = evaluate(a, valid & dom, ind, rng)
        res["events"][ev] = e
        print(ev, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in e.items() if not isinstance(v, dict)},
              flush=True)
        for part in ("aoi", "domain"):
            if part in e:
                o = e[part]["overlap"]
                print(f"  {part}: IoU {o['iou']:.3f} F1 {o['f1']:.3f} ref-in-indep {o['share_ref_in_indep']:.3f} "
                      f"indep-in-ref {o['share_indep_in_ref']:.3f}; AUC vs indep",
                      {k: round(v["auc"], 3) for k, v in e[part]["vs_indep"]["auc"].items()}, flush=True)
    json.dump(res, open(outp, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:4])
