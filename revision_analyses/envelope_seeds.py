"""CPU only, added at revision stage (NOT preregistered; 1 December 2026).
Envelope transfer over the five E2 base seeds (10 to 50): AUC of each cross-event ensemble within the eight equal-count
bins of the recipient's pre-event mean coherence (src/applicability.envelope_curve, min 30 reference pixels per bin),
from the saved per-seed transfer arrays in outputs_r1 (E2/E3 runs, real rain arm and unconditioned).
Usage (repository root): python revision_analyses/envelope_seeds.py . <out json>"""
import json, os, sys
import numpy as np
ROOT = sys.argv[1]
sys.path.insert(0, os.path.join(ROOT, "src"))
from applicability import envelope_curve  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

CASES = {  # case: (folder cond, folder uncond, direction)
    "K18->K19": ("e3_k1819_real", "e3_k1819_uncond", "A_to_B"), "K19->K18": ("e3_k1819_real", "e3_k1819_uncond", "B_to_A"),
    "K18->Sikkim": ("e2_k18_sikkim_rain", "e2_k18_sikkim_uncond", "A_to_B"),
    "Sikkim->K18": ("e2_k18_sikkim_rain", "e2_k18_sikkim_uncond", "B_to_A"),
    "K18->Hyd": ("e2_k18_hyd_rain", "e2_k18_hyd_uncond", "A_to_B"), "Hyd->K18": ("e2_k18_hyd_rain", "e2_k18_hyd_uncond", "B_to_A"),
    "Assam->K18": ("e3_assam_k18_real", "e3_assam_k18_uncond", "A_to_B"),
    "K18->Assam": ("e3_assam_k18_real", "e3_assam_k18_uncond", "B_to_A"),
}
out = {"note": __doc__, "cases": {}}
for case, (fc, fu, d) in CASES.items():
    rec = {}
    for arm, f in (("cond", fc), ("uncond", fu)):
        rows = []
        for s in (10, 20, 30, 40, 50):
            a = np.load(f"{ROOT}/outputs_r1/{f}/arrays_{d}_seed{s}.npz")
            z, ref, bm = a["z"].astype(float), a["ref"] > 0, a["base_mean"]
            ok = np.isfinite(z)
            env = envelope_curve(z, ref, bm)
            rows.append({"seed": s, "auc": float(roc_auc_score(ref[ok], z[ok])), "bins": env["auc"],
                         "nflood": [b["n_flood"] for b in env["bins"]]})
        bins = np.array([r["bins"] for r in rows], float)
        rec[arm] = {"per_seed": rows, "auc_mean": float(np.mean([r["auc"] for r in rows])),
                    "bin_mean": np.nanmean(bins, 0).tolist(), "bin_min": np.nanmin(bins, 0).tolist(),
                    "bin_max": np.nanmax(bins, 0).tolist()}
        print(case, arm, "AUC", round(rec[arm]["auc_mean"], 3), "bins", np.round(rec[arm]["bin_mean"], 3),
              "top min/max", round(float(np.nanmin(bins[:, -1])), 3) if np.isfinite(bins[:, -1]).any() else None,
              round(float(np.nanmax(bins[:, -1])), 3) if np.isfinite(bins[:, -1]).any() else None, flush=True)
    out["cases"][case] = rec
json.dump(out, open(sys.argv[2], "w"), indent=1)
