"""Phase 1C tests: rain-conditioned forecasting (C1) + applicability envelope (C2).
Run: python tests/test_rain.py    (exit 0 = all pass)

All data here is SYNTHETIC (labeled) — mechanism verification only, never a result.
"""
import os, sys, tempfile
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

import synth, coherence, detect
import applicability as AP
import model as M
import train as TR
import validate as V

cfg = yaml.safe_load(open(os.path.join(ROOT, "config.yaml")))
# keep the test snappy: small grid, small model
cfg["synthetic"].update({"T": 32, "H": 36, "W": 36})
cfg["model"]["hidden"] = 32
cfg["train"]["epochs"] = 12

_fail = []
def check(name, cond, extra=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({extra})" if extra else ""))
    if not cond:
        _fail.append(name)

# ---- 1) covariate windows: shapes + target alignment ----
T, H, W, w_in = 6, 2, 2, 2
co = T - 1
ls = np.zeros((T, H, W))
cov = np.arange(T, dtype=float)          # cov[t] = t, so alignment is directly readable
Xt, yt = coherence.make_training_windows(ls, w_in, co, cov=cov)
check("train windows 2-channel", Xt.shape == (3 * 4, 2, 2), f"shape={Xt.shape}")
check("train cov target-aligned k=0", np.allclose(Xt[0, :, 1], [1, 2]))
check("train cov target-aligned k=1", np.allclose(Xt[4, :, 1], [2, 3]))
Xd, yd, shp = coherence.make_detect_windows(ls, w_in, co, cov=cov)
check("detect windows 2-channel", Xd.shape == (4, 2, 2))
check("detect cov ends at co-event", np.allclose(Xd[0, :, 1], [co - 1, co]))
Xt1, _ = coherence.make_training_windows(ls, w_in, co)             # backward compatible
check("1-channel unchanged", Xt1.shape == (3 * 4, 2, 1))

# per-pixel covariate raster [T,H,W]
cov3 = np.stack([np.full((H, W), t, dtype=float) for t in range(T)])
Xt3, _ = coherence.make_training_windows(ls, w_in, co, cov=cov3)
check("raster covariate matches series", np.allclose(Xt3, Xt))

# ---- 2) rain series loader ----
with tempfile.TemporaryDirectory() as td:
    p_npy = os.path.join(td, "r.npy"); np.save(p_npy, np.array([0.1, 0.2, 0.3]))
    r1 = coherence.load_rain_series(p_npy, n_expected=3)
    check("npy loader", np.allclose(r1, [0.1, 0.2, 0.3]))
    p_csv = os.path.join(td, "r.csv")
    with open(p_csv, "w") as f:
        f.write("date,rain_mm\n2018-01-01,5.5\n2018-01-13,0.0\n2018-01-25,12.25\n")
    r2 = coherence.load_rain_series(p_csv, n_expected=3)
    check("csv loader (header+dates)", np.allclose(r2, [5.5, 0.0, 12.25]))
    bad = False
    try:
        coherence.load_rain_series(p_csv, n_expected=5)
    except ValueError:
        bad = True
    check("length mismatch raises", bad)

# ---- 3) covariate normalization: pre-event stats only ----
rr = np.zeros(10); rr[9] = 100.0                    # huge co-event value must not leak
rn, st = coherence.normalize_covariate(rr, co_index=9)
check("normalization ignores co-event", abs(st["mean"]) < 1e-9 and st["std"] <= 1e-6 * 100 + 1,
      f"mean={st['mean']:.3f}")
check("pre-event normalized ~0", abs(rn[:9].mean()) < 1e-6)

# ---- 4) rain-confounded synthetic generator ----
d1 = synth.generate_synthetic_rain(cfg, seed=7)
d2 = synth.generate_synthetic_rain(cfg, seed=7)
check("rainsynth reproducible", np.array_equal(d1["stack"], d2["stack"]))
stack, rain, dmg, co = d1["stack"], d1["rain"], d1["damage_mask"], d1["co_index"]
check("rainsynth rain at co-event", rain[co] >= 0.8, f"rain[co]={rain[co]:.2f}")
dry = [t for t in range(2, co) if rain[t] == 0]
scene_dry = np.mean([stack[t].mean() for t in dry])
check("rainsynth scene-wide co dip", stack[co][~dmg].mean() < scene_dry - 0.08,
      f"co_nondmg={stack[co][~dmg].mean():.2f} dry={scene_dry:.2f}")
urban = d1["base"] > 0.5                              # like-for-like comparison zone
check("rainsynth damage below same-class non-damage at co",
      stack[co][dmg & urban].mean() < stack[co][~dmg & urban].mean() - 0.05,
      f"dmg={stack[co][dmg & urban].mean():.2f} non_urban={stack[co][~dmg & urban].mean():.2f}")

# ---- 5) C1: rain-conditioned forecaster recovers the drowned signal ----
w_in = cfg["synthetic"]["w_in"]
L = coherence.logit_sq(stack)
rain_n, _ = coherence.normalize_covariate(rain, co)

Xu, yu = coherence.make_training_windows(L, w_in, co)
Xud, yud, shp = coherence.make_detect_windows(L, w_in, co)
mu_, _ = TR.train_model(M.build_model("enhanced", cfg), Xu, yu, cfg, seed=0)
zu = detect.z_scores(mu_, Xud, yud, shp)
auc_u = V.auc_score(zu, dmg)

Xc, yc = coherence.make_training_windows(L, w_in, co, cov=rain_n)
Xcd, ycd, _ = coherence.make_detect_windows(L, w_in, co, cov=rain_n)
mc_, _ = TR.train_model(M.build_model("enhanced", cfg, input_size=2), Xc, yc, cfg, seed=0)
zc = detect.z_scores(mc_, Xcd, ycd, shp)
auc_c = V.auc_score(zc, dmg)

print(f"       [info] unconditioned AUC={auc_u:.3f}  rain-conditioned AUC={auc_c:.3f}")
check("C1: conditioned beats unconditioned", auc_c > auc_u + 0.05,
      f"cond={auc_c:.3f} uncond={auc_u:.3f}")
check("C1: conditioned has strong skill", auc_c > 0.85, f"cond={auc_c:.3f}")

# ---- 6) C2: applicability envelope ----
bstats = AP.baseline_stats(stack, co)
check("baseline stats shapes", bstats["mean"].shape == stack.shape[1:])
env_c = AP.envelope_curve(zc, dmg, bstats["mean"], n_bins=6, min_flood=20)
finite = [a for a in env_c["auc"] if np.isfinite(a)]
check("envelope has finite bins", len(finite) >= 2, f"{len(finite)} finite bins")
edges = [0.0, 0.45, 0.60, 1.01]
strat = AP.stratified_metrics(zc, dmg, bstats["mean"], edges)
check("strata cover AOI", abs(sum(d["frac_aoi"] for d in strat) - 1.0) < 1e-6)
check("strata cover flood", abs(sum(d["flood_share"] for d in strat) - 1.0) < 1e-6)
fit = AP.fit_envelope([env_c])
amap = AP.applicability_map(bstats["mean"], fit)
check("applicability map shape/range", amap.shape == stack.shape[1:]
      and np.isfinite(amap).all() and amap.min() >= 0.0 and amap.max() <= 1.0)

# ---- 7) pipeline smoke: rainsynth end-to-end (RainGRU row + envelope + figures) ----
import pipeline as P
cfg_s = yaml.safe_load(open(os.path.join(ROOT, "config.yaml")))
cfg_s["synthetic"].update({"T": 28, "H": 28, "W": 28})
cfg_s["model"]["hidden"] = 24
cfg_s["train"]["epochs"] = 6
with tempfile.TemporaryDirectory() as td:
    res = P.run(cfg_s, mode="rainsynth", outdir=td, verbose=False)
    check("pipeline rainsynth: RainGRU row", "RainGRU" in res.get("metrics", {}))
    check("pipeline rainsynth: envelope + strata",
          "envelope" in res and "RainGRU" in res["envelope"] and "stratified" in res)
    check("pipeline rainsynth: figures written",
          os.path.exists(os.path.join(td, "fig_envelope.png"))
          and os.path.exists(os.path.join(td, "fig_maps.png"))
          and os.path.exists(os.path.join(td, "metrics.json")))

print(f"\n{len(_fail)} failures" if _fail else "\nALL PASS")
sys.exit(1 if _fail else 0)
