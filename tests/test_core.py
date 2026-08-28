"""Runnable test suite for the algorithm core (no geospatial deps).
Run: python tests/test_core.py    (exit 0 = all pass)
"""
import os, sys, math
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

import synth, coherence, ccd, detect
import model as M
import train as TR
import validate as V

cfg = yaml.safe_load(open(os.path.join(ROOT, "config.yaml")))
cfg["train"]["epochs"] = 12          # keep the test snappy
np.random.seed(cfg["seed"])

_fail = []
def check(name, cond, extra=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({extra})" if extra else ""))
    if not cond:
        _fail.append(name)

# ---- Task 2: synthetic generator ----
d1 = synth.generate_synthetic(cfg)
d2 = synth.generate_synthetic(cfg)
stack, mask, co = d1["stack"], d1["damage_mask"], d1["co_index"]
check("synth reproducible", np.array_equal(stack, d2["stack"]))
check("synth range [0,1]", stack.min() >= 0 and stack.max() <= 1)
co_img = stack[co]
check("synth injected drop", co_img[mask].mean() < co_img[~mask].mean() - 0.2,
      f"in={co_img[mask].mean():.2f} out={co_img[~mask].mean():.2f}")

# ---- Task 3: logit transform ----
check("logit_sq(0.7071)=~0", abs(coherence.logit_sq(0.70710678)) < 1e-3)
xs = np.array([0.05, 0.2, 0.5, 0.8, 0.95])
check("logit monotonic", np.all(np.diff(coherence.logit_sq(xs)) > 0))
check("logit roundtrip", np.allclose(coherence.inv_logit_sq(coherence.logit_sq(xs)), xs, atol=1e-6))

logit_stack = coherence.logit_sq(stack)
Xtr, ytr = coherence.make_training_windows(logit_stack, cfg["synthetic"]["w_in"], co)
Xdet, yobs, shp = coherence.make_detect_windows(logit_stack, cfg["synthetic"]["w_in"], co)
check("train windows shape", Xtr.ndim == 3 and Xtr.shape[1] == cfg["synthetic"]["w_in"])
check("detect windows shape", Xdet.shape[0] == stack.shape[1] * stack.shape[2])

# ---- Task 4: CCD ----
loss = ccd.coherence_loss(stack[co - 1], stack[co])
check("ccd loss positive in damage", loss[mask].mean() > loss[~mask].mean())
ccd_mask, ccd_thr = ccd.threshold(loss, "otsu", cfg["ccd"]["fixed_threshold"])
ccd_iou = V.binary_metrics(ccd_mask, mask)["iou"]
check("ccd IoU > 0.3", ccd_iou > 0.3, f"IoU={ccd_iou:.2f} thr={ccd_thr:.2f}")

# ---- Task 5: models ----
plain = M.build_model("plain", cfg)
enh = M.build_model("enhanced", cfg)
import torch
with torch.no_grad():
    mu, lv = plain(torch.zeros(5, 8, 1))
check("plain forward shape", mu.shape == (5,) and lv.shape == (5,))
check("param counts > 0", M.count_params(plain) > 0 and M.count_params(enh) > 0,
      f"plain={M.count_params(plain)} enh={M.count_params(enh)}")
check("enhanced has attention", hasattr(enh, "attn"))

# ---- Task 6: training ----
check("gaussian_nll hand value",
      abs(float(TR.gaussian_nll(torch.zeros(1), torch.zeros(1), torch.zeros(1))) - 0.5*math.log(2*math.pi)) < 1e-5)
plain, hist_p = TR.train_model(plain, Xtr, ytr, cfg)
enh, hist_e = TR.train_model(enh, Xtr, ytr, cfg)
check("plain val loss decreased", hist_p["val"][-1] < hist_p["val"][0],
      f"{hist_p['val'][0]:.3f}->{hist_p['val'][-1]:.3f}")
r2p = TR.r2_on_val(plain, Xtr, ytr, cfg)
check("plain R2 > 0.5", r2p > 0.5, f"R2={r2p:.3f}")

# ---- Task 7: detection ----
zp = detect.z_scores(plain, Xdet, yobs, shp)
ze = detect.z_scores(enh, Xdet, yobs, shp)
check("z high in damage (plain)", zp[mask].mean() > zp[~mask].mean() + 1.0,
      f"in={zp[mask].mean():.2f} out={zp[~mask].mean():.2f}")
mp, tp_ = detect.adaptive_threshold(zp, "otsu", cfg["detect"]["z_min"])
me, te_ = detect.adaptive_threshold(ze, "otsu", cfg["detect"]["z_min"])
iou_p = V.binary_metrics(mp, mask)["iou"]
iou_e = V.binary_metrics(me, mask)["iou"]
check("plain z IoU > 0.3", iou_p > 0.3, f"IoU={iou_p:.2f}")
check("enhanced z IoU > 0.3", iou_e > 0.3, f"IoU={iou_e:.2f}")

# ---- Task 8: validation ----
perfect = V.binary_metrics(mask, mask)
check("perfect f1/iou/kappa=1", abs(perfect["f1"]-1)<1e-9 and abs(perfect["iou"]-1)<1e-9 and abs(perfect["kappa"]-1)<1e-9)
# hand case: pred=[1,1,0,0], ref=[1,0,0,0] -> tp1 fp1 fn0 tn2
hp = np.array([1,1,0,0], bool); hr = np.array([1,0,0,0], bool)
hm = V.binary_metrics(hp, hr)
check("hand precision=0.5", abs(hm["precision"]-0.5)<1e-9)
check("hand recall=1.0", abs(hm["recall"]-1.0)<1e-9)
check("hand f1=0.667", abs(hm["f1"]-2/3)<1e-6)
check("hand iou=0.5", abs(hm["iou"]-0.5)<1e-9)
check("auc perfect=1", abs(V.auc_score(mask.astype(float), mask)-1.0)<1e-9)
auc_e = V.auc_score(ze, mask)
check("enhanced AUC > 0.9", auc_e > 0.9, f"AUC={auc_e:.3f}")

# ---- Method discrimination: recurring variability (the core claim) ----
conf = d1["confuser_mask"]
fp_ccd = ccd_mask[conf].mean()
fp_plain = mp[conf].mean()
fp_enh = me[conf].mean()
check("CCD false-positives on recurring variability", fp_ccd > 0.3, f"fp={fp_ccd:.2f}")
check("temporal model suppresses recurring variability",
      fp_enh < fp_ccd and fp_plain < fp_ccd, f"ccd={fp_ccd:.2f} plain={fp_plain:.2f} enh={fp_enh:.2f}")
f1_ccd = V.binary_metrics(ccd_mask, mask)["f1"]
f1_enh = V.binary_metrics(me, mask)["f1"]
check("temporal F1 >= CCD F1", f1_enh >= f1_ccd, f"ccd={f1_ccd:.2f} enh={f1_enh:.2f}")

# ---- Phase 1B: validation rigor (bootstrap CI, PR-AUC, UQ calibration) ----
ci = V.bootstrap_ci(me, mask, metric="f1", n=200, seed=1)
check("bootstrap CI brackets point", ci["lo"] <= ci["point"] <= ci["hi"] + 1e-9,
      f"[{ci['lo']:.3f}, {ci['hi']:.3f}] point={ci['point']:.3f}")
check("PR-AUC enhanced > 0.9", V.pr_auc(ze, mask) > 0.9, f"AP={V.pr_auc(ze, mask):.3f}")
rngc = np.random.default_rng(0)
mu0 = np.zeros(20000); sd0 = np.ones(20000)
cal_good = V.regression_calibration(mu0, sd0, rngc.normal(mu0, sd0))
cal_bad = V.regression_calibration(mu0, sd0, rngc.normal(mu0, 3 * sd0))
check("UQ calibration ~ nominal when well-calibrated", cal_good["calibration_error"] < 0.05,
      f"ECE={cal_good['calibration_error']:.3f}")
check("UQ calibration flags under-dispersion", cal_bad["calibration_error"] > cal_good["calibration_error"],
      f"bad={cal_bad['calibration_error']:.3f} good={cal_good['calibration_error']:.3f}")

print("\n--- synthetic summary (NOT a real result; illustrates the mechanism only) ---")
print(f"{'method':9} {'IoU':>6} {'F1':>6} {'AUC':>6} {'confuser-FP':>12}")
print(f"{'CCD':9} {ccd_iou:6.3f} {f1_ccd:6.3f} {V.auc_score(loss, mask):6.3f} {fp_ccd:12.2f}")
print(f"{'PlainGRU':9} {iou_p:6.3f} {V.binary_metrics(mp,mask)['f1']:6.3f} {V.auc_score(zp, mask):6.3f} {fp_plain:12.2f}")
print(f"{'EnhGRU':9} {iou_e:6.3f} {f1_enh:6.3f} {auc_e:6.3f} {fp_enh:12.2f}")

print(f"\n{'ALL PASS' if not _fail else 'FAILURES: ' + ', '.join(_fail)}")
sys.exit(1 if _fail else 0)
