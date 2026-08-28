"""Phase-1B integration tests: cross-event generalization + deep-ensemble uncertainty.
Run: python tests/test_upgrade.py   (exit 0 = all pass)
Heavier than test_core.py (trains several models); ~2-4 min on CPU.
"""
import os, sys
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

import synth, coherence, detect
import model as M
import train as TR
import ensemble as E
import validate as V

cfg = yaml.safe_load(open(os.path.join(ROOT, "config.yaml")))
cfg["train"]["epochs"] = 8            # keep integration test tractable
w_in = cfg["synthetic"]["w_in"]

_fail = []
def check(name, cond, extra=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({extra})" if extra else ""))
    if not cond:
        _fail.append(name)

# Two distinct events (different spatial layout + baseline) sharing temporal dynamics.
A = synth.generate_synthetic(cfg, seed=1, variant=0)
B = synth.generate_synthetic(cfg, seed=2, variant=1)
LA = coherence.logit_sq(A["stack"]); LB = coherence.logit_sq(B["stack"])
XtrA, ytrA = coherence.make_training_windows(LA, w_in, A["co_index"])
XtrB, ytrB = coherence.make_training_windows(LB, w_in, B["co_index"])
XdetB, yobsB, shpB = coherence.make_detect_windows(LB, w_in, B["co_index"])
maskB = B["damage_mask"]

# ---- Cross-event transfer: train on A, evaluate on unseen B ----
enh, _ = TR.train_model(M.build_model("enhanced", cfg), XtrA, ytrA, cfg, seed=0)
zB = detect.z_scores(enh, XdetB, yobsB, shpB)
check("transfer: z high in B damage", zB[maskB].mean() > zB[~maskB].mean() + 1.0,
      f"in={zB[maskB].mean():.2f} out={zB[~maskB].mean():.2f}")
mB, _ = detect.adaptive_threshold(zB, "otsu", cfg["detect"]["z_min"])
iouB = V.binary_metrics(mB, maskB)["iou"]
aucB = V.auc_score(zB, maskB)
check("transfer: IoU > 0.3 on unseen event", iouB > 0.3, f"IoU={iouB:.2f} AUC={aucB:.3f}")

# ---- Deep ensemble: train on A, detect on B, check calibration machinery ----
ens = E.DeepEnsemble.train(lambda: M.build_model("enhanced", cfg), XtrA, ytrA, cfg,
                           n_members=3, base_seed=10)
muA, sdA = ens.predict_musigma(XtrA[:5000])
check("ensemble predict shapes", muA.shape == (5000,) and sdA.shape == (5000,))
cal_in = V.regression_calibration(muA, sdA, ytrA[:5000])
check("ensemble in-sample calibration reasonable", cal_in["calibration_error"] < 0.20,
      f"ECE={cal_in['calibration_error']:.3f}")
muB, sdB = ens.predict_musigma(XdetB)
zBe = detect.z_from_prediction(muB, sdB, yobsB, shpB)
mBe, _ = detect.adaptive_threshold(zBe, "otsu", cfg["detect"]["z_min"])
iouBe = V.binary_metrics(mBe, maskB)["iou"]
check("ensemble transfer: IoU > 0.3 on unseen event", iouBe > 0.3, f"IoU={iouBe:.2f}")

# out-of-sample calibration on unseen event B (informational)
muBt, sdBt = ens.predict_musigma(XtrB[:5000])
cal_oos = V.regression_calibration(muBt, sdBt, ytrB[:5000])
print(f"\n[info] ensemble calibration error: in-sample(A)={cal_in['calibration_error']:.3f} "
      f"out-of-sample(B)={cal_oos['calibration_error']:.3f}")
print(f"[info] transfer A->B: single-model IoU={iouB:.3f} AUC={aucB:.3f} | ensemble IoU={iouBe:.3f}")

print(f"\n{'ALL PASS' if not _fail else 'FAILURES: ' + ', '.join(_fail)}")
sys.exit(1 if _fail else 0)
