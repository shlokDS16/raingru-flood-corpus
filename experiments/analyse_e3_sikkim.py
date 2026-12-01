"""R1-E3b: preregistered analysis of the E3 rain-covariate controls, Sikkim 2023 within-event
(04_EXPERIMENT_PLAN_P2.md, section E3; same rule as R1-E3a, analyse_e3.py).

Gain = RainGRU - BiGRU-A (EnhancedGRU) AUC, the quantity of the published +0.041 (seed 42; stats_block_bootstrap.py).
Seeds 42, 100, 101, 102, 103 (n = 5, paired by training seed).
Arms:
  real     RainGRU of e1_sikkim_a (true rain series), seeds as above
  uncond   EnhancedGRU (BiGRU-A, no rain input) of e1_sikkim_a, same seeds
  constant RainGRU of e3_sikkim_constant (every pair, co-event included, set to the archive scene mean)
  coevmean RainGRU of e3_sikkim_coevmean (true series for training; co-event value replaced by the training mean)
  shuffle  RainGRU of e3_sikkim_shuffle_pk, k = 1..5, paired with seed k of the list (42, 100, ..., 103)
Every control gain is taken against the uncond arm of the SAME seed from e1_sikkim_a. Determinism check: the
EnhancedGRU AUC that each control job retrains for the same seed is compared with e1_sikkim_a's (it does not see
rain, so any difference is GPU nondeterminism and is reported).

Preregistered reading: if C-constant or C-shuffle reproduces at least half of the real gain (paired, n = 5) the
mechanism is not rain information; if only the real series gives the gain and C-coevent-mean removes it, the
rain-information mechanism is supported.

Run (repository root): CUDA_VISIBLE_DEVICES=-1 python experiments/analyse_e3_sikkim.py   (CPU; writes logs/e3_sikkim_analysis.json)
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyse_e3 import OUT, control_block, rule, tci  # noqa: E402

SEEDS = [42, 100, 101, 102, 103]
RAIN, BASE = "RainGRU", "EnhancedGRU"


def models(job):
    p = os.path.join(OUT, job, "seeds.json")
    if not os.path.exists(os.path.join(OUT, job, "DONE")) and not os.path.exists(p):
        raise SystemExit(f"job {job} not finished (no DONE / seeds.json)")
    with open(p) as f:
        m = json.load(f)["models"]
    for k in (RAIN, BASE):
        if k not in m:
            raise SystemExit(f"{job}: model key {k} missing; keys {list(m)}")
    return m


def get(m, name, s, metric):
    return m[name][str(s)][metric]


def analyse(metric):
    e1 = models("e1_sikkim_a")
    vals = {"real": {"w": [get(e1, RAIN, s, metric) for s in SEEDS]},
            "uncond": {"w": [get(e1, BASE, s, metric) for s in SEEDS]}}
    det = {}
    for arm, job in (("constant", "e3_sikkim_constant"), ("coevmean", "e3_sikkim_coevmean")):
        m = models(job)
        vals[arm] = {"w": [get(m, RAIN, s, metric) for s in SEEDS]}
        det[job] = [get(m, BASE, s, metric) - get(e1, BASE, s, metric) for s in SEEDS]
    sh = []
    for k, s in enumerate(SEEDS, start=1):
        job = f"e3_sikkim_shuffle_p{k}"
        m = models(job)
        sh.append(get(m, RAIN, s, metric))
        det[job] = [get(m, BASE, s, metric) - get(e1, BASE, s, metric)]
    vals["shuffle"] = {"w": sh}
    block = control_block(vals, "w")
    block["rule"] = rule(block)
    block["uncond_mean_sd_ci95"] = tci(vals["uncond"]["w"])
    block["real_mean_sd_ci95"] = tci(vals["real"]["w"])
    block["determinism_enhancedgru_delta_vs_e1"] = det
    block["determinism_max_abs"] = float(max(abs(x) for v in det.values() for x in v))
    return block


def main():
    out = {"case": "Sikkim 2023 within-event", "seeds": SEEDS, "gain": "RainGRU - BiGRU-A (EnhancedGRU)",
           "auc": analyse("auc"), "pr_auc": analyse("pr_auc")}
    dst = os.path.join(HERE, "logs", "e3_sikkim_analysis.json")
    with open(dst, "w") as f:
        json.dump(out, f, indent=2)
    b = out["auc"]
    g = b["real_gain_mean_sd_ci95"]
    print(f"real gain {g[0]:+.3f} [{g[2]:+.3f}, {g[3]:+.3f}] p={b['real_gain_t_p']:.3g}")
    for a in ("constant", "shuffle", "coevmean"):
        c = b[a]["gain_mean_sd_ci95"]
        print(f"  {a}: gain {c[0]:+.3f} [{c[2]:+.3f}, {c[3]:+.3f}] share {b[a]['share_of_real_gain']:.2f}")
    print("  verdict:", b["rule"]["verdict"])
    print("  determinism max |dAUC BiGRU-A|:", round(b["determinism_max_abs"], 4))
    print("written", dst)


if __name__ == "__main__":
    main()
