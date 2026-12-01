"""D17 (GRU cross-event) and D27 (training/validation NLL) analysis. CPU only. 2026-11-28."""
import json, os
import numpy as np
from scipy import stats
OUT = os.path.join(os.path.dirname(__file__), "..", "outputs_r1")
LOGS = os.path.join(os.path.dirname(__file__), "logs")
load = lambda n, f: json.load(open(os.path.join(OUT, n, f), encoding="utf-8"))

def ci(x):
    x = np.asarray(x, float); h = stats.t.ppf(.975, len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
    return [float(x.mean()-h), float(x.mean()+h)]

def holm(p):
    o = np.argsort(p); out = np.empty(len(p)); m = 0.0
    for r, i in enumerate(o):
        m = max(m, min(1.0, (len(p)-r)*p[i])); out[i] = m
    return out

rows = []
for gru, big, a, b in [("d17_k18_k19_gru", "e3_k1819_uncond", "Kerala 2018", "Kerala 2019"),
                       ("d17_k18_hyd_gru", "e2_k18_hyd_uncond", "Kerala 2018", "Hyderabad 2020"),
                       ("d17_k18_sikkim_gru", "e2_k18_sikkim_uncond", "Kerala 2018", "Sikkim 2023"),
                       ("d17_assam_k18_gru", "e3_assam_k18_uncond", "Assam 2020", "Kerala 2018")]:
    g, u = load(gru, "transfer_seeds.json")["cases"], load(big, "transfer_seeds.json")["cases"]
    for tag, name in (("A_to_B", f"{a} -> {b}"), ("B_to_A", f"{b} -> {a}")):
        s = sorted(g[tag], key=int); assert s == sorted(u[tag], key=int) and len(s) == 5
        r = {"case": name}
        for m in ("auc", "pr_auc"):
            x = np.array([g[tag][k][m] for k in s]); y = np.array([u[tag][k][m] for k in s])
            r[m] = {"gru_mean": float(x.mean()), "gru_ci": ci(x), "bigru_mean": float(y.mean()),
                    "diff_bigru_minus_gru": float((y-x).mean()), "diff_ci": ci(y-x),
                    "p_t": float(stats.ttest_rel(y, x).pvalue), "wilcoxon": float(stats.wilcoxon(y, x).pvalue)}
        rows.append(r)
for m in ("auc", "pr_auc"):
    for r, h in zip(rows, holm(np.array([r[m]["p_t"] for r in rows]))):
        r[m]["holm"] = float(h)
json.dump({"complete": True, "cases": rows}, open(os.path.join(LOGS, "d17_analysis.json"), "w"), indent=2)
print("== D17: case | GRU AUC [CI] | BiGRU-A AUC | BiGRU-A minus GRU [CI] p Holm | PR-AUC GRU / BiGRU-A (Holm)")
for r in rows:
    a, p = r["auc"], r["pr_auc"]
    print(f"{r['case']:30s} {a['gru_mean']:.3f} [{a['gru_ci'][0]:.3f},{a['gru_ci'][1]:.3f}] {a['bigru_mean']:.3f} "
          f"{a['diff_bigru_minus_gru']:+.3f} [{a['diff_ci'][0]:+.3f},{a['diff_ci'][1]:+.3f}] {a['p_t']:.3g} {a['holm']:.3g} | "
          f"{p['gru_mean']:.3f} / {p['bigru_mean']:.3f} ({p['holm']:.3g})")

res = {}
print("== D27: event arm | final train NLL | final val NLL | val-train gap (max abs over seeds) | final val minus min val (max over seeds) | epochs")
for ev in ("k18", "k19", "sikkim", "hyd", "assam"):
    H = [json.loads(l) for l in open(os.path.join(OUT, f"d27_{ev}", "history.jsonl"), encoding="utf-8")]
    for arm, cls, k in (("GRU", "PlainGRU", 1), ("BiGRU-A", "EnhancedGRU", 1), ("RainGRU", "EnhancedGRU", 2)):
        h = [r for r in H if r["model"] == cls and r["input_size"] == k]
        tr = np.array([r["train"][-1] for r in h]); va = np.array([r["val"][-1] for r in h])
        rise = np.array([r["val"][-1]-min(r["val"]) for r in h])
        res[f"{ev}/{arm}"] = {"n": len(h), "seeds": [r["seed"] for r in h], "epochs": len(h[0]["val"]),
            "n_windows": h[0]["n_windows"], "train_final_mean": float(tr.mean()), "val_final_mean": float(va.mean()),
            "gap_mean": float((va-tr).mean()), "gap_min": float((va-tr).min()), "gap_max": float((va-tr).max()),
            "val_rise_from_min_max": float(rise.max()),
            "best_epoch": [int(np.argmin(r["val"]))+1 for r in h]}
        d = res[f"{ev}/{arm}"]
        print(f"{ev:7s} {arm:8s} n={d['n']} {d['train_final_mean']:+.4f} {d['val_final_mean']:+.4f} "
              f"gap {d['gap_mean']:+.4f} [{d['gap_min']:+.4f},{d['gap_max']:+.4f}] rise_max {d['val_rise_from_min_max']:.4f} "
              f"ep {d['epochs']} best {d['best_epoch']}")
json.dump({"complete": True, "val_split": "random 20 percent of training windows (val_frac), not temporal", "runs": res},
          open(os.path.join(LOGS, "d27_analysis.json"), "w"), indent=2)
