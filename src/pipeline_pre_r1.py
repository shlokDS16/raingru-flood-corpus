"""End-to-end orchestration: coherence stack -> CCD + RNN-GRU damage proxies -> validation -> figures.

Run the synthetic demonstration:
    python src/pipeline.py --mode synthetic
Run on real ASF-HyP3 coherence (a directory of *_corr.tif) with a reference flood raster:
    python src/pipeline.py --mode real --source data/coherence --ref data/reference_flood.tif
"""
import os, sys, json, argparse
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synth, coherence, ccd, detect, figures
import applicability as AP
import model as M
import train as TR
import validate as V
import ensemble as E

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _cap_windows(X, y, cap, seed, tag="", X2=None, verbose=True):
    """Uniform training-window cap: seeded random subsample when N > cap. Large stacks
    (e.g., Sikkim: 54 epochs x 391k px = 17.6M windows) are massively redundant — 45
    shifted copies per pixel — so a capped subsample loses little and keeps runtimes
    uniform across events. The SAME indices are applied to the conditioned variant (X2)
    so the C1 ablation trains on identical samples."""
    N = X.shape[0]
    if cap is None or N <= cap:
        return X, y, X2
    idx = np.random.default_rng(seed).choice(N, cap, replace=False)
    if verbose:
        print(f"[pipeline] {tag}training windows capped {N} -> {cap} (seeded subsample)")
    return X[idx], y[idx], (X2[idx] if X2 is not None else None)


def _load_ref(ref, shape):
    if ref is None:
        return None
    if isinstance(ref, np.ndarray):
        return ref.astype(bool)
    import rasterio
    with rasterio.open(ref) as ds:
        arr = ds.read(1)
    return (arr > 0)


def run(cfg, source=None, mode="synthetic", outdir=None, ref=None, rain=None,
        seeds=1, max_train_windows=4_000_000, verbose=True):
    """Single-event pipeline. rain (Phase 1C): per-epoch rain series — a .npy/.csv path
    or an ndarray [T] / [T,H,W] — enables the rain-conditioned forecaster ('RainGRU')
    alongside the unconditioned models (the C1 ablation). seeds>1 adds across-seed
    AUC/F1 ranges for the threshold-sensitive metrics. max_train_windows: uniform cap
    (seeded subsample) applied to every event; None disables."""
    outdir = outdir or os.path.join(ROOT, "outputs")
    os.makedirs(outdir, exist_ok=True)
    w_in = cfg.get("w_in", cfg["synthetic"]["w_in"])

    if mode == "synthetic":
        data = synth.generate_synthetic(cfg)
        ref_mask = data["damage_mask"]
        synthetic = True
    elif mode == "rainsynth":
        data = synth.generate_synthetic_rain(cfg)
        ref_mask = data["damage_mask"]
        synthetic = True
        if rain is None:
            rain = data["rain"]          # the true synthetic forcing
    else:
        data = coherence.load_stack(source)
        synthetic = False
        ref_mask = _load_ref(ref, data["stack"].shape[1:])

    stack, co = data["stack"], data["co_index"]
    H, W = stack.shape[1:]
    logit_stack = coherence.logit_sq(stack)
    Xtr, ytr = coherence.make_training_windows(logit_stack, w_in, co)
    Xdet, yobs, shp = coherence.make_detect_windows(logit_stack, w_in, co)

    # Optional exogenous rain forcing, standardized on PRE-event epochs only (no leakage).
    rain_norm = None
    Xtr_r = Xdet_r = yobs_r = None
    if rain is not None:
        rain_arr = rain if isinstance(rain, np.ndarray) else \
            coherence.load_rain_series(rain, n_expected=stack.shape[0])
        rain_norm, _rs = coherence.normalize_covariate(rain_arr, co)
        Xtr_r, _ = coherence.make_training_windows(logit_stack, w_in, co, cov=rain_norm)
        Xdet_r, yobs_r, _ = coherence.make_detect_windows(logit_stack, w_in, co, cov=rain_norm)

    if verbose:
        print(f"[pipeline] mode={mode} stack={stack.shape} train_windows={Xtr.shape[0]} "
              f"rain={'yes' if rain_norm is not None else 'no'} "
              f"{'(SYNTHETIC — not a real result)' if synthetic else ''}")
    Xtr, ytr, Xtr_r = _cap_windows(Xtr, ytr, max_train_windows, cfg["seed"], X2=Xtr_r,
                                   verbose=verbose)

    # Models (unconditioned)
    plain, _ = TR.train_model(M.build_model("plain", cfg), Xtr, ytr, cfg, verbose=False)
    enh, _ = TR.train_model(M.build_model("enhanced", cfg), Xtr, ytr, cfg, verbose=False)
    zp = detect.z_scores(plain, Xdet, yobs, shp)
    ze = detect.z_scores(enh, Xdet, yobs, shp)
    mp, _ = detect.adaptive_threshold(zp, "otsu", cfg["detect"]["z_min"])
    me, _ = detect.adaptive_threshold(ze, "otsu", cfg["detect"]["z_min"])

    # Rain-conditioned forecaster (same architecture + target-aligned exogenous channel;
    # trains on the SAME capped sample as the unconditioned model — tight ablation)
    zr = mr = None
    if rain_norm is not None:
        cond, _ = TR.train_model(M.build_model("enhanced", cfg, input_size=Xtr_r.shape[2]),
                                 Xtr_r, ytr, cfg, verbose=False)
        zr = detect.z_scores(cond, Xdet_r, yobs_r, shp)
        mr, _ = detect.adaptive_threshold(zr, "otsu", cfg["detect"]["z_min"])

    # CCD baseline
    loss = ccd.coherence_loss(stack[co - 1], stack[co])
    ccd_mask, ccd_thr = ccd.threshold(loss, cfg["ccd"]["threshold_method"], cfg["ccd"]["fixed_threshold"])

    results = {"mode": mode, "synthetic": synthetic, "ccd_threshold": ccd_thr}
    env = None
    if ref_mask is not None:
        results["metrics"] = {
            "CCD": _score_metrics(ccd_mask, ref_mask, loss),
            "PlainGRU": _score_metrics(mp, ref_mask, zp),
            "EnhancedGRU": _score_metrics(me, ref_mask, ze),
        }
        if zr is not None:
            results["metrics"]["RainGRU"] = _score_metrics(mr, ref_mask, zr)

        # Applicability envelope (C2): skill vs baseline coherence + fixed strata table.
        bstats = AP.baseline_stats(stack, co)
        env = {"CCD": AP.envelope_curve(loss, ref_mask, bstats["mean"]),
               "EnhancedGRU": AP.envelope_curve(ze, ref_mask, bstats["mean"])}
        if zr is not None:
            env["RainGRU"] = AP.envelope_curve(zr, ref_mask, bstats["mean"])
        results["envelope"] = env
        edges = [0.0, 0.45, 0.60, 1.0001]
        strat = {"EnhancedGRU": AP.stratified_metrics(ze, ref_mask, bstats["mean"], edges)}
        if zr is not None:
            strat["RainGRU"] = AP.stratified_metrics(zr, ref_mask, bstats["mean"], edges)
        results["stratified"] = strat

        # Across-seed ranges for threshold-sensitive metrics (2026-08-26 reproducibility finding).
        if seeds > 1:
            results["seed_range"] = {}
            specs = [("EnhancedGRU", Xtr, ytr, Xdet, yobs, Xtr.shape[2])]
            if rain_norm is not None:
                specs.append(("RainGRU", Xtr_r, ytr, Xdet_r, yobs_r, Xtr_r.shape[2]))
            for name, Xt_, yt_, Xd_, yo_, isz in specs:
                aucs, f1s = [], []
                for s_ in range(seeds):
                    m_, _ = TR.train_model(M.build_model("enhanced", cfg, input_size=isz),
                                           Xt_, yt_, cfg, seed=100 + s_, verbose=False)
                    z_ = detect.z_scores(m_, Xd_, yo_, shp)
                    mk_, _ = detect.adaptive_threshold(z_, "otsu", cfg["detect"]["z_min"])
                    aucs.append(V.auc_score(z_, ref_mask))
                    f1s.append(V.binary_metrics(mk_, ref_mask)["f1"])
                results["seed_range"][name] = {"auc": aucs, "f1": f1s}

    # Figures
    figs = []
    gt = ref_mask if ref_mask is not None else stack[co]
    panel = {"Reference": gt, "CCD": ccd_mask, "PlainGRU": mp, "EnhancedGRU": me}
    if mr is not None:
        panel["RainGRU"] = mr
    figs.append(figures.map_panel(panel, os.path.join(outdir, "fig_maps.png"),
                                  "Damage-proxy maps", synthetic))
    if ref_mask is not None:
        figs.append(figures.zscore_hist(ze, ref_mask, os.path.join(outdir, "fig_zhist.png"), synthetic))
        roc_scores = {"CCD": (loss, ref_mask), "PlainGRU": (zp, ref_mask), "EnhancedGRU": (ze, ref_mask)}
        if zr is not None:
            roc_scores["RainGRU"] = (zr, ref_mask)
        figs.append(figures.roc_panel(roc_scores, os.path.join(outdir, "fig_roc.png"), synthetic))
        figs.append(figures.pr_curve(roc_scores, os.path.join(outdir, "fig_pr.png"), synthetic))
        figs.append(figures.metric_bars(results["metrics"], os.path.join(outdir, "fig_metrics.png"),
                                        synthetic=synthetic))
        figs.append(figures.envelope_plot(env, os.path.join(outdir, "fig_envelope.png"), synthetic))
        # sample damaged pixel = highest z inside the reference
        zz = np.where(ref_mask, ze, -np.inf)
        r, c = np.unravel_index(int(np.argmax(zz)), zz.shape)
        idx, mu, sd = detect.predict_pixel_series(enh, logit_stack[:, r, c], w_in)
        figs.append(figures.pixel_timeseries(stack[:, r, c], idx, mu, sd, co,
                    os.path.join(outdir, "fig_pixel.png"), coherence.inv_logit_sq, synthetic))
    results["figures"] = figs

    # Raster dump for map figures (GRS pivot 2026-09-05): z maps, masks, baseline mean, CCD loss.
    np.savez_compressed(os.path.join(outdir, "arrays.npz"), z_plain=zp, z_enh=ze,
                        z_rain=(zr if zr is not None else np.full_like(ze, np.nan)),
                        mask_plain=mp, mask_enh=me,
                        mask_rain=(mr if mr is not None else np.zeros_like(me)),
                        ccd_loss=loss, ccd_mask=ccd_mask,
                        base_mean=AP.baseline_stats(stack, co)["mean"],
                        base_std=AP.baseline_stats(stack, co)["std"],
                        ref=(ref_mask if ref_mask is not None else np.zeros_like(me)),
                        co_coh=stack[co], pre_coh=stack[co - 1])

    with open(os.path.join(outdir, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2, default=float)

    if verbose and "metrics" in results:
        print(f"\n{'method':12} {'F1':>6} {'IoU':>6} {'kappa':>6} {'AUC':>6} {'PR-AUC':>7}")
        for nm, mt in results["metrics"].items():
            print(f"{nm:12} {mt['f1']:6.3f} {mt['iou']:6.3f} {mt['kappa']:6.3f} "
                  f"{mt['auc']:6.3f} {mt['pr_auc']:7.3f}")
        if "seed_range" in results:
            for nm, rr in results["seed_range"].items():
                print(f"seed-range {nm}: AUC {min(rr['auc']):.3f}-{max(rr['auc']):.3f}  "
                      f"F1 {min(rr['f1']):.3f}-{max(rr['f1']):.3f}  (n={seeds})")
        print(f"\noutputs -> {outdir}")
    return results


def _score_metrics(mask_pred, ref, cont_score):
    m = V.binary_metrics(mask_pred, ref)
    m["auc"] = V.auc_score(cont_score, ref)
    m["pr_auc"] = V.pr_auc(cont_score, ref)
    return m


def run_ablation(cfg, outdir=None, n_ensemble=3, verbose=True):
    """SYNTHETIC top-tier demo: within-event ablation (CCD/plain/enhanced/transformer/ensemble),
    cross-event transfer (train A -> test B), calibrated-UQ, and the full figure set.
    Illustrates the methodology; NOT a real result."""
    outdir = outdir or os.path.join(ROOT, "outputs_ablation")
    os.makedirs(outdir, exist_ok=True)
    w_in = cfg.get("w_in", cfg["synthetic"]["w_in"])
    zmin = cfg["detect"]["z_min"]

    A = synth.generate_synthetic(cfg, seed=1, variant=0)
    B = synth.generate_synthetic(cfg, seed=2, variant=1)
    LA, LB = coherence.logit_sq(A["stack"]), coherence.logit_sq(B["stack"])
    coA, coB = A["co_index"], B["co_index"]
    XtrA, ytrA = coherence.make_training_windows(LA, w_in, coA)
    XdetA, yobsA, shpA = coherence.make_detect_windows(LA, w_in, coA)
    XtrB, ytrB = coherence.make_training_windows(LB, w_in, coB)
    XdetB, yobsB, shpB = coherence.make_detect_windows(LB, w_in, coB)
    refA, refB = A["damage_mask"], B["damage_mask"]

    res = {"within_event": {}, "transfer": {}, "synthetic": True}
    masks, scores = {}, {}

    # CCD baseline (event A)
    lossA = ccd.coherence_loss(A["stack"][coA - 1], A["stack"][coA])
    ccdA, _ = ccd.threshold(lossA, cfg["ccd"]["threshold_method"], cfg["ccd"]["fixed_threshold"])
    res["within_event"]["CCD"] = _score_metrics(ccdA, refA, lossA)
    masks["CCD"], scores["CCD"] = ccdA, lossA

    # Single models (train on A, evaluate on A)
    trained = {}
    for kind in ["plain", "enhanced", "transformer"]:
        mdl, _ = TR.train_model(M.build_model(kind, cfg), XtrA, ytrA, cfg, seed=0)
        trained[kind] = mdl
        z = detect.z_scores(mdl, XdetA, yobsA, shpA)
        mk, _ = detect.adaptive_threshold(z, "otsu", zmin)
        res["within_event"][kind] = _score_metrics(mk, refA, z)
        masks[kind], scores[kind] = mk, z
        if verbose:
            print(f"[ablation] {kind:11} F1={res['within_event'][kind]['f1']:.3f}")

    # Deep ensemble (enhanced) on A
    ens = E.DeepEnsemble.train(lambda: M.build_model("enhanced", cfg), XtrA, ytrA, cfg,
                               n_members=n_ensemble, base_seed=10)
    muA, sdA = ens.predict_musigma(XdetA)
    zAe = detect.z_from_prediction(muA, sdA, yobsA, shpA)
    mkAe, _ = detect.adaptive_threshold(zAe, "otsu", zmin)
    res["within_event"]["ensemble"] = _score_metrics(mkAe, refA, zAe)
    masks["ensemble"], scores["ensemble"] = mkAe, zAe

    # Bootstrap CIs (F1) + ensemble calibration (in-sample A, transfer B)
    res["ci_f1"] = {"enhanced": V.bootstrap_ci(masks["enhanced"], refA, "f1", n=300, seed=1),
                    "ensemble": V.bootstrap_ci(mkAe, refA, "f1", n=300, seed=1)}
    mAtr, sAtr = ens.predict_musigma(XtrA[:8000])
    mBtr, sBtr = ens.predict_musigma(XtrB[:8000])
    calA = V.regression_calibration(mAtr, sAtr, ytrA[:8000])
    calB = V.regression_calibration(mBtr, sBtr, ytrB[:8000])
    res["calibration"] = {"in_sample": calA, "transfer": calB}

    # Cross-event transfer (train A -> test B)
    zBt = detect.z_scores(trained["enhanced"], XdetB, yobsB, shpB)
    mkBt, _ = detect.adaptive_threshold(zBt, "otsu", zmin)
    res["transfer"]["enhanced"] = _score_metrics(mkBt, refB, zBt)
    muBe, sdBe = ens.predict_musigma(XdetB)
    zBe = detect.z_from_prediction(muBe, sdBe, yobsB, shpB)
    mkBe, _ = detect.adaptive_threshold(zBe, "otsu", zmin)
    res["transfer"]["ensemble"] = _score_metrics(mkBe, refB, zBe)

    # Figures
    figures.map_panel({"Reference": refA, "CCD": ccdA, "Enhanced": masks["enhanced"], "Ensemble": mkAe},
                      os.path.join(outdir, "abl_maps_A.png"), "Within-event damage proxies (event A)")
    figures.metric_bars({k: res["within_event"][k] for k in ["CCD", "plain", "enhanced", "transformer", "ensemble"]},
                        os.path.join(outdir, "abl_bars.png"), keys=("f1", "iou", "auc"))
    roc_scores = {k: (scores[k], refA) for k in ["CCD", "plain", "enhanced", "transformer", "ensemble"]}
    figures.roc_panel(roc_scores, os.path.join(outdir, "abl_roc.png"))
    figures.pr_curve(roc_scores, os.path.join(outdir, "abl_pr.png"))
    figures.reliability_curve(calA, os.path.join(outdir, "abl_reliability.png"))
    figures.map_panel({"Reference (B)": refB, "Enhanced A→B": mkBt, "Ensemble A→B": mkBe},
                      os.path.join(outdir, "abl_transfer_B.png"), "Cross-event transfer (train A → test B)")
    zz = np.where(refA, scores["enhanced"], -np.inf)
    r, c = np.unravel_index(int(np.argmax(zz)), zz.shape)
    idx, mu, sd = detect.predict_pixel_series(trained["enhanced"], LA[:, r, c], w_in)
    figures.pixel_timeseries(A["stack"][:, r, c], idx, mu, sd, coA,
                             os.path.join(outdir, "abl_pixel.png"), coherence.inv_logit_sq)

    with open(os.path.join(outdir, "ablation.json"), "w") as f:
        json.dump(res, f, indent=2, default=float)

    if verbose:
        print("\n=== WITHIN-EVENT ABLATION (event A) — SYNTHETIC, not a real result ===")
        print(f"{'method':12} {'F1':>6} {'IoU':>6} {'kappa':>6} {'AUC':>6} {'PR-AUC':>7}")
        for k in ["CCD", "plain", "enhanced", "transformer", "ensemble"]:
            m = res["within_event"][k]
            print(f"{k:12} {m['f1']:6.3f} {m['iou']:6.3f} {m['kappa']:6.3f} {m['auc']:6.3f} {m['pr_auc']:7.3f}")
        ci = res["ci_f1"]
        print(f"\nF1 95% CI: enhanced [{ci['enhanced']['lo']:.3f},{ci['enhanced']['hi']:.3f}]  "
              f"ensemble [{ci['ensemble']['lo']:.3f},{ci['ensemble']['hi']:.3f}]")
        print(f"UQ calibration ECE: in-sample={calA['calibration_error']:.3f}  transfer={calB['calibration_error']:.3f}")
        print("\n=== CROSS-EVENT TRANSFER (train A → test B) ===")
        for k in ["enhanced", "ensemble"]:
            m = res["transfer"][k]
            print(f"{k:12} F1={m['f1']:.3f} IoU={m['iou']:.3f} AUC={m['auc']:.3f} PR-AUC={m['pr_auc']:.3f}")
        print(f"\noutputs -> {outdir}")
    return res


def run_transfer(cfg, source_A, source_B, ref_A=None, ref_B=None, outdir=None,
                 use_ensemble=True, n_ensemble=5, rain_A=None, rain_B=None,
                 max_train_windows=4_000_000, verbose=True):
    """REAL-DATA cross-event generalization: train on event A, test on event B, and vice-versa.
    Each source is a directory of *_corr.tif coherence rasters; refs are flood rasters (1=flooded).
    rain_A/rain_B (Phase 1C): per-epoch rain series (.npy/.csv or ndarray) — provide BOTH to
    run the rain-conditioned transfer (train/test channel counts must match). Each event's
    series is normalized with its OWN pre-event statistics."""
    outdir = outdir or os.path.join(ROOT, "outputs_transfer")
    os.makedirs(outdir, exist_ok=True)
    w_in = cfg.get("w_in", cfg["synthetic"]["w_in"])
    zmin = cfg["detect"]["z_min"]
    if (rain_A is None) != (rain_B is None):
        raise ValueError("rain-conditioned transfer needs BOTH rain_A and rain_B (or neither)")
    dA, dB = coherence.load_stack(source_A), coherence.load_stack(source_B)
    LA, LB = coherence.logit_sq(dA["stack"]), coherence.logit_sq(dB["stack"])
    covs = {"A": None, "B": None}
    if rain_A is not None:
        for key, d, rn in (("A", dA, rain_A), ("B", dB, rain_B)):
            arr = rn if isinstance(rn, np.ndarray) else \
                coherence.load_rain_series(rn, n_expected=d["stack"].shape[0])
            covs[key], _ = coherence.normalize_covariate(arr, d["co_index"])
    packs = {}
    for key, L_, d_, rf in (("A", LA, dA, ref_A), ("B", LB, dB, ref_B)):
        Xt_, yt_ = coherence.make_training_windows(L_, w_in, d_["co_index"], cov=covs[key])
        Xt_, yt_, _ = _cap_windows(Xt_, yt_, max_train_windows, cfg["seed"],
                                   tag=f"event {key} ", verbose=verbose)
        packs[key] = ((Xt_, yt_),
                      coherence.make_detect_windows(L_, w_in, d_["co_index"], cov=covs[key]),
                      _load_ref(rf, None))
    stacks = {"A": dA["stack"], "B": dB["stack"]}
    cos = {"A": dA["co_index"], "B": dB["co_index"]}
    res = {"synthetic": False, "rain_conditioned": rain_A is not None}
    for train_key, test_key in [("A", "B"), ("B", "A")]:
        (Xtr, ytr), _, _ = packs[train_key]
        _, (Xdet, yobs, shp), ref = packs[test_key]
        isz = Xtr.shape[2]
        if use_ensemble:
            ens = E.DeepEnsemble.train(lambda: M.build_model("enhanced", cfg, input_size=isz),
                                       Xtr, ytr, cfg, n_members=n_ensemble, base_seed=10)
            mu, sd = ens.predict_musigma(Xdet)
            z = detect.z_from_prediction(mu, sd, yobs, shp)
        else:
            mdl, _ = TR.train_model(M.build_model("enhanced", cfg, input_size=isz),
                                    Xtr, ytr, cfg, seed=0)
            z = detect.z_scores(mdl, Xdet, yobs, shp)
        mk, _ = detect.adaptive_threshold(z, "otsu", zmin)
        tag = f"{train_key}_to_{test_key}"
        res[tag] = _score_metrics(mk, ref, z) if ref is not None else None
        if ref is not None:
            bmean = AP.baseline_stats(stacks[test_key], cos[test_key])["mean"]
            res[f"envelope_{tag}"] = AP.envelope_curve(z, ref, bmean)
        np.savez_compressed(os.path.join(outdir, f"arrays_{tag}.npz"), z=z, mask=mk,
                            ref=(ref if ref is not None else np.zeros_like(mk)),
                            base_mean=AP.baseline_stats(stacks[test_key], cos[test_key])["mean"])
        panel = {"Reference": ref, f"Damage proxy ({tag})": mk} if ref is not None else {tag: mk}
        figures.map_panel(panel, os.path.join(outdir, f"transfer_{tag}.png"),
                          f"Cross-event transfer: {tag}", synthetic=False)
        if verbose and res[tag]:
            m = res[tag]
            print(f"[transfer] {tag}: F1={m['f1']:.3f} IoU={m['iou']:.3f} AUC={m['auc']:.3f} PR-AUC={m['pr_auc']:.3f}")
    with open(os.path.join(outdir, "transfer.json"), "w") as f:
        json.dump(res, f, indent=2, default=float)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["synthetic", "rainsynth", "real", "ablation", "transfer"],
                    default="synthetic")
    ap.add_argument("--source", default=None, help="dir of *_corr.tif (event A / real mode)")
    ap.add_argument("--source2", default=None, help="dir of *_corr.tif (event B / transfer mode)")
    ap.add_argument("--ref", default=None, help="reference flood raster (event A)")
    ap.add_argument("--ref2", default=None, help="reference flood raster (event B)")
    ap.add_argument("--rain", default=None, help="per-epoch rain series .npy/.csv (event A / real mode)")
    ap.add_argument("--rain2", default=None, help="per-epoch rain series .npy/.csv (event B, transfer)")
    ap.add_argument("--seeds", type=int, default=1, help=">1: report across-seed AUC/F1 ranges (real mode)")
    ap.add_argument("--max-train-windows", type=int, default=4_000_000,
                    help="uniform training-window cap (seeded subsample); 0 disables")
    ap.add_argument("--config", default=os.path.join(ROOT, "config.yaml"))
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--epochs", type=int, default=None, help="override training epochs")
    ap.add_argument("--ensemble", type=int, default=3, help="ensemble members")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    if args.epochs:
        cfg["train"]["epochs"] = args.epochs
    if args.mode == "ablation":
        run_ablation(cfg, outdir=args.outdir, n_ensemble=args.ensemble)
    cap = args.max_train_windows if args.max_train_windows > 0 else None
    if args.mode == "transfer":
        run_transfer(cfg, args.source, args.source2, ref_A=args.ref, ref_B=args.ref2,
                     outdir=args.outdir, n_ensemble=args.ensemble,
                     rain_A=args.rain, rain_B=args.rain2, max_train_windows=cap)
    elif args.mode != "ablation":
        run(cfg, source=args.source, mode=args.mode, outdir=args.outdir, ref=args.ref,
            rain=args.rain, seeds=args.seeds, max_train_windows=cap)


if __name__ == "__main__":
    main()
