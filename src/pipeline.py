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


# ----------------------------------------------------------------------------------------
# R1-revision contract helpers (2026-11-22). Every helper is inert unless its flag is set;
# with all flags at their defaults the code paths below are exactly the published ones.
# ----------------------------------------------------------------------------------------
RAIN_CONTROLS = ("none", "shuffle", "constant", "coevent_mean")


def parse_seed_list(text):
    """'42,100,101' -> [42, 100, 101]. Rejects empty lists, non-integers and duplicates."""
    if text is None:
        return None
    parts = [p.strip() for p in str(text).split(",") if p.strip() != ""]
    if not parts:
        raise ValueError("--seed-list is empty")
    try:
        out = [int(p) for p in parts]
    except ValueError:
        raise ValueError(f"--seed-list must be a comma list of integers, got {text!r}")
    if len(set(out)) != len(out):
        raise ValueError(f"--seed-list has duplicate seeds: {out}")
    return out


def parse_train_epochs(text):
    """'START:END' -> (START, END) ints (both required, END exclusive). See run() docstring."""
    if text is None:
        return None
    try:
        a, b = str(text).split(":")
        return int(a), int(b)
    except ValueError:
        raise ValueError(f"--train-epochs must be START:END with integers, got {text!r}")


def validate_train_epochs(train_epochs, co_index, w_in):
    """Fail loudly on a bad block. Convention: pair-stack indices are 0-based, the
    co-event pair is index co_index, so the preceding pairs are 0..co_index-1. The block
    is START <= t < END (END exclusive); targets t must satisfy w_in <= t-START, i.e. the
    block must hold at least w_in inputs plus one target (END-START >= w_in+1)."""
    start, end = train_epochs
    if start < 0:
        raise ValueError(f"--train-epochs START={start} < 0")
    if end > co_index:
        raise ValueError(f"--train-epochs END={end} > co_index={co_index}: the block must "
                         f"lie inside the preceding pairs 0..{co_index - 1} (END exclusive, "
                         f"so END <= {co_index})")
    if end <= start:
        raise ValueError(f"--train-epochs needs START < END, got {start}:{end}")
    if end - start < w_in + 1:
        raise ValueError(f"--train-epochs block {start}:{end} holds {end - start} pairs; "
                         f"need at least w_in+1 = {w_in + 1} for one training window")
    return start, end


def make_block_training_windows(logit_stack, w_in, co_index, train_epochs, cov=None):
    """Training windows restricted to the contiguous block START <= t < END of the pair
    stack: every input pair and the target pair lie inside the block (input window k..k+w_in-1,
    target k+w_in, with START <= k and k+w_in < END). Window order matches
    coherence.make_training_windows, so START=0, END=co_index reproduces the full set
    exactly. cov must already be standardised on the FULL pre-event series (as in the
    default path); it is sliced to the block here."""
    start, end = validate_train_epochs(train_epochs, co_index, w_in)
    sub = logit_stack[start:end]
    sub_cov = None
    if cov is not None:
        cov = np.asarray(cov)
        sub_cov = cov[start:end]
    return coherence.make_training_windows(sub, w_in, end - start, cov=sub_cov)


def apply_rain_control(series, control="none", perm_seed=0, co_index=None):
    """Controls on the RAW per-pair rain series (before standardisation). Returns a new
    float64 array; the input is never modified. control='none' returns the input values
    unchanged.
      shuffle      permute the whole series (co-event value included) with
                   numpy.random.default_rng(perm_seed).permutation
      constant     every pair, co-event included, set to the mean of the whole series
      coevent_mean series kept; the co-event value (index co_index, default the last)
                   replaced by the mean of the training values (indices < co_index)."""
    if control not in RAIN_CONTROLS:
        raise ValueError(f"--rain-control must be one of {RAIN_CONTROLS}, got {control!r}")
    arr = np.asarray(series, dtype=np.float64)
    if control == "none":
        return arr
    if arr.ndim != 1:
        raise ValueError(f"--rain-control {control} needs a per-pair series [T]; got shape {arr.shape}")
    if control == "shuffle":
        return arr[np.random.default_rng(int(perm_seed)).permutation(arr.shape[0])].copy()
    if control == "constant":
        return np.full_like(arr, float(np.nanmean(arr)))
    co = arr.shape[0] - 1 if co_index is None else int(co_index)
    if not 1 <= co < arr.shape[0]:
        raise ValueError(f"co_index {co} outside the series of length {arr.shape[0]}")
    out = arr.copy()
    out[co] = float(np.nanmean(arr[:co]))
    return out


def resolve_rain_kind(path, kind="tail3"):
    """--rain-kind convenience. 'tail3' returns the path untouched (default). 'total' maps
    '<name>_tail3.csv' to '<name>_total.csv' in the same directory; raises if the path does
    not contain '_tail3' or the mapped file does not exist."""
    if path is None or kind == "tail3":
        return path
    if kind != "total":
        raise ValueError(f"--rain-kind must be tail3 or total, got {kind!r}")
    base, name = os.path.split(path)
    if "_tail3" not in name:
        raise ValueError(f"--rain-kind total needs a '*_tail3.*' path to map from; got {path!r}")
    new = os.path.join(base, name.replace("_tail3", "_total"))
    if not os.path.isfile(new):
        raise FileNotFoundError(f"--rain-kind total: {new} does not exist")
    return new


def _prepare_rain(rain, n_expected, control, perm_seed, co_index, outdir, event, verbose):
    """Load the per-pair series, apply the control, log it and save the series actually used
    (only when a control is active, so default runs write no extra file)."""
    arr = rain if isinstance(rain, np.ndarray) else \
        coherence.load_rain_series(rain, n_expected=n_expected)
    if control == "none":
        return arr
    raw = np.asarray(arr, dtype=np.float64)
    used = apply_rain_control(raw, control, perm_seed, co_index)
    if verbose:
        print(f"[pipeline] rain-control={control} perm_seed={perm_seed} event={event}: "
              f"raw mean={np.nanmean(raw):.4f} used mean={np.nanmean(used):.4f}; "
              f"co-event raw={raw[co_index]:.4f} used={used[co_index]:.4f}")
    if used.ndim == 1:
        path = os.path.join(outdir, f"rain_used_{event}.csv")
        with open(path, "w") as f:
            f.write("pair_index,rain_used,rain_raw\n")
            for i, (u, r) in enumerate(zip(used, raw)):
                f.write(f"{i},{float(u)!r},{float(r)!r}\n")
    return used


class _preserve_torch_rng:
    """Restore torch's global RNG state on exit, so the extra per-seed trainings of the R1
    options cannot change the initial weights of any later default-path model (initial
    weights are drawn from the global state before train_model seeds torch)."""
    def __enter__(self):
        import torch
        self._cpu = torch.get_rng_state()
        self._cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        return self

    def __exit__(self, *exc):
        import torch
        torch.set_rng_state(self._cpu)
        if self._cuda is not None:
            torch.cuda.set_rng_state_all(self._cuda)
        return False


def _model_musigma(model, X):
    """Forecast mean and standard deviation per row of X exactly as detect.z_scores forms
    them (same batching, same 1e-6 sigma floor), so z = (mu - y_obs) / sd reproduces it."""
    import torch
    device = next(model.parameters()).device
    model.eval()
    Xt = torch.tensor(X, dtype=torch.float32, device=device)
    mus, lvs = [], []
    with torch.no_grad():
        for _b in range(0, Xt.shape[0], 8192):
            _m, _l = model(Xt[_b:_b + 8192]); mus.append(_m.cpu().numpy()); lvs.append(_l.cpu().numpy())
    mu = np.concatenate(mus)
    sd = np.maximum(np.exp(0.5 * np.concatenate(lvs)), 1e-6)
    return mu, sd


def _slug(path):
    base = os.path.basename(os.path.normpath(str(path))) if path else "event"
    return "".join(ch if (ch.isalnum() or ch in "-_.") else "_" for ch in base) or "event"


def run(cfg, source=None, mode="synthetic", outdir=None, ref=None, rain=None,
        seeds=1, max_train_windows=4_000_000, verbose=True,
        seed_list=None, rain_control="none", rain_perm_seed=0, train_epochs=None,
        dump_musigma=False):
    """Single-event pipeline. rain (Phase 1C): per-epoch rain series — a .npy/.csv path
    or an ndarray [T] / [T,H,W] — enables the rain-conditioned forecaster ('RainGRU')
    alongside the unconditioned models (the C1 ablation). seeds>1 adds across-seed
    AUC/F1 ranges for the threshold-sensitive metrics. max_train_windows: uniform cap
    (seeded subsample) applied to every event; None disables.

    R1-revision options (all default off; defaults reproduce the published run exactly):
      seed_list       list of TRAINING seeds. Each model (PlainGRU, EnhancedGRU, RainGRU if rain
                      given) is trained once per seed; the window-cap subsample seed stays
                      cfg["seed"]. Writes seeds.json and arrays_seed{S}.npz. The default run
                      already trains with torch seed cfg["seed"] (train_model(seed=None)), so
                      seed 42 reproduces it and its models are reused, not retrained.
      rain_control    'none'|'shuffle'|'constant'|'coevent_mean' applied to the raw per-pair
                      series before standardisation (see apply_rain_control); the series used
                      is saved to rain_used_<event>.csv. Needs a [T] series.
      rain_perm_seed  numpy default_rng seed of the shuffle control.
      train_epochs    (START, END): training targets restricted to the pair-stack indices
                      START <= t < END (0-based, END exclusive; the co-event pair has index
                      co_index, so END <= co_index). Training windows are those whose inputs
                      AND target all lie in [START, END); the detection window stays the last
                      w_in pairs before the co-event. Example, co_index=36, w_in=8:
                      --train-epochs 16:36 trains on pairs 16..35 (20 preceding pairs).
                      Applies to every trained model, the C1 rain arm and seeds.
      dump_musigma    save per-pixel forecast mean and std per model (z = (mu - y_obs)/sd) to
                      musigma.npz (and musigma_seed{S}.npz with seed_list)."""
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
    if train_epochs is not None:
        train_epochs = validate_train_epochs(train_epochs, co, w_in)
        Xtr, ytr = make_block_training_windows(logit_stack, w_in, co, train_epochs)
        if verbose:
            print(f"[pipeline] train-epochs {train_epochs[0]}:{train_epochs[1]} "
                  f"(targets t in [{train_epochs[0] + w_in}, {train_epochs[1] - 1}], co_index={co})")
    else:
        Xtr, ytr = coherence.make_training_windows(logit_stack, w_in, co)
    Xdet, yobs, shp = coherence.make_detect_windows(logit_stack, w_in, co)

    # Optional exogenous rain forcing, standardized on PRE-event epochs only (no leakage).
    rain_norm = None
    Xtr_r = Xdet_r = yobs_r = None
    if rain is not None:
        rain_arr = _prepare_rain(rain, stack.shape[0], rain_control, rain_perm_seed, co,
                                 outdir, _slug(source), verbose)
        rain_norm, _rs = coherence.normalize_covariate(rain_arr, co)
        if train_epochs is not None:
            Xtr_r, _ = make_block_training_windows(logit_stack, w_in, co, train_epochs,
                                                   cov=rain_norm)
        else:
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

    # R1 multi-seed / mu-sigma block (only with seed_list or dump_musigma).
    if seed_list is not None or dump_musigma:
        with _preserve_torch_rng():
            _r1_extras(cfg, outdir, seed_list, dump_musigma, shp, ref_mask, loss,
                       Xtr, ytr, Xdet, yobs, Xtr_r, Xdet_r, yobs_r, rain_norm is not None,
                       {"plain": plain, "enh": enh, "cond": cond if rain_norm is not None else None},
                       {"plain": zp, "enh": ze, "cond": zr}, verbose)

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


def _r1_extras(cfg, outdir, seed_list, dump_musigma, shp, ref_mask, ccd_loss,
               Xtr, ytr, Xdet, yobs, Xtr_r, Xdet_r, yobs_r, has_rain, default_models,
               default_z, verbose):
    """seeds.json / arrays_seed{S}.npz / musigma*.npz for run(). Reuses the default models
    for seed == cfg['seed'] (identical training call, so identical weights)."""
    arms = [("PlainGRU", "plain", "plain", Xtr, Xdet, yobs),
            ("EnhancedGRU", "enh", "enhanced", Xtr, Xdet, yobs)]
    if has_rain:
        arms.append(("RainGRU", "cond", "enhanced", Xtr_r, Xdet_r, yobs_r))
    ys = {"plain": yobs, **({"rain": yobs_r} if has_rain else {})}

    def _dump(path, models):
        d = {}
        for nm, mdl, Xd in models:
            mu, sd = _model_musigma(mdl, Xd)
            d[f"mu_{nm}"] = mu.reshape(shp).astype(np.float32)
            d[f"sd_{nm}"] = sd.reshape(shp).astype(np.float32)
        for nm, y in ys.items():
            d[f"y_obs_{nm}"] = np.asarray(y, dtype=np.float32).reshape(shp)
        np.savez_compressed(path, **d)

    if dump_musigma:
        _dump(os.path.join(outdir, "musigma.npz"),
              [(a[0], default_models[a[1]], a[4]) for a in arms])
    if seed_list is None:
        return
    base = cfg["seed"]
    out = {"seed_list": list(seed_list), "config_seed": base,
           "note": "training seed varies; window-cap subsample seed fixed at config_seed",
           "ccd": None, "models": {a[0]: {} for a in arms}}
    if ref_mask is not None:
        out["ccd"] = {"auc": float(V.auc_score(ccd_loss, ref_mask)),
                      "pr_auc": float(V.pr_auc(ccd_loss, ref_mask))}
    for s_ in seed_list:
        zs, mdls = {}, []
        for name, key, kind, Xt_, Xd_, yo_ in arms:
            if s_ == base:
                mdl, z_ = default_models[key], default_z[key]
            else:
                # train_model seeds torch only AFTER the model is built, so the initial weights
                # would depend on the global RNG state (call history). Seed first so that the
                # seed fully determines init and data order, independent of the order of seeds.
                import torch
                torch.manual_seed(s_)
                mdl, _ = TR.train_model(M.build_model(kind, cfg, input_size=Xt_.shape[2]),
                                        Xt_, ytr, cfg, seed=s_, verbose=False)
                z_ = detect.z_scores(mdl, Xd_, yo_, shp)
            zs[name] = z_
            mdls.append((name, mdl, Xd_))
            out["models"][name][str(s_)] = (
                {"auc": float(V.auc_score(z_, ref_mask)), "pr_auc": float(V.pr_auc(z_, ref_mask))}
                if ref_mask is not None else {"auc": None, "pr_auc": None})
            if verbose:
                m = out["models"][name][str(s_)]
                print(f"[seed-list] seed={s_} {name}: AUC={m['auc']} PR-AUC={m['pr_auc']}")
        arr = {f"z_{n}": z.astype(np.float32) for n, z in zs.items()}
        arr["ref"] = (ref_mask.astype(bool) if ref_mask is not None
                      else np.zeros(shp, dtype=bool))
        np.savez_compressed(os.path.join(outdir, f"arrays_seed{s_}.npz"), **arr)
        if dump_musigma:
            _dump(os.path.join(outdir, f"musigma_seed{s_}.npz"), mdls)
    with open(os.path.join(outdir, "seeds.json"), "w") as f:
        json.dump(out, f, indent=2, default=float)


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
                 max_train_windows=4_000_000, verbose=True,
                 seed_list=None, rain_control="none", rain_perm_seed=0, dump_musigma=False,
                 source_A_name=None, source_B_name=None):
    """REAL-DATA cross-event generalization: train on event A, test on event B, and vice-versa.
    Each source is a directory of *_corr.tif coherence rasters; refs are flood rasters (1=flooded).
    rain_A/rain_B (Phase 1C): per-epoch rain series (.npy/.csv or ndarray) — provide BOTH to
    run the rain-conditioned transfer (train/test channel counts must match). Each event's
    series is normalized with its OWN pre-event statistics.

    R1-revision options (default off; defaults reproduce the published run exactly):
      seed_list       list of ensemble BASE seeds (published: 10, members use base+0..base+n-1).
                      For each direction and base seed the ensemble is trained (the published
                      base seed 10 reuses the default ensemble) and scored; writes
                      transfer_seeds.json and arrays_{tag}_seed{S}.npz (z, mask, ref, base_mean).
      rain_control    'none'|'shuffle'|'constant'|'coevent_mean', applied to the raw series of
                      EACH event before standardisation (each event: a fresh
                      numpy default_rng(rain_perm_seed)); series used -> rain_used_<event>.csv.
      dump_musigma    ensemble mean/sd per pixel -> musigma_{tag}.npz (+ _seed{S} files).
    --train-epochs is not supported in transfer mode (E4 is within-event)."""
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
        _names = {"A": source_A_name or _slug(source_A), "B": source_B_name or _slug(source_B)}
        if _names["A"] == _names["B"]:
            _names = {"A": _names["A"] + "_A", "B": _names["B"] + "_B"}
        for key, d, rn in (("A", dA, rain_A), ("B", dB, rain_B)):
            arr = _prepare_rain(rn, d["stack"].shape[0], rain_control, rain_perm_seed,
                                d["co_index"], outdir, _names[key], verbose)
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
    seed_res = {"base_seeds": list(seed_list), "published_base_seed": 10,
                "n_ensemble": n_ensemble, "use_ensemble": use_ensemble,
                "rain_control": rain_control, "rain_perm_seed": rain_perm_seed,
                "cases": {}} if seed_list is not None else None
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
        if dump_musigma or seed_res is not None:
            with _preserve_torch_rng():
                _transfer_extras(cfg, outdir, tag, seed_res, seed_list, dump_musigma,
                                 use_ensemble, n_ensemble, isz, Xtr, ytr, Xdet, yobs, shp, ref,
                                 zmin, stacks[test_key], cos[test_key],
                                 (mu, sd) if use_ensemble else None, verbose)
        panel = {"Reference": ref, f"Damage proxy ({tag})": mk} if ref is not None else {tag: mk}
        figures.map_panel(panel, os.path.join(outdir, f"transfer_{tag}.png"),
                          f"Cross-event transfer: {tag}", synthetic=False)
        if verbose and res[tag]:
            m = res[tag]
            print(f"[transfer] {tag}: F1={m['f1']:.3f} IoU={m['iou']:.3f} AUC={m['auc']:.3f} PR-AUC={m['pr_auc']:.3f}")
    with open(os.path.join(outdir, "transfer.json"), "w") as f:
        json.dump(res, f, indent=2, default=float)
    if seed_res is not None:
        with open(os.path.join(outdir, "transfer_seeds.json"), "w") as f:
            json.dump(seed_res, f, indent=2, default=float)
    return res


def _transfer_extras(cfg, outdir, tag, seed_res, seed_list, dump_musigma, use_ensemble, n_ens,
                     isz, Xtr, ytr, Xdet, yobs, shp, ref, zmin, stack_test, co_test,
                     default_musd, verbose):
    """Per-base-seed ensembles for one transfer direction. Base seed 10 (published) reuses the
    default ensemble's mu/sd; every other seed trains a fresh ensemble."""
    def _save_musigma(path, mu, sd):
        np.savez_compressed(path, mu=np.asarray(mu, dtype=np.float32).reshape(shp),
                            sd=np.asarray(sd, dtype=np.float32).reshape(shp),
                            y_obs=np.asarray(yobs, dtype=np.float32).reshape(shp))
    if dump_musigma and use_ensemble:
        _save_musigma(os.path.join(outdir, f"musigma_{tag}.npz"), *default_musd)
    if seed_res is None:
        return
    bmean = AP.baseline_stats(stack_test, co_test)["mean"]
    case = {}
    for bs in seed_list:
        if use_ensemble:
            if bs == 10:
                mu_s, sd_s = default_musd
            else:
                import torch
                torch.manual_seed(bs)   # initial weights are built before train_model seeds torch
                ens = E.DeepEnsemble.train(lambda: M.build_model("enhanced", cfg, input_size=isz),
                                           Xtr, ytr, cfg, n_members=n_ens, base_seed=bs)
                mu_s, sd_s = ens.predict_musigma(Xdet)
            z = detect.z_from_prediction(mu_s, sd_s, yobs, shp)
        else:
            import torch
            torch.manual_seed(bs)
            mdl, _ = TR.train_model(M.build_model("enhanced", cfg, input_size=isz),
                                    Xtr, ytr, cfg, seed=bs)
            z = detect.z_scores(mdl, Xdet, yobs, shp)
            mu_s = sd_s = None
        mk, _ = detect.adaptive_threshold(z, "otsu", zmin)
        case[str(bs)] = _score_metrics(mk, ref, z) if ref is not None else None
        np.savez_compressed(os.path.join(outdir, f"arrays_{tag}_seed{bs}.npz"), z=z, mask=mk,
                            ref=(ref if ref is not None else np.zeros_like(mk)), base_mean=bmean)
        if dump_musigma and mu_s is not None:
            _save_musigma(os.path.join(outdir, f"musigma_{tag}_seed{bs}.npz"), mu_s, sd_s)
        if verbose and case[str(bs)]:
            m = case[str(bs)]
            print(f"[transfer-seeds] {tag} base_seed={bs}: AUC={m['auc']:.3f} PR-AUC={m['pr_auc']:.3f}")
    seed_res["cases"][tag] = case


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
    # R1-revision flags (all default off; see run() / run_transfer() docstrings)
    ap.add_argument("--seed-list", default=None,
                    help='comma list of training seeds, e.g. "42,100,101" (real mode: per-model '
                         'training seeds; transfer mode: ensemble base seeds, published 10)')
    ap.add_argument("--rain-control", choices=list(RAIN_CONTROLS), default="none",
                    help="control on the raw per-pair rain series of each event")
    ap.add_argument("--rain-perm-seed", type=int, default=0,
                    help="numpy default_rng seed of the shuffle control")
    ap.add_argument("--train-epochs", default=None, metavar="START:END",
                    help="restrict training targets to pair indices START<=t<END (0-based, END "
                         "exclusive, END<=co_index); real/synthetic modes only")
    ap.add_argument("--rain-kind", choices=["tail3", "total"], default="tail3",
                    help="'total' maps a *_tail3.csv rain path to *_total.csv (error if missing)")
    ap.add_argument("--dump-musigma", action="store_true",
                    help="save per-pixel forecast mean/sd per model to musigma*.npz")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    if args.epochs:
        cfg["train"]["epochs"] = args.epochs
    seed_list = parse_seed_list(args.seed_list)
    train_epochs = parse_train_epochs(args.train_epochs)
    args.rain = resolve_rain_kind(args.rain, args.rain_kind)
    args.rain2 = resolve_rain_kind(args.rain2, args.rain_kind)
    if args.mode in ("transfer", "ablation") and train_epochs is not None:
        raise SystemExit("--train-epochs is supported in real/synthetic modes only")
    if args.rain_control != "none" and args.rain is None and args.mode != "rainsynth":
        raise SystemExit("--rain-control needs a rain series (--rain)")
    if args.mode == "ablation":
        run_ablation(cfg, outdir=args.outdir, n_ensemble=args.ensemble)
    cap = args.max_train_windows if args.max_train_windows > 0 else None
    if args.mode == "transfer":
        run_transfer(cfg, args.source, args.source2, ref_A=args.ref, ref_B=args.ref2,
                     outdir=args.outdir, n_ensemble=args.ensemble,
                     rain_A=args.rain, rain_B=args.rain2, max_train_windows=cap,
                     seed_list=seed_list, rain_control=args.rain_control,
                     rain_perm_seed=args.rain_perm_seed, dump_musigma=args.dump_musigma)
    elif args.mode != "ablation":
        run(cfg, source=args.source, mode=args.mode, outdir=args.outdir, ref=args.ref,
            rain=args.rain, seeds=args.seeds, max_train_windows=cap,
            seed_list=seed_list, rain_control=args.rain_control,
            rain_perm_seed=args.rain_perm_seed, train_epochs=train_epochs,
            dump_musigma=args.dump_musigma)


if __name__ == "__main__":
    main()
