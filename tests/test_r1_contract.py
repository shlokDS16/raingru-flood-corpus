"""R1-revision code-contract tests (CPU, fast). Run: python -m pytest tests/test_r1_contract.py -q

Target module: pipeline (default) or the module named in env R1_PIPELINE (e.g. pipeline_r1dev
during development). The old-vs-new regression compares the target with
pipeline_pre_r1.py (the pre-revision copy, kept in src/) on a tiny synthetic run.
"""
import importlib
import importlib.util
import inspect
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # CPU only (an empty value breaks torch.cuda.is_available)

import numpy as np
import pytest
import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)

P = importlib.import_module(os.environ.get("R1_PIPELINE", "pipeline"))
import coherence  # noqa: E402

BACKUP = os.path.join(SRC, "pipeline_pre_r1.py")


def _cfg(epochs=1, T=14, H=8, W=8):
    cfg = yaml.safe_load(open(os.path.join(ROOT, "config.yaml")))
    cfg["train"]["epochs"] = epochs
    cfg["train"]["batch_size"] = 256
    cfg["model"]["hidden"] = 8
    cfg["model"]["layers"] = 1
    cfg["synthetic"].update(T=T, H=H, W=W)
    return cfg


# ---------------------------------------------------------------- rain controls
SERIES = np.array([1.0, 4.0, 2.0, 8.0, 3.0, 5.0, 7.0, 2.5, 6.0, 9.0, 0.5])   # last = co-event


def test_control_none_returns_input_unchanged():
    out = P.apply_rain_control(SERIES, "none")
    assert np.array_equal(out, SERIES)


def test_control_shuffle_is_permutation_and_reproducible():
    a = P.apply_rain_control(SERIES, "shuffle", perm_seed=3)
    b = P.apply_rain_control(SERIES, "shuffle", perm_seed=3)
    c = P.apply_rain_control(SERIES, "shuffle", perm_seed=4)
    assert np.array_equal(np.sort(a), np.sort(SERIES))        # a permutation of the whole series
    assert np.array_equal(a, b)                                # reproducible with the perm seed
    assert not np.array_equal(a, SERIES)
    assert not np.array_equal(a, c)                            # a different seed gives another order
    assert np.array_equal(a, SERIES[np.random.default_rng(3).permutation(len(SERIES))])


def test_control_shuffle_includes_coevent_value_in_permutation():
    # over many seeds the co-event slot must receive values other than its own
    last = {float(P.apply_rain_control(SERIES, "shuffle", perm_seed=s)[-1]) for s in range(30)}
    assert len(last) > 1


def test_control_constant_equals_mean_everywhere():
    out = P.apply_rain_control(SERIES, "constant")
    assert out.shape == SERIES.shape
    assert np.allclose(out, SERIES.mean())


def test_control_coevent_mean_changes_only_last_value():
    out = P.apply_rain_control(SERIES, "coevent_mean")
    assert np.array_equal(out[:-1], SERIES[:-1])
    assert out[-1] == pytest.approx(SERIES[:-1].mean())
    out2 = P.apply_rain_control(SERIES, "coevent_mean", co_index=len(SERIES) - 1)
    assert np.array_equal(out, out2)


def test_control_does_not_mutate_input_and_rejects_unknown():
    before = SERIES.copy()
    for c in ("shuffle", "constant", "coevent_mean"):
        P.apply_rain_control(SERIES, c)
    assert np.array_equal(SERIES, before)
    with pytest.raises(ValueError):
        P.apply_rain_control(SERIES, "bogus")


def test_prepare_rain_saves_series_used(tmp_path):
    out = P._prepare_rain(SERIES, len(SERIES), "constant", 0, len(SERIES) - 1,
                          str(tmp_path), "evt", verbose=False)
    assert np.allclose(out, SERIES.mean())
    rows = open(tmp_path / "rain_used_evt.csv").read().strip().splitlines()
    assert rows[0].startswith("pair_index") and len(rows) == len(SERIES) + 1
    # control none: no file, input passed through
    P._prepare_rain(SERIES, len(SERIES), "none", 0, len(SERIES) - 1, str(tmp_path), "evt2", False)
    assert not (tmp_path / "rain_used_evt2.csv").exists()


# ---------------------------------------------------------------- rain kind
def test_rain_kind_mapping(tmp_path):
    t3 = tmp_path / "rain_event1_tail3.csv"
    tot = tmp_path / "rain_event1_total.csv"
    t3.write_text("a,1\n");
    assert P.resolve_rain_kind(str(t3), "tail3") == str(t3)
    assert P.resolve_rain_kind(None, "total") is None
    with pytest.raises(FileNotFoundError):
        P.resolve_rain_kind(str(t3), "total")
    tot.write_text("a,2\n")
    assert P.resolve_rain_kind(str(t3), "total") == str(tot)
    with pytest.raises(ValueError):
        P.resolve_rain_kind(str(tmp_path / "other.csv"), "total")


# ---------------------------------------------------------------- train-epochs
def _toy(T=14, H=3, W=2):
    stack = np.random.default_rng(0).normal(size=(T, H, W)).astype(np.float32)
    return stack


def test_train_epochs_window_count_and_content():
    w_in, co = 3, 13
    L = _toy(T=14)                                   # co-event index 13, preceding pairs 0..12
    P_ = L.shape[1] * L.shape[2]
    full_X, full_y = coherence.make_training_windows(L, w_in, co)
    assert full_X.shape[0] == (co - w_in) * P_
    # START 0, END co reproduces the full set exactly
    X0, y0 = P.make_block_training_windows(L, w_in, co, (0, co))
    assert np.array_equal(X0, full_X) and np.array_equal(y0, full_y)
    # block 4:11 -> targets t in [7, 10] -> 4 windows per pixel
    X, y = P.make_block_training_windows(L, w_in, co, (4, 11))
    assert X.shape == ((11 - 4 - w_in) * P_, w_in, 1)
    flat = L.reshape(14, -1).T
    assert np.array_equal(X[0, :, 0], flat[0, 4:7]) and y[0] == flat[0, 7]
    assert y[-1] == flat[-1, 10]                     # last target is index END-1
    # minimal block: exactly one window per pixel
    X1, _ = P.make_block_training_windows(L, w_in, co, (5, 5 + w_in + 1))
    assert X1.shape[0] == P_


def test_train_epochs_covariate_is_aligned_and_sliced():
    w_in, co = 3, 13
    L = _toy(T=14)
    cov = np.arange(14, dtype=float)
    X, _ = P.make_block_training_windows(L, w_in, co, (4, 11), cov=cov)
    assert X.shape[2] == 2
    # target-aligned: channel at window position j is cov[k+j+1]; first window k=4 -> 5,6,7
    assert np.array_equal(X[0, :, 1], np.array([5, 6, 7], dtype=np.float32))


@pytest.mark.parametrize("bad", [(-1, 10), (3, 14), (5, 5), (8, 4), (4, 7)])
def test_train_epochs_rejects_bad_bounds(bad):
    with pytest.raises(ValueError):
        P.validate_train_epochs(bad, co_index=13, w_in=3)


def test_train_epochs_parse():
    assert P.parse_train_epochs("16:36") == (16, 36)
    assert P.parse_train_epochs(None) is None
    for t in ("16", "a:b", "1:2:3"):
        with pytest.raises(ValueError):
            P.parse_train_epochs(t)


def test_seed_list_parse():
    assert P.parse_seed_list("42,100, 101") == [42, 100, 101]
    assert P.parse_seed_list(None) is None
    for t in ("", "a,b", "1,1"):
        with pytest.raises(ValueError):
            P.parse_seed_list(t)


# ---------------------------------------------------------------- argparse defaults
def _parse_via_main(monkeypatch, argv):
    seen = {}
    monkeypatch.setattr(P, "run", lambda cfg, **kw: seen.update(kind="run", **kw))
    monkeypatch.setattr(P, "run_transfer", lambda cfg, a, b, **kw: seen.update(kind="transfer", **kw))
    monkeypatch.setattr(sys, "argv", ["pipeline.py"] + argv)
    P.main()
    return seen


def test_argparse_defaults_equal_old_defaults(monkeypatch):
    s = _parse_via_main(monkeypatch, ["--mode", "real", "--source", "x"])
    assert s["kind"] == "run"
    assert s["seeds"] == 1 and s["max_train_windows"] == 4_000_000
    assert s["mode"] == "real" and s["rain"] is None and s["ref"] is None and s["outdir"] is None
    assert s["seed_list"] is None and s["rain_control"] == "none" and s["rain_perm_seed"] == 0
    assert s["train_epochs"] is None and s["dump_musigma"] is False
    t = _parse_via_main(monkeypatch, ["--mode", "transfer", "--source", "a", "--source2", "b"])
    assert t["kind"] == "transfer"
    assert t["n_ensemble"] == 3 and t["max_train_windows"] == 4_000_000
    assert t["rain_A"] is None and t["rain_B"] is None
    assert t["seed_list"] is None and t["rain_control"] == "none" and t["dump_musigma"] is False


def test_argparse_new_flags_are_passed(monkeypatch):
    s = _parse_via_main(monkeypatch, ["--mode", "real", "--source", "x", "--rain", "r.csv",
                                      "--seed-list", "42,7", "--rain-control", "shuffle",
                                      "--rain-perm-seed", "5", "--train-epochs", "2:12",
                                      "--dump-musigma"])
    assert s["seed_list"] == [42, 7] and s["rain_control"] == "shuffle"
    assert s["rain_perm_seed"] == 5 and s["train_epochs"] == (2, 12) and s["dump_musigma"] is True


def test_train_epochs_rejected_in_transfer(monkeypatch):
    with pytest.raises(SystemExit):
        _parse_via_main(monkeypatch, ["--mode", "transfer", "--source", "a", "--source2", "b",
                                      "--train-epochs", "0:10"])


def test_old_signature_parameters_unchanged():
    old = _load_backup()
    for fn in ("run", "run_transfer"):
        po = inspect.signature(getattr(old, fn)).parameters
        pn = inspect.signature(getattr(P, fn)).parameters
        for name, p in po.items():                       # old parameters keep their position and default
            assert name in pn and pn[name].default == p.default
        assert list(pn)[:len(po)] == list(po)


# ---------------------------------------------------------------- old vs new regression
def _load_backup():
    if not os.path.exists(BACKUP):
        pytest.skip("backup pipeline not present")
    spec = importlib.util.spec_from_file_location("pipeline_pre_r1", BACKUP)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_defaults_identical_to_original_on_tiny_synthetic(tmp_path):
    import importlib.util  # noqa: F401
    old = _load_backup()
    cfg = _cfg()
    torch.manual_seed(123)
    r_old = old.run(cfg, mode="synthetic", outdir=str(tmp_path / "old"), verbose=False)
    torch.manual_seed(123)
    r_new = P.run(cfg, mode="synthetic", outdir=str(tmp_path / "new"), verbose=False)
    strip = lambda r: {k: v for k, v in r.items() if k != "figures"}   # figures hold the outdir path
    assert json.dumps(strip(r_old), default=float, sort_keys=True) ==         json.dumps(strip(r_new), default=float, sort_keys=True)
    assert [os.path.basename(f) for f in r_old["figures"]] == [os.path.basename(f) for f in r_new["figures"]]
    a = np.load(tmp_path / "old" / "arrays.npz")
    b = np.load(tmp_path / "new" / "arrays.npz")
    assert sorted(a.files) == sorted(b.files)
    for k in a.files:
        assert np.array_equal(a[k], b[k], equal_nan=True), k
    # default run writes exactly the same set of files (no extra outputs)
    assert sorted(os.listdir(tmp_path / "old")) == sorted(os.listdir(tmp_path / "new"))


def test_defaults_identical_with_rain_on_tiny_rainsynth(tmp_path):
    old = _load_backup()
    cfg = _cfg()
    torch.manual_seed(123)
    r_old = old.run(cfg, mode="rainsynth", outdir=str(tmp_path / "old"), verbose=False)
    torch.manual_seed(123)
    r_new = P.run(cfg, mode="rainsynth", outdir=str(tmp_path / "new"), verbose=False)
    assert r_old["metrics"] == r_new["metrics"]
    a = np.load(tmp_path / "old" / "arrays.npz"); b = np.load(tmp_path / "new" / "arrays.npz")
    for k in a.files:
        assert np.array_equal(a[k], b[k], equal_nan=True), k
    assert sorted(os.listdir(tmp_path / "old")) == sorted(os.listdir(tmp_path / "new"))


def test_seed_list_reproduces_default_and_writes_outputs(tmp_path):
    cfg = _cfg()
    base = cfg["seed"]
    torch.manual_seed(123)
    r_def = P.run(cfg, mode="rainsynth", outdir=str(tmp_path / "d"), verbose=False)
    torch.manual_seed(123)
    r_sl = P.run(cfg, mode="rainsynth", outdir=str(tmp_path / "s"), verbose=False,
                 seed_list=[base, 7], dump_musigma=True)
    assert r_def["metrics"] == r_sl["metrics"]           # seed list does not alter the default outputs
    sj = json.load(open(tmp_path / "s" / "seeds.json"))
    assert sj["config_seed"] == base and sj["seed_list"] == [base, 7]
    assert set(sj["models"]) == {"PlainGRU", "EnhancedGRU", "RainGRU"}
    assert sj["ccd"]["auc"] == pytest.approx(r_def["metrics"]["CCD"]["auc"])
    for nm, key in (("PlainGRU", "PlainGRU"), ("EnhancedGRU", "EnhancedGRU"), ("RainGRU", "RainGRU")):
        assert sj["models"][nm][str(base)]["auc"] == pytest.approx(r_def["metrics"][key]["auc"])
        assert sj["models"][nm][str(base)]["pr_auc"] == pytest.approx(r_def["metrics"][key]["pr_auc"])
    # independent retrain with explicit seed == published default (seed 42 reproduces default)
    cfg2 = _cfg()
    torch.manual_seed(123)
    r_exp = P.run(cfg2, mode="rainsynth", outdir=str(tmp_path / "e"), verbose=False,
                  seed_list=[7])
    assert r_exp["metrics"] == r_def["metrics"]
    for s in (base, 7):
        z = np.load(tmp_path / "s" / f"arrays_seed{s}.npz")
        assert z["z_PlainGRU"].dtype == np.float32 and z["ref"].dtype == bool
        assert "z_RainGRU" in z.files
        assert os.path.exists(tmp_path / "s" / f"musigma_seed{s}.npz")
    # seed 7 differs from seed 42 (different init)
    assert sj["models"]["EnhancedGRU"]["7"] != sj["models"]["EnhancedGRU"][str(base)]
    # musigma reproduces the default z
    ms = np.load(tmp_path / "s" / "musigma.npz")
    za = np.load(tmp_path / "s" / "arrays.npz")["z_enh"]
    zr = (ms["mu_EnhancedGRU"].astype(np.float64) - ms["y_obs_plain"]) / ms["sd_EnhancedGRU"]
    assert np.allclose(zr, za, atol=1e-3)


def test_run_train_epochs_and_rain_control_end_to_end(tmp_path):
    cfg = _cfg()
    out = str(tmp_path / "t")
    r = P.run(cfg, mode="rainsynth", outdir=out, verbose=False, train_epochs=(2, 12),
              rain_control="coevent_mean", dump_musigma=True)
    assert "RainGRU" in r["metrics"]
    used = np.loadtxt(os.path.join(out, "rain_used_event.csv"), delimiter=",", skiprows=1)
    assert used.shape[1] == 3
    assert np.array_equal(used[:-1, 1], used[:-1, 2]) and used[-1, 1] != used[-1, 2]
    with pytest.raises(ValueError):
        P.run(cfg, mode="synthetic", outdir=str(tmp_path / "bad"), verbose=False, train_epochs=(0, 99))


# ---------------------------------------------------------------- transfer mode (synthetic stand-ins)
def _fake_transfer_inputs(cfg, monkeypatch):
    import synth
    A = synth.generate_synthetic(cfg, seed=1, variant=0)
    B = synth.generate_synthetic(cfg, seed=2, variant=1)
    pool = {"A": A, "B": B}
    monkeypatch.setattr(P.coherence, "load_stack", lambda src: pool[src])
    return A, B


def test_transfer_defaults_unchanged_and_seed_outputs(tmp_path, monkeypatch):
    cfg = _cfg()
    A, B = _fake_transfer_inputs(cfg, monkeypatch)
    kw = dict(ref_A=A["damage_mask"], ref_B=B["damage_mask"], n_ensemble=2, verbose=False)
    old = _load_backup()
    torch.manual_seed(5)
    r_old = old.run_transfer(cfg, "A", "B", outdir=str(tmp_path / "old"), **kw)
    torch.manual_seed(5)
    r_new = P.run_transfer(cfg, "A", "B", outdir=str(tmp_path / "new"), **kw)
    dj = lambda r: json.dumps(r, default=float, sort_keys=True)   # NaN-safe equality
    assert dj(r_old) == dj(r_new)
    assert sorted(os.listdir(tmp_path / "old")) == sorted(os.listdir(tmp_path / "new"))
    torch.manual_seed(5)
    r_sd = P.run_transfer(cfg, "A", "B", outdir=str(tmp_path / "sd"), seed_list=[10, 20],
                          dump_musigma=True, **kw)
    assert dj(r_sd) == dj(r_old)                                   # the default arrays/metrics are untouched
    ts = json.load(open(tmp_path / "sd" / "transfer_seeds.json"))
    assert ts["base_seeds"] == [10, 20] and set(ts["cases"]) == {"A_to_B", "B_to_A"}
    assert ts["cases"]["A_to_B"]["10"]["auc"] == pytest.approx(r_old["A_to_B"]["auc"])
    assert os.path.exists(tmp_path / "sd" / "arrays_A_to_B_seed20.npz")
    ms = np.load(tmp_path / "sd" / "musigma_A_to_B.npz")
    z = np.load(tmp_path / "sd" / "arrays_A_to_B.npz")["z"]
    assert np.allclose((ms["mu"] - ms["y_obs"]) / np.maximum(ms["sd"], 1e-6), z, atol=1e-3)


def test_transfer_rain_control_saves_series(tmp_path, monkeypatch):
    cfg = _cfg()
    A, B = _fake_transfer_inputs(cfg, monkeypatch)
    T = A["stack"].shape[0]
    rain = np.linspace(0, 5, T)
    P.run_transfer(cfg, "A", "B", ref_A=A["damage_mask"], ref_B=B["damage_mask"], n_ensemble=1,
                   rain_A=rain, rain_B=rain, rain_control="constant", outdir=str(tmp_path),
                   verbose=False)
    for nm in ("rain_used_A.csv", "rain_used_B.csv"):
        used = np.loadtxt(tmp_path / nm, delimiter=",", skiprows=1)
        assert np.allclose(used[:, 1], rain.mean())
