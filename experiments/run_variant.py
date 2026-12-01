"""Run src/pipeline.py with two optional, in-memory changes (no source file is modified). 2026-11-27.

  --force-plain       every model that pipeline.py asks for as "enhanced" is built as "plain" (PlainGRU, the
                      unidirectional GRU of the within-event comparison). Used for D17: the GRU arm in the
                      cross-event cases, with the same data, seeds and ensemble procedure as the BiGRU-A runs.
                      Only valid without --rain (checked).
  --history FILE      append one JSON line per trained model with its per-epoch training and validation NLL
                      (train_model already computes both; pipeline.py discards them). Used for D27.

Usage (from the repository root):  python <this file> [--force-plain] [--history FILE] -- <pipeline.py arguments>
"""
import json
import os
import runpy
import sys

SRC = os.path.join(os.getcwd(), "src")
sys.path.insert(0, SRC)

argv = sys.argv[1:]
split = argv.index("--")
own, rest = argv[:split], argv[split + 1:]
force_plain = "--force-plain" in own
history_file = own[own.index("--history") + 1] if "--history" in own else None
if force_plain and any(a in ("--rain", "--rain2") for a in rest):
    raise SystemExit("--force-plain is only defined for runs without rain")

import model as M  # noqa: E402
import train as TR  # noqa: E402

if force_plain:
    _build = M.build_model
    announced = []

    def build_plain(kind, cfg, input_size=1):
        use = "plain" if kind == "enhanced" else kind
        net = _build(use, cfg, input_size=input_size)
        if not announced:
            announced.append(True)
            print(f"[variant] requested '{kind}', built {type(net).__name__}", flush=True)
        return net

    M.build_model = build_plain

if history_file:
    _train = TR.train_model

    def train_and_log(model, X, y, cfg, seed=None, verbose=False):
        net, hist = _train(model, X, y, cfg, seed=seed, verbose=verbose)
        row = {"model": type(net).__name__, "seed": cfg["seed"] if seed is None else seed,
               "input_size": int(X.shape[2]), "n_windows": int(X.shape[0]),
               "val_frac": cfg["train"]["val_frac"], "train": hist["train"], "val": hist["val"]}
        os.makedirs(os.path.dirname(os.path.abspath(history_file)), exist_ok=True)
        with open(history_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        return net, hist

    TR.train_model = train_and_log

sys.argv = [os.path.join(SRC, "pipeline.py")] + rest
runpy.run_path(sys.argv[0], run_name="__main__")
