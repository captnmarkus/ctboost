"""Replay two high root-only CTBoost 0.1.65 regression runs from arm D.

Run an installed wheel with python -I -B roots.py --cache CACHE --cpu 8.
Use trusted local pickles from the September cache. Only train, stop, and
development are opened. Native profiler output is captured in memory.
"""
import argparse
from collections import Counter
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import pickle
import subprocess
import sys


NATIVE = "b7d6aca77887e800efa12acc498859ba44aa24b6151a744cd3c7f8e92ba48526"
PLANS = {
    "grouped": "d53e13021fb0d5d7f29353876c9f971ca3d56cb7857937c1b3c3afe436904a7b",
    "remaining": "07cd7841988b2f32cc034470ef295fb54ad68d90c6dcf39a2b81105db1ac2e94",
}
# Prior regression screen, seed 17, 1000 rounds and patience 50.
# SHA-256 of development prediction bytes, then compact JSON of the retained
# per-tree leaf counts and validation losses in original order.
REFERENCE = {
    "physiochemical_protein": (
        "remaining",
        "3972bf24240d3a5b66e22ac18d6c1ee6284a7b37c771c516666cb97bb96d9999",
        "852b348a65d6245b5216fb155eaf5bb4e8b93fdb51d678fd67cc85f3d124f672",
        "b87a55f798cf398a836fd1ccff1394cfbb8cac92469580a1368bafad9d9f130f",
    ),
    "wine_quality": (
        "grouped",
        "dfa4f9d4177edc25b6f03868a8805797c02bcfca29ca414d68b49b81f7a53ee8",
        "b36daec06b8dfa122a6dd610f756603aa4720c5fcc7a4bd4abfdb9cf612c24d9",
        "b63db7d8687a4a8d4a967a444bccaac6769d3561e4457a721219e75b5dd2d01c",
    ),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verified(path, expected):
    data = path.read_bytes()
    if sha(data) != expected:
        raise ValueError(f"Hash mismatch for {path.name}")
    return data


def replay(args):
    import psutil

    psutil.Process().cpu_affinity([args.cpu])
    import ctboost
    import numpy as np
    import pandas as pd

    native = Path(ctboost._core.__file__).resolve()
    if (ctboost.__version__ != "0.1.65" or not native.is_relative_to(Path(sys.prefix).resolve())
            or sha(native.read_bytes()) != NATIVE or psutil.Process().cpu_affinity() != [args.cpu]):
        raise RuntimeError("Unexpected wheel or CPU placement")
    name = args.worker
    study, prediction_hash, leaves_hash, history_hash = REFERENCE[name]
    directory = args.cache / f"accuracy-{study}-scout-v1"
    plan = json.loads(verified(directory / "plan.json", PLANS[study]))
    case, = [c for c in plan["datasets"] if c["dataset_name"] == name]

    def role(key):
        return pickle.loads(verified(directory / "data" / name / (key + ".pkl"),
                                     case["roles"][key]["sha256"]))

    train, stop = role("train"), role("stop")
    categories = [key for key, dtype in train["X"].dtypes.items()
                  if isinstance(dtype, pd.CategoricalDtype) or pd.api.types.is_string_dtype(dtype)
                  or pd.api.types.is_object_dtype(dtype)]
    model = ctboost.CTBoostRegressor(
        iterations=1000, learning_rate=0.05, max_depth=6, min_samples_split=2,
        min_data_in_leaf=0, alpha=0.05, lambda_l2=1, subsample=0.8,
        bootstrap_type="Bernoulli", ordered_ctr=True, max_cat_threshold=64,
        cat_features=categories or None, random_seed=17, eval_metric="RMSE",
    )
    model.fit(train["X"], train["y"], eval_set=(stop["X"], stop["y"]), early_stopping_rounds=50)
    booster = model.get_booster()
    state = booster._handle.export_state()
    trees = state["trees"]
    leaves = [sum(n["is_leaf"] for n in t["nodes"]) for t in trees]
    history = list(map(float, booster.eval_loss_history))
    pred = np.ascontiguousarray(model.predict(role("development")["X"]))

    def digest(series):
        return sha(json.dumps(series, separators=(",", ":"), allow_nan=False).encode())

    if ((sha(pred.tobytes()), digest(leaves), digest(history)) != (prediction_hash, leaves_hash, history_hash)
            or len(trees) != len(history) or len(trees) != model.get_best_iteration() + 1):
        raise ValueError(f"{name} failed retained trajectory or prediction verification")
    rates = state["tree_learning_rates"]
    if len(rates) != len(trees):
        raise ValueError("Missing tree rates")
    updates = []
    for rate, tree in zip(rates, trees):
        nodes = tree["nodes"]
        if nodes[0]["is_leaf"] != (len(nodes) == 1):
            raise ValueError("Inconsistent root topology")
        # Match the native scalar leaf product before adding it to a float score.
        updates.append(float(np.float32(rate) * np.float32(nodes[0]["leaf_weight"]))
                       if len(nodes) == 1 else None)
    print(json.dumps(updates, allow_nan=False))


def parse_trace(text):
    pending = False
    search = None
    events = []
    for line in text.splitlines():
        if not line.startswith("[ctboost] "):
            continue
        _, name, *tokens = line.split()
        fields = dict(token.split("=", 1) for token in tokens if "=" in token)
        if name == "node_hist" and fields["depth"] == "0":
            if pending:
                raise ValueError("Unclosed root")
            pending, search = True, None
        elif name == "node_search" and fields["depth"] == "0":
            if not pending or search is not None:
                raise ValueError("Out-of-order search")
            search = fields
        elif name == "tree_build":
            if not pending or int(fields["iteration"].split("/")[0]) != len(events) + 1:
                raise ValueError("Missing or out-of-order tree")
            events.append(search)
            pending = False
    if pending:
        raise ValueError("Incomplete trace")
    return events


def cause(search, update):
    if update is None:
        if search is None or search["split_valid"] != "1":
            raise ValueError("Split tree contradicts profile")
        return "split"
    if search is None:
        return "structural_limit_before_search"
    if int(search["feature"]) < 0 or int(search["tested_features"]) == 0:
        return "no_eligible_feature"
    if search["split_valid"] == "1":
        if int(search["left_rows"]) and int(search["right_rows"]):
            raise ValueError("Leaf contradicts nonempty split")
        return "empty_partition"
    p = float(search["stopping_p_value"])
    if not math.isfinite(p) or not 0 <= p <= 1:
        return "unknown_p"
    # Native %.6g output can round a value across the significance boundary.
    radius = 0 if p == 0 else 0.5 * 10 ** (math.floor(math.log10(p)) - 5)
    if p - radius > 0.05:
        return "stopping_p_above_alpha"
    if p + radius < 0.05:
        return "no_feasible_positive_gain"
    return "ambiguous_rounded_boundary"


def summarize(args, name):
    env = dict(os.environ, CTBOOST_PROFILE="1")
    for key in ("CTBOOST_HIST_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
        env[key] = "1"
    command = [sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--cache", str(args.cache),
               "--worker", name, "--cpu", str(args.cpu)]
    process = subprocess.run(command, env=env, capture_output=True, timeout=85)
    if process.returncode:
        raise RuntimeError(process.stderr.decode(errors="replace")[-1400:])
    updates = json.loads(process.stdout)
    events = parse_trace(process.stderr.decode(errors="replace"))
    if len(events) != min(1000, len(updates) + 50):
        raise ValueError("Unexpected profile length")
    reasons = Counter(cause(e, u) for e, u in zip(events, updates))
    roots = [u for u in updates if u is not None]
    runs = [len(list(g)) for leaf, g in itertools.groupby(updates, key=lambda x: x is not None) if leaf]
    study, predictions, leaves, history = REFERENCE[name]
    return {
        "plan_sha256": PLANS[study], "verified_development_prediction_sha256": predictions,
        "verified_retained_leaf_counts_sha256": leaves, "verified_retained_stop_history_sha256": history,
        "profiled_rounds": len(events), "retained_rounds": len(updates),
        "retained_root_decisions": dict(reasons), "root_only": len(roots),
        "positive_updates": sum(u > 0 for u in roots), "negative_updates": sum(u < 0 for u in roots),
        "zero_updates": roots.count(0.0), "signed_sum": math.fsum(roots),
        "absolute_sum": math.fsum(map(abs, roots)), "max_abs_update": max(map(abs, roots)),
        "longest_root_only_run": max(runs),
        "splits_after_root_only_runs": len(runs) - int(updates[-1] is not None),
        "splits_after_round_200": updates[200:].count(None),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--cpu", type=int, default=8)
    parser.add_argument("--worker", choices=REFERENCE, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        replay(args)
        return
    report = {
        "ctboost": "0.1.65", "native_sha256": NATIVE, "cpu": args.cpu, "threads": 1,
        "scope": "Two largest root-only shares at seed 17 in regression arm D. Selected diagnostic only.",
        "seed": 17, "round_cap": 1000, "patience": 50, "alpha": 0.05,
        "notes": [
            "Counts cover retained trees only. A single leaf adds the same term to each raw score.",
            "Sums describe float32 rate times leaf weight in target units, before score addition rounding.",
            "The earlier screen retained prediction hashes, leaf counts and validation history, not model bytes.",
        ],
        "cases": {name: summarize(args, name) for name in REFERENCE},
    }
    Path(__file__).with_name("roots.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
