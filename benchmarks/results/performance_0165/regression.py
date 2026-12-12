"""Development-only 0.1.65 regression screen. No callback, refit or equal-time claim.

Adapted from benchmarks/tabarena/{quantile_ties_scout,development_catboost}.py.
Only the three named, checksum-verified roles are accessed. Keep one writer per
output file. Repeat the command to resume. Failures are retained and retried.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import sys
import time

for var in ("CTBOOST_HIST_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[var] = "1"

import catboost as cb
import ctboost as ct
from ctboost import CTBoostRegressor
import numpy as np
import pandas as pd
import psutil
import sklearn

STUDIES = {
    "accuracy-grouped-scout-v1": "d53e13021fb0d5d7f29353876c9f971ca3d56cb7857937c1b3c3afe436904a7b",
    "accuracy-remaining-scout-v1": "07cd7841988b2f32cc034470ef295fb54ad68d90c6dcf39a2b81105db1ac2e94",
}
ROLES = ("train", "stop", "development")
SEEDS = (0, 17, 43)
ARMS = {"A": (200, 25), "B": (1000, 25), "C": (200, 50), "D": (1000, 50)}
CONDITIONS = [("CTBoost", arm) for arm in ARMS] + [
    ("CatBoost", "A"), ("CatBoost", "D"), ("CatBoost", "D_auto")]
CPU = None


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(row):
    return json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def verified(path, digest):
    data = path.read_bytes()
    if sha(data) != digest:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return data


def roster(root):
    cases = {}
    for study, digest in STUDIES.items():
        plan = json.loads(verified(root / study / "plan.json", digest))
        for case in plan["datasets"]:
            if case["problem_type"] != "regression":
                continue
            name = case["dataset_name"]
            if name in cases or Path(name).name != name:
                raise ValueError(name)
            cases[name] = dict(study=study, plan_sha256=digest, features=case["num_features"],
                               roles={key: case["roles"][key] for key in ROLES})
    if len(cases) != 13:
        raise ValueError("Expected 13 regression tasks")
    return cases


def load(root, name, case):
    result, seen = [], set()
    for role, spec in case["roles"].items():
        if role not in ROLES:
            raise ValueError(role)
        path = root / case["study"] / "data" / name / (role + ".pkl")
        data = pickle.loads(verified(path, spec["sha256"]))
        ids = np.asarray(data["outer_train_positions"], dtype="<i8")
        n = spec["rows"]
        if (ids.shape != (n,) or sha(ids.tobytes()) != spec["index_sha256"]
                or len(set(ids)) != n or seen.intersection(ids)
                or data["X"].shape != (n, case["features"]) or len(data["y"]) != n
                or not np.isfinite(np.asarray(data["y"])).all()):
            raise ValueError(f"Invalid verified role {name}/{role}")
        seen.update(ids)
        result.append(data)
    return result


def cat_frame(frame, vocabulary):
    # Historical development_catboost._prepare. Unseen is -1, missing is -2.
    columns = {}
    for name, series in frame.items():
        if name in vocabulary:
            codes = pd.Categorical(series, categories=vocabulary[name]).codes.copy()
            codes[series.isna().to_numpy()] = -2
            columns[name] = codes
        else:
            columns[name] = series.to_numpy(dtype=np.float32, na_value=np.nan)
    return pd.DataFrame(columns, index=frame.index)


def fit(data, seed, library, arm, fixed_rate=None, smoke=False):
    train, stop, dev = data
    cap, patience = (3, 2) if smoke else ARMS[arm.split("_")[0]]
    start = time.perf_counter()
    frame = train["X"]
    cats = [name for name, dtype in frame.dtypes.items()
            if isinstance(dtype, pd.CategoricalDtype) or pd.api.types.is_string_dtype(dtype)
            or pd.api.types.is_object_dtype(dtype)]
    if library == "CTBoost":
        options = dict(iterations=cap, learning_rate=0.05, max_depth=6, min_samples_split=2,
                       min_data_in_leaf=0, alpha=0.05, lambda_l2=1, subsample=0.8,
                       bootstrap_type="Bernoulli", ordered_ctr=True, max_cat_threshold=64,
                       cat_features=cats or None, random_seed=seed, eval_metric="RMSE")
        model = CTBoostRegressor(**options)
        model.fit(frame, train["y"], eval_set=(stop["X"], stop["y"]), early_stopping_rounds=patience)
    else:
        vocabulary = {k: pd.unique(frame[k].dropna().astype(object)) for k in cats}
        options = dict(iterations=cap, early_stopping_rounds=patience, loss_function="RMSE",
                       eval_metric="RMSE", random_seed=seed, thread_count=1,
                       allow_writing_files=False, verbose=False)
        if arm == "D":
            if fixed_rate is None:
                raise ValueError("CatBoost D needs its paired CatBoost A rate")
            options["learning_rate"] = fixed_rate
        model = cb.CatBoostRegressor(**options)
        model.fit(cat_frame(frame, vocabulary), train["y"],
                  cat_features=[frame.columns.get_loc(k) for k in cats],
                  eval_set=(cat_frame(stop["X"], vocabulary), stop["y"]), use_best_model=True)
    mid = time.perf_counter()
    pred = (model.predict(dev["X"]) if library == "CTBoost" else
            model.predict(cat_frame(dev["X"], vocabulary), thread_count=1))
    end = time.perf_counter()
    target = np.asarray(dev["y"], dtype=np.float64).reshape(-1)
    if pred.shape != target.shape or not np.isfinite(pred).all():
        raise ValueError("Invalid prediction")
    best = int(model.get_best_iteration())
    if library == "CTBoost":
        booster = model.get_booster()
        history = list(map(float, booster.eval_loss_history))
        trees = booster._handle.export_state()["trees"]
        leaves = [sum(node["is_leaf"] for node in tree["nodes"]) for tree in trees]
        rate = 0.05
        # The native fit trims both trees and history. No callback is added.
        completed = min(cap, best + 1 + patience)
        if len(history) != len(leaves) or len(leaves) != best + 1:
            raise ValueError("Unexpected CTBoost retention semantics")
    else:
        history = list(map(float, model.get_evals_result()["validation"]["RMSE"]))
        completed = len(history)
        leaves = model.get_tree_leaf_counts().astype(int).tolist()
        rate = float(model.learning_rate_)
        if arm == "D" and np.float32(rate) != np.float32(fixed_rate):
            raise ValueError("CatBoost fixed rate mismatch")
    if not 0 <= best < len(history) or not np.isfinite(history).all():
        raise ValueError("Invalid validation trajectory")
    return dict(cap=cap, patience=patience, params=options, learning_rate=rate,
                rate_source=("scout" if library == "CTBoost" else "A" if arm == "D" else "auto"),
                fit_s=mid-start, predict_s=end-mid, rmse=float(np.sqrt(np.mean((target-pred)**2))),
                prediction_sha256=sha(np.ascontiguousarray(pred).tobytes()), prediction_dtype=str(pred.dtype),
                best_iteration=best, selected_round=best+1, retained_rounds=len(leaves),
                completed_rounds=completed, completed_inferred=library == "CTBoost",
                reached_cap=completed == cap, patience_exhausted=completed >= best+1+patience,
                stop_history=history, history_scope="retained" if library == "CTBoost" else "all",
                root_only=leaves.count(1), split_trees=len(leaves)-leaves.count(1),
                leaf_count=sum(leaves), leaves_per_retained_tree=leaves,
                estimator_pickle_bytes=len(pickle.dumps(model, protocol=5)))


def pin(queue):
    global CPU
    CPU = queue.get()
    psutil.Process().cpu_affinity([CPU])


def task(root, case, key, rate):
    name, seed, library, arm = key
    try:
        if psutil.Process().cpu_affinity() != [CPU]:
            raise RuntimeError("CPU affinity mismatch")
        result = fit(load(root, name, case), seed, library, arm, rate)
        return dict(status="ok", cpu=CPU, **result)
    except Exception as exc:
        return dict(status="error", cpu=CPU, error=f"{type(exc).__name__}: {exc}")


def resume(path, protocol, cases):
    done = {}
    if not path.exists():
        return done
    with path.open("rb") as stream:
        for i, line in enumerate(stream, 1):
            row = json.loads(line)
            digest = row.pop("row_sha256")
            key = row["dataset"], row["seed"], row["library"], row["arm"]
            name, seed, library, arm = key
            if (not line.endswith(b"\n") or digest != sha(encode(row))
                    or row["protocol"] != protocol or row["inputs"] != cases.get(name)
                    or seed not in SEEDS or (library, arm) not in CONDITIONS or key in done
                    or row["status"] not in ("ok", "error")):
                raise ValueError(f"Invalid or incompatible row {i}")
            if row["status"] == "ok":
                if library == "CatBoost" and arm == "D":
                    expected = done[(name, seed, library, "A")]["learning_rate"]
                    if row["params"]["learning_rate"] != expected:
                        raise ValueError(f"Unpaired rate on row {i}")
                done[key] = row
    return done


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cpus", default="0", help="comma-separated logical CPUs, one worker each, max 4")
    parser.add_argument("--smoke", action="store_true", help="tiny three-round checks, no log")
    parser.add_argument("--check", action="store_true", help="verify all inputs and resume state without fitting")
    args = parser.parse_args()
    cpus = list(map(int, args.cpus.split(",")))
    if not (1 <= len(cpus) <= 4 and len(set(cpus)) == len(cpus)
            and set(cpus) <= set(psutil.Process().cpu_affinity())):
        parser.error("Choose 1 to 4 distinct allowed CPUs")
    if not args.smoke and (args.out is None or args.out.suffix != ".jsonl"):
        parser.error("--out <results.jsonl> required")
    if ct.__version__ != "0.1.65" or not Path(ct._core.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError("Expected CTBoost 0.1.65 in the requested environment")
    root = args.data.resolve()
    cases = roster(root)
    protocol = dict(script_sha256=sha(Path(__file__).read_bytes()), ctboost=ct.__version__,
                    catboost=cb.__version__, python=sys.version, pandas=pd.__version__, numpy=np.__version__,
                    sklearn=sklearn.__version__, ct_core_sha256=sha(Path(ct._core.__file__).read_bytes()),
                    cat_core_sha256=sha(Path(cb._catboost.__file__).read_bytes()))
    if args.smoke:
        psutil.Process().cpu_affinity([cpus[0]])
        data = load(root, "healthcare_insurance_expenses", cases["healthcare_insurance_expenses"])
        for lib in ("CTBoost", "CatBoost"):
            print(encode(fit(data, 0, lib, "A", smoke=True)).decode())
        return
    for name, case in cases.items():
        load(root, name, case)
    done = resume(args.out, protocol, cases)
    total = len(SEEDS) * len(cases) * len(CONDITIONS)
    print(f"Verified {len(cases)*3} roles, {len(done)}/{total} complete", flush=True)
    if args.check or len(done) == total:
        return
    context = mp.get_context("spawn")
    queue = context.Queue()
    for cpu in cpus:
        queue.put(cpu)
    tasks = [(name, seed) for seed in SEEDS for name in cases]
    with args.out.open("ab") as stream, ProcessPoolExecutor(
            max_workers=len(cpus), mp_context=context, initializer=pin, initargs=(queue,)) as pool:
        # A is always completed before CatBoost D. Each fit uses a fresh estimator.
        for lib, arm in CONDITIONS:
            futures = {}
            for name, seed in tasks:
                key = name, seed, lib, arm
                if key in done:
                    continue
                rate = None
                if (lib, arm) == ("CatBoost", "D"):
                    parent = done.get((name, seed, lib, "A"))
                    if parent is None:
                        continue
                    rate = parent["learning_rate"]
                futures[pool.submit(task, root, cases[name], key, rate)] = key
            for future in as_completed(futures):
                key = futures[future]
                name, seed, library, label = key
                row = dict(dataset=name, seed=seed, library=library, arm=label, inputs=cases[name],
                           protocol=protocol, **future.result())
                row["row_sha256"] = sha(encode(row))
                stream.write(encode(row) + b"\n")
                stream.flush()
                os.fsync(stream.fileno())
                if row["status"] == "ok":
                    done[key] = row
                print(f"{len(done)}/{total}", *key, row["status"], row.get("error", ""), flush=True)
    if len(done) < total:
        raise SystemExit("Some fits failed. See JSONL error records. Rerun to retry.")


if __name__ == "__main__":
    main()
