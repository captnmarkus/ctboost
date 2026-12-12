"""Frozen per-task elapsed-time screen on verified development roles, Python 3.12."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "performance_0165"
CPUS = (0, 2, 4, 6)
SEEDS = (0, 17, 43)
# A = historical cap/patience. D = current budget. E = a single rate change.
ARMS = ("old_A", "old_D", "new_A", "new_D", "new_E", "cat_A", "cat_D", "cat_auto")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ct_model(lib, train, seed, cap, rate):
    frame = train["X"]
    cats = categorical(lib.pd, frame)
    return lib.CTBoostRegressor(
        iterations=cap, learning_rate=rate, max_depth=6, min_samples_split=2, min_data_in_leaf=0,
        alpha=.05, lambda_l2=1, subsample=.8, bootstrap_type="Bernoulli", ordered_ctr=True,
        max_cat_threshold=64, cat_features=cats or None, random_seed=seed, eval_metric="RMSE")


def categorical(pd, frame):
    return [k for k, dtype in frame.dtypes.items() if isinstance(dtype, pd.CategoricalDtype)
            or pd.api.types.is_string_dtype(dtype) or pd.api.types.is_object_dtype(dtype)]


def release_rates():
    with gzip.open(OLD / "regression.jsonl.gz") as stream:
        return {(r["dataset"], r["seed"]): r["learning_rate"] for r in map(json.loads, stream)
                if r["library"] == "CatBoost" and r["arm"] == "A"}


def pilot(lib, root, cases, out):
    # Read only the training role. No assessment of held-out targets during calibration.
    import pickle
    limits = {}
    for name in sorted(cases):
        c = cases[name]
        data = root / c["study"] / "data" / name / "train.pkl"
        train = pickle.loads(lib.verified(data, c["roles"]["train"]["sha256"]))
        times = []
        for _ in range(2):
            t0 = time.perf_counter()
            model = ct_model(lib, train, 0, 25, .05)
            model.fit(train["X"], train["y"], callbacks=[lambda env: False])
            times.append(time.perf_counter()-t0)
        # One shared allowance across all conditions, including prediction.
        limits[name] = dict(pilot_s=times, budget_s=min(3., max(.75, round(16*min(times), 3))))
        print(name, limits[name], flush=True)
    with out.open("x", encoding="utf-8") as file:
        json.dump(dict(limits=limits, old_core=digest(Path(lib.ct._core.__file__)),
                       script=digest(Path(__file__))), file, indent=2)
        print(file=file)


class Deadline:
    def __init__(self, start, budget):
        self.start, self.budget = start, budget
        self.completed = 0
        self.fired = False

    def stop(self, count):
        self.completed = count
        elapsed = time.perf_counter()-self.start
        # Reserve a fifth for pruning, finalization and prediction plus two typical rounds.
        self.fired = elapsed*(1 + 2/count) >= .8*self.budget
        return self.fired

    def __call__(self, env):
        return self.stop(env.iteration + 1)

    def after_iteration(self, info):
        return not self.stop(info.iteration)


def fit(lib, data, arm, seed, seconds, fixed_rate):
    train, stop, dev = data
    cap, patience = (200, 25) if arm.endswith("_A") else (1000, 50)
    start_cpu = time.process_time()
    start = time.perf_counter()
    timer = Deadline(start, seconds)
    frame = train["X"]
    if arm.startswith("cat_"):
        pd = lib.pd
        cats = categorical(pd, frame)
        vocab = {k: pd.unique(frame[k].dropna().astype(object)) for k in cats}
        options = dict(iterations=cap, early_stopping_rounds=patience, loss_function="RMSE",
                       eval_metric="RMSE", random_seed=seed, thread_count=1,
                       allow_writing_files=False, verbose=False)
        if arm == "cat_D":
            options["learning_rate"] = fixed_rate
        model = lib.cb.CatBoostRegressor(**options)
        model.fit(lib.cat_frame(frame, vocab), train["y"],
                  cat_features=[frame.columns.get_loc(k) for k in cats],
                  eval_set=(lib.cat_frame(stop["X"], vocab), stop["y"]), use_best_model=True,
                  callbacks=[timer])
        mid = time.perf_counter()
        pred = model.predict(lib.cat_frame(dev["X"], vocab), thread_count=1)
    else:
        rate = .025 if arm == "new_E" else .05
        model = ct_model(lib, train, seed, cap, rate)
        model.fit(frame, train["y"], eval_set=(stop["X"], stop["y"]),
                  early_stopping_rounds=patience, callbacks=[timer])
        mid = time.perf_counter()
        pred = model.predict(dev["X"])
    finish = time.perf_counter()
    cpu = time.process_time()-start_cpu
    best = int(model.get_best_iteration()) + 1
    if arm.startswith("cat_"):
        history = model.get_evals_result()["validation"]["RMSE"]
        completed = len(history)
        rate = float(model.learning_rate_)
        retained = int(model.tree_count_)
        stopped = completed < cap and completed < best + patience
        if arm in ("cat_A", "cat_D"):
            assert lib.np.float32(rate) == lib.np.float32(fixed_rate)
    else:
        booster = model.get_booster()
        retained = booster.num_iterations_trained
        history = booster.eval_loss_history
        completed = timer.completed
        stopped = timer.fired
    assert 0 < best == retained <= completed <= cap
    target = lib.np.asarray(dev["y"], dtype="f8").reshape(-1)
    assert pred.shape == target.shape and lib.np.isfinite(pred).all()
    return dict(budget_s=seconds, cap=cap, patience=patience, learning_rate=rate,
                elapsed_s=finish-start, cpu_s=cpu, fit_s=mid-start, predict_s=finish-mid,
                overrun=finish-start > seconds, deadline_stop=stopped, completed=completed,
                retained=retained, stop_rmse=float(history[best-1]),
                rmse=float(lib.np.sqrt(lib.np.mean((target-pred)**2))),
                prediction=lib.sha(lib.np.ascontiguousarray(pred).tobytes()))


def worker(args):
    sys.path.insert(0, str(OLD))
    import regression as lib
    lib.psutil.Process().cpu_affinity([args.cpu])
    native = Path(lib.ct._core.__file__).resolve()
    assert native.parent.parent == args.root.resolve() and not lib.ct.build_info()["cuda_enabled"]
    assert lib.ct.__version__ == ("0.1.65" if args.worker == "old" else "0.1.67")
    cases = lib.roster(args.data)
    if args.pilot:
        pilot(lib, args.data, cases, args.limits)
        return
    frozen = json.loads(args.limits.read_bytes())
    assert frozen["script"] == digest(Path(__file__))
    if args.worker == "old":
        assert digest(native) == frozen["old_core"]
    rates = release_rates()
    meta = dict(core=digest(native), version=lib.ct.__version__, catboost=lib.cb.__version__,
                limits_sha256=digest(args.limits), cpu=args.cpu)
    assert len(rates) == 39
    for line in sys.stdin:
        name, seed, arm = json.loads(line)
        data = lib.load(args.data, name, cases[name])
        row = fit(lib, data, arm, seed, frozen["limits"][name]["budget_s"], rates[name, seed])
        print(json.dumps(dict(row, dataset=name, seed=seed, arm=arm, **meta), allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True, help="contains old and new native installs")
    parser.add_argument("--limits", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--worker", choices=("old", "new"))
    parser.add_argument("--cpu", type=int)
    args = parser.parse_args()
    if args.worker:
        worker(args)
        return

    def command(version, cpu):
        pkg = (args.root / version).resolve()
        cmd = [sys.executable, "-B", __file__, "--root", str(pkg), "--worker", version,
               "--data", str(args.data), "--limits", str(args.limits), "--cpu", str(cpu)]
        env = dict(os.environ, PYTHONPATH=str(pkg), PYTHONNOUSERSITE="1", CTBOOST_NODE_HIST_THREADS="1")
        return cmd, env

    if args.pilot:
        cmd, env = command("old", CPUS[0])
        subprocess.run(cmd + ["--pilot"], env=env, check=True)
        return
    frozen = json.loads(args.limits.read_bytes())
    assert len(frozen["limits"]) == 13
    tasks = [(name, seed) for name in frozen["limits"] for seed in SEEDS]
    random.Random(167).shuffle(tasks)
    todo = []
    for i, (name, seed) in enumerate(tasks):
        order = list(ARMS)
        random.Random(167+i).shuffle(order)
        todo.append([(name, seed, arm) for arm in order])
    done = set()
    if args.out.exists():
        for row in map(json.loads, args.out.read_bytes().splitlines()):
            assert row["limits_sha256"] == digest(args.limits)
            done.add((row["dataset"], row["seed"], row["arm"]))

    def shard(i):
        procs = {}
        try:
            for version in ("old", "new"):
                cmd, env = command(version, CPUS[i])
                procs[version] = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                                  text=True, env=env)
            for batch in todo[i::len(CPUS)]:
                for key in batch:
                    if key in done:
                        continue
                    p = procs["old" if key[2].startswith("old") else "new"]
                    print(json.dumps(key), file=p.stdin, flush=True)
                    row = json.loads(p.stdout.readline())
                    assert (row["dataset"], row["seed"], row["arm"]) == key
                    with lock:
                        print(json.dumps(row), file=out, flush=True)
                        done.add(key)
                        print(len(done), *key, "overrun" if row["overrun"] else "ok", flush=True)
        finally:
            for p in procs.values():
                p.stdin.close()
            for p in procs.values():
                p.wait()

    import threading
    lock = threading.Lock()
    with args.out.open("a", encoding="utf-8") as out, ThreadPoolExecutor(len(CPUS)) as pool:
        list(pool.map(shard, range(len(CPUS))))
    assert len(done) == 13*3*8


if __name__ == "__main__":
    main()
