"""Paired CPU validation for the Python training path. Run outside a source checkout."""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import ctboost as ct
import numpy as np
import psutil


def fingerprint(array):
    return hashlib.sha256(np.asarray(array).tobytes()).hexdigest()


def fixture(n, width, objective, kind):
    rng = np.random.default_rng(42)
    x = rng.standard_normal((n + n // 5, width)).astype("f")
    if kind == "sparse":
        from scipy.sparse import csr_matrix
        x[:, 5:][rng.uniform(size=x[:, 5:].shape) < .92] = 0
    y = (3*x[:, 0] + x[:, 1] - x[:, 2] + x[:, 4]**2 + .4*rng.standard_normal(len(x))).astype("f")
    if objective == "Logloss":
        y = (y > 1).astype("f")
    if kind == "sparse":
        x = csr_matrix(x)
    return ct.Pool(x[:n], y[:n]), ct.Pool(x[n:], y[n:])


def run(case, arm, data):
    n, width, objective, kind, rounds, threads, patience = case
    train, valid = data
    settings = dict(objective=objective, learning_rate=.05, max_depth=4, alpha=.05,
                    random_seed=17, bootstrap_type="Bernoulli", subsample=.8, task_type="CPU")
    options = dict(num_boost_round=rounds, eval_set=valid)
    if patience:
        options["early_stopping_rounds"] = patience
    marks = []
    if arm == "callback":
        options["callbacks"] = [lambda env: False]
    elif arm == "multi":
        settings["eval_metric"] = [objective, "MAE" if objective == "RMSE" else "AUC"]
    elif arm == "schedule":
        options["learning_rate_schedule"] = [.05]*rounds
    elif arm == "trace":
        def record(env):
            marks.append(time.perf_counter())
            return False
        options["callbacks"] = [record]
    elif arm in ("deadline", "budget"):
        def deadline(env):
            elapsed = time.perf_counter() - start
            marks.append(elapsed)
            return elapsed * (1 + 2/(env.iteration+1)) >= (.25 if arm == "budget" else 3600)
        options["callbacks"] = [deadline]
    elif arm not in ("native", "aa"):
        raise ValueError(arm)
    start = time.perf_counter()
    model = ct.train(train, settings, **options)
    elapsed = time.perf_counter()-start
    pred = model.predict(valid)
    row = dict(n=n, width=width, objective=objective, kind=kind, rounds=rounds, threads=threads,
               patience=patience, arm=arm, seconds=elapsed,
               retained=model.num_iterations_trained, best=model.best_iteration,
               pred=fingerprint(pred), loss=fingerprint(model.loss_history),
               eval=fingerprint(model.eval_loss_history), last_eval=model.eval_loss_history[-1],
               process_peak_mib=getattr(psutil.Process().memory_info(), "peak_wset", 0)/2**20)
    if arm == "trace":
        d = np.diff([start]+marks)*1e3
        row["round_ms"] = [round(float(v), 6) for v in d]
    if marks:
        row["executed"] = len(marks)
    return row


def worker(block, suite):
    proc = psutil.Process()
    allowed = proc.cpu_affinity()
    def configure(count):
        targets = [6, 8, 10, 12] if {6, 8, 10, 12} <= set(allowed) else allowed
        proc.cpu_affinity(targets[:count])
        os.environ["CTBOOST_HIST_THREADS"] = os.environ["CTBOOST_NODE_HIST_THREADS"] = str(count)
    configure(1)
    warm = fixture(512, 12, "RMSE", "dense")
    for arm in ("native", "callback"):
        run((512, 12, "RMSE", "dense", 10, 1, 0), arm, warm)
    cases = []
    if suite == "aa":
        cases = [((512, 12, "RMSE", "dense", 200, 1, 0), ["native", "aa", "aa", "native"])]
    elif suite == "paired":
        for rounds in (50, 200, 1000):
            arms = ["native", "callback", "callback", "native"]
            if block % 2:
                arms = ["callback", "native", "native", "callback"]
            cases.append(((512, 12, "RMSE", "dense", rounds, 1, 0), arms))
    elif suite == "controls":
        for obj in ("RMSE", "Logloss"):
            for count in (1, 4):
                cases.append(((512, 12, obj, "dense", 200, count, 0),
                              ["native", "callback", "multi", "schedule", "deadline", "trace"]))
            cases.append(((512, 12, obj, "dense", 1000, 1, 25),
                          ["native", "callback", "multi", "schedule", "trace"]))
        cases.append(((512, 12, "RMSE", "dense", 1000, 1, 0), ["trace", "budget"]))
        cases.append(((1000, 64, "RMSE", "sparse", 50, 1, 0), ["native", "callback"]))
    elif suite == "scale":
        for threads in (1, 4):
            cases.append(((5000, 32, "RMSE", "dense", 200, threads, 0),
                          ["native", "callback"] if threads == 1 else ["callback", "native"]))
        cases.append(((20000, 256, "RMSE", "dense", 10, 4, 0), ["native", "callback"]))
    else:
        raise ValueError(suite)
    for case, arms in cases:
        configure(case[5])
        data = fixture(*case[:4])
        for arm in arms:
            result = run(case, arm, data)
            result.update(block=block, suite=suite, affinity=proc.cpu_affinity())
            print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    parser.add_argument("--worker", type=int)
    parser.add_argument("--suite", choices=["aa", "paired", "controls", "scale"])
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--expect", default="0.1.65")
    args = parser.parse_args()
    if ct.__version__ != args.expect:
        raise RuntimeError("Unexpected CTBoost version")
    if args.worker is not None:
        worker(args.worker, args.suite)
        return
    if not args.out:
        parser.error("--out is required")
    meta = dict(build=ct.build_info(), python=platform.python_version(), numpy=np.__version__,
                os=platform.platform(), binary_sha256=hashlib.sha256(Path(ct._core.__file__).read_bytes()).hexdigest(),
                training_sha256=hashlib.sha256((Path(ct.__file__).parent/"training"/"_train_python.py").read_bytes()).hexdigest())
    print(ct.__file__, meta, flush=True)
    with args.out.open("x", encoding="utf-8") as file:
        print(json.dumps(meta), file=file, flush=True)
        for suite in ([args.suite] if args.suite else ["aa", "paired", "controls", "scale"]):
            for block in range(args.blocks if suite in ("aa", "paired") else 1):
                command = [sys.executable, "-B", __file__, "--worker", str(block), "--suite", suite, "--expect", args.expect]
                with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as child:
                    for line in child.stdout:
                        record = json.loads(line)
                        print(line.rstrip(), file=file, flush=True)
                        print(suite, block, record["rounds"], record["arm"], round(record["seconds"], 4),
                              record["pred"][:8], flush=True)
                    if child.wait():
                        raise RuntimeError("Benchmark process failed")


if __name__ == "__main__":
    main()
