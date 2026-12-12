"""Separate, instrumented attribution runs on the released Python-controlled fit."""
import cProfile
import json
import os
import pstats
import re
import subprocess
import sys
import time
from pathlib import Path

from training import ct, fixture, psutil


def profile(n, m, rounds):
    psutil.Process().cpu_affinity([6])
    os.environ["CTBOOST_HIST_THREADS"] = os.environ["CTBOOST_NODE_HIST_THREADS"] = "1"
    train, valid = fixture(n, m, "RMSE", "dense")
    settings = dict(objective="RMSE", max_depth=4, alpha=.05, learning_rate=.05,
                    random_seed=17, bootstrap_type="Bernoulli", subsample=.8)
    profiler = cProfile.Profile()
    start = time.perf_counter()
    model = profiler.runcall(ct.train, train, settings, num_boost_round=rounds,
                             eval_set=valid, callbacks=[lambda env: False])
    elapsed = time.perf_counter() - start
    cpu = pstats.Stats(profiler)
    scopes = {}
    for (file, _, name), (cc, nc, tt, cumulative, _) in cpu.stats.items():
        key = Path(file).name + ":" + name
        if name in ("_clone_pool", "_set_training_metadata", "_predict_raw", "_evaluate_metric_from_inputs") or (
                "fit" in name.lower() and file == "~"):
            scopes[key] = {"calls": nc, "inclusive_ms": round(cumulative*1000, 3)}
    print(json.dumps(dict(n=n, width=m, rounds=rounds, seconds=elapsed,
                          last_loss=model.loss_history[-1], scopes=scopes)))


if __name__ == "__main__":
    if len(sys.argv) > 2:
        profile(*map(int, sys.argv[1:]))
    else:
        results = []
        for args in ((512, 12, 1000), (5000, 32, 200)):
            env = dict(os.environ, CTBOOST_PROFILE="1")
            sub = subprocess.run([sys.executable, "-B", __file__, *map(str, args)],
                                 capture_output=True, check=True, env=env)
            out = json.loads(sub.stdout)
            log = sub.stderr.decode("utf-8", "replace")
            fits = re.findall(r"fit_summary hist_build_ms=([\d.]+) total_fit_ms=([\d.]+)", log)
            iterations = re.findall(r"iteration iteration=.*? total_ms=([\d.]+)", log)
            assert len(fits) == len(iterations) == args[2]
            out["train_quantization_ms"] = sum(float(h) for h, _ in fits)
            out["native_fit_ms"] = sum(float(t) for _, t in fits)
            out["native_iteration_ms"] = sum(map(float, iterations))
            results.append(out)
            print(out)
        Path(sys.argv[1]).write_text(json.dumps(results, indent=2)+"\n", encoding="utf-8")
