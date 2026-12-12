"""Inspect CPU tree profiles on the public wheel separately from timed fits."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from training import ct, fixture, psutil


def collect(n, width, rounds):
    assert ct.__version__ == "0.1.65"
    psutil.Process().cpu_affinity([6])
    train, valid = fixture(n, width, "RMSE", "dense")
    settings = dict(objective="RMSE", max_depth=4, alpha=.05, learning_rate=.05,
                    random_seed=17, bootstrap_type="Bernoulli", subsample=.8, task_type="CPU")
    model = ct.train(train, settings, num_boost_round=rounds, eval_set=valid)
    trees = model._handle.export_state()["trees"]
    print(json.dumps(dict(n=n, width=width, rounds=rounds, trees=len(trees),
                          internal_nodes=sum(not node["is_leaf"] for tree in trees for node in tree["nodes"]))))


def profile(n, width, rounds):
    env = dict(os.environ, CTBOOST_PROFILE="1", CTBOOST_HIST_THREADS="1", CTBOOST_NODE_HIST_THREADS="1")
    child = subprocess.run([sys.executable, "-B", __file__, str(n), str(width), str(rounds)],
                           env=env, capture_output=True, check=True, text=True)
    data = json.loads(child.stdout)
    log = child.stderr
    bins = int(re.search(r"hist_build rows=\d+ cols=\d+ total_bins=(\d+)", log)[1])
    fit = re.search(r"fit_summary hist_build_ms=([\d.]+) total_fit_ms=([\d.]+)", log)
    hist = re.findall(r"node_hist .*?elapsed_ms=([\d.]+)", log)
    trees = re.findall(r"iteration iteration=.*?tree_ms=([\d.]+)", log)
    assert len(trees) == rounds
    data.update(total_bins=bins, bytes_per_full_copy=3*8*bins,
                node_hist_records=len(hist), node_search_records=log.count("node_search depth="),
                node_hist_ms=sum(map(float, hist)), tree_ms=sum(map(float, trees)),
                quantize_ms=float(fit[1]), fit_ms=float(fit[2]))
    return data


if __name__ == "__main__":
    if len(sys.argv) > 2:
        collect(*map(int, sys.argv[1:]))
    else:
        results = [profile(5000, 32, 30), profile(20000, 256, 10)]
        Path(sys.argv[1]).write_text(json.dumps(results, indent=2)+"\n", encoding="utf-8")
        print(results)
