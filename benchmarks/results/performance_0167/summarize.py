"""Verify the frozen screen and summarize paired development scores."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from statistics import mean, median

import numpy as np

from budget import ARMS, HERE, OLD, SEEDS, digest


def summarize(directory):
    frozen = directory / "limits.json"
    protocol = json.loads(frozen.read_bytes())
    limits = protocol["limits"]
    assert protocol["script"] == digest(HERE / "budget.py")
    assert len(limits) == 13
    raw = [json.loads(line) for line in (directory / "budget.jsonl").read_bytes().splitlines()]
    assert len(raw) == len(limits)*len(SEEDS)*len(ARMS)
    runs, matched, binaries = {}, {}, {}
    labels = {"old": "0.1.65", "new": "0.1.67", "cat": "0.1.67"}
    for row in raw:
        task, seed, arm = (row[k] for k in ("dataset", "seed", "arm"))
        assert row["limits_sha256"] == digest(frozen)
        assert row["budget_s"] == limits[task]["budget_s"]
        assert row["overrun"] == (row["elapsed_s"] > row["budget_s"])
        assert row["version"] == labels[arm.split("_")[0]]
        assert binaries.setdefault(row["version"], row["core"]) == row["core"]
        assert row["catboost"] == "1.2.10"
        if row["version"] == "0.1.65":
            assert row["core"] == protocol["old_core"]
        assert row["cap"] == (200 if arm.endswith("_A") else 1000)
        assert row["patience"] == (25 if arm.endswith("_A") else 50)
        assert 0 < row["retained"] <= row["completed"] <= row["cap"]
        assert np.isfinite(row["rmse"]) and row["rmse"] > 0
        assert (task, seed, arm) not in runs and seed in SEEDS and arm in ARMS
        runs[task, seed, arm] = row
        if not arm.startswith("cat_"):
            assert row["learning_rate"] == (.025 if arm == "new_E" else .05)
            key = task, seed, row["learning_rate"], row["retained"]
            assert matched.setdefault(key, row["prediction"]) == row["prediction"]
    tasks = sorted(limits)
    assert len(set(binaries.values())) == 2
    with gzip.open(OLD / "regression.jsonl.gz") as stream:
        historical = {(r["dataset"], r["seed"], r["library"], r["arm"]): r
                      for r in map(json.loads, stream)}
    for (task, seed, arm), row in runs.items():
        if arm == "new_E":
            continue
        library = "CatBoost" if arm.startswith("cat_") else "CTBoost"
        policy = "D_auto" if arm == "cat_auto" else arm.split("_")[1]
        previous = historical[task, seed, library, policy]
        assert row["learning_rate"] == previous["learning_rate"]
        if row["retained"] == previous["retained_rounds"]:
            assert row["prediction"] == previous["prediction_sha256"]
            assert row["rmse"] == previous["rmse"]
    sizes = Counter((r["arm"], r["overrun"]) for r in raw)
    groups = {}
    for arm in ARMS:
        rows = [r for r in raw if r["arm"] == arm]
        groups[arm] = dict(fits=len(rows), overruns=sizes[arm, True],
                           stopped_by_budget=sum(r["deadline_stop"] for r in rows),
                           median_completed=median(r["completed"] for r in rows),
                           median_retained=median(r["retained"] for r in rows),
                           median_seconds=median(r["elapsed_s"] for r in rows),
                           mean_development_rmse={t: mean(runs[t, s, arm]["rmse"] for s in SEEDS)
                                                  for t in tasks if not any(runs[t, s, arm]["overrun"] for s in SEEDS)})

    def paired(base, trial):
        a, b = [groups[k]["mean_development_rmse"] for k in (base, trial)]
        effect = {t: 100*(1-b[t]/a[t]) for t in tasks if t in a and t in b}
        diff = np.array(list(effect.values()))
        assert diff.size > 0
        draws = np.random.default_rng(167).choice(diff, size=(10000, diff.size))
        lo, hi = np.percentile(np.median(draws, axis=1), [2.5, 97.5])
        return dict(tasks=len(effect), median_reduction_pct=float(np.median(diff)),
                    interval=[float(lo), float(hi)], wins=int((diff > 0).sum()),
                    ties=int((diff == 0).sum()), losses=int((diff < 0).sum()),
                    worsened_over_two_pct=int((diff < -2).sum()), by_task_pct=effect)

    comparisons = {f"{a} to {b}": paired(a,b) for a,b in (
        ("old_A","new_A"), ("old_D","new_D"), ("new_A","new_D"), ("new_D","new_E"),
        ("cat_A","cat_D"), ("cat_A","cat_auto"), ("cat_D","new_D"), ("cat_auto","new_D"))}
    test = comparisons["new_D to new_E"]
    gate = (test["tasks"] == len(tasks) and test["median_reduction_pct"] >= 1
            and test["interval"][0] > 0 and test["worsened_over_two_pct"]/len(tasks) <= .2)
    checks = Counter()
    for t in tasks:
        for s in SEEDS:
            for cap in ("A", "D"):
                a, b = runs[t,s,"old_"+cap], runs[t,s,"new_"+cap]
                assert a["cpu"] == b["cpu"]
                if a["retained"] == b["retained"]:
                    checks["same_selected_round"] += 1
                    assert a["prediction"] == b["prediction"]
                    checks["same_prediction"] += 1
                checks["pairs"] += 1
    # Extra evidence about actual splits and stopping loss in the original screen.
    original = Counter()
    for t in tasks:
        for s in SEEDS:
            a, d = (historical[t, s, "CTBoost", arm] for arm in ("A", "D"))
            original["pairs"] += 1
            original["more_split_trees"] += int(d["split_trees"] > a["split_trees"])
            original["lower_stop_loss"] += int(d["stop_history"][-1] < a["stop_history"][-1])
            original["extra_root_only"] += d["root_only"] - a["root_only"]
            original["extra_split_trees"] += d["split_trees"] - a["split_trees"]
    return dict(records=len(raw), original_budget_evidence=dict(original), matched_checks=dict(checks),
                half_rate_advances=bool(gate), arms=groups, comparisons=comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=HERE)
    directory = parser.parse_args().directory
    result = summarize(directory)
    (directory / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n",
                                            encoding="utf-8", newline="\n")
