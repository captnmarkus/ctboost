"""Verify the stored measurements and recreate summary.json in this directory."""
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median, mean

import numpy as np

HERE = Path(__file__).resolve().parent
KEYS = ("n", "width", "objective", "kind", "rounds", "threads", "patience", "arm")
PARITY = ("pred", "loss", "eval", "best", "retained")


def rows(name):
    path = HERE / name
    raw = path.read_bytes() if path.exists() else gzip.decompress(path.with_suffix(".jsonl.gz").read_bytes())
    return [json.loads(line) for line in raw.splitlines()]


def key(row, fields):
    return tuple(row[k] for k in fields)


def interval(x, func):
    # Resample independent blocks or datasets together with their matched controls.
    rng = np.random.default_rng(165)
    samples = rng.choice(x, size=(10000, len(x)), replace=True)
    return np.percentile(func(samples, axis=1), [2.5, 97.5]).tolist()


def wheel_checks(wheel):
    results = {}
    for rounds in (50, 200, 1000):
        group = [r for r in wheel if r["suite"] == "paired" and r["rounds"] == rounds]
        assert len(group) == 20 and len({key(r, PARITY) for r in group}) == 1
        results[rounds] = {arm: median(r["seconds"] for r in group if r["arm"] == arm)
                           for arm in ("native", "callback")}
    trace, = [r["round_ms"] for r in wheel if r["arm"] == "trace" and r["rounds"] == 1000
              and not r["patience"]]
    aa = [r for r in wheel if r["suite"] == "aa"]
    assert len({key(r, PARITY) for r in aa}) == 1
    aa_ratio = [mean(r["seconds"] for r in aa if r["arm"] == "native" and r["block"] == i) /
                mean(r["seconds"] for r in aa if r["arm"] == "aa" and r["block"] == i)
                for i in range(5)]
    return dict(paired_median_sec=results, aa_block_ratios=aa_ratio,
                trace_100_round_medians_ms=[median(trace[i:i+100]) for i in range(0, 1000, 100)],
                trace_ms_rounds_2_to_21=median(trace[1:21]), trace_ms_last_20=median(trace[-20:]))


def comparison(wheel, measured):
    reference = {key(r, KEYS): key(r, PARITY) for r in wheel}
    groups = defaultdict(list)
    budget = defaultdict(list)
    for row in measured:
        if row["arm"] == "budget":
            budget[row["variant"]].append(row)
            continue
        case = key(row, KEYS)
        assert reference[case] == key(row, PARITY), case
        groups[case].append(row)
    assert len(groups) == 12
    result = []
    targets = []
    for case, group in groups.items():
        assert len(group) == 12 and len({r["compiler"] for r in group}) == 1
        pairs = {(r["block"], r["variant"]): r for r in group}
        a, b = [np.array([pairs[i, variant]["seconds"] for i in range(6)])
                for variant in ("baseline", "candidate")]
        log_ratios = np.log(a / b)
        factor = np.exp(log_ratios.mean())
        if group[0]["arm"] != "native" and group[0]["kind"] == "dense":
            targets.append(log_ratios)
        result.append(dict(zip(KEYS, case), retained=group[0]["retained"],
                           baseline_median_s=median(a), candidate_median_s=median(b),
                           paired_speedup=factor, paired_saving_pct=100*(1-1/factor),
                           speedup_95=np.exp(interval(log_ratios, np.mean)).tolist(),
                           faster_pairs=int((a > b).sum())))
    peaks = {variant: [max(r["process_peak_mib"] for r in measured
                           if r["variant"] == variant and r["block"] == i) for i in range(6)]
             for variant in ("baseline", "candidate")}
    # All cases in a block share a process. Resample blocks, never individual fits.
    pooled = np.mean(targets, axis=0)
    deadlines = {}
    for variant, group in budget.items():
        assert sorted(r["block"] for r in group) == list(range(6))
        deadlines[variant] = {field: median(r[field] for r in group)
                              for field in ("executed", "seconds", "last_eval")}
    return dict(cases=result, process_peak_mib=peaks, budget_medians=deadlines,
                target_speedup=np.exp(pooled.mean()),
                target_95=np.exp(interval(pooled, np.mean)).tolist())


def native_controls(wheel, measured):
    reference = {key(r, KEYS): key(r, PARITY) for r in wheel}
    binaries = {r["variant"]: r["binary"] for r in measured}
    samples = defaultdict(list)
    for batch in rows("controls.jsonl"):
        variant = batch["variant"]
        assert batch["binary"] == binaries[variant]
        fits = batch["rows"]
        n = fits[0]["n"]
        assert len(fits) == (4 if n == 512 else 1)
        for r in fits:
            assert r["n"] == n and r["arm"] == "native"
            assert reference[key(r, KEYS)] == key(r, PARITY)
        samples[n, batch["block"], variant].append(
            (mean(r["seconds"] for r in fits), batch["cpu_with_checks_s"] / len(fits)))
    result = {}
    for n in (512, 5000):
        x = np.array([[samples[n, i, v] for i in range(8)] for v in ("baseline", "candidate")])
        assert x.shape == (2, 8, 2, 2)
        a, b = x.mean(axis=2)
        ratios = np.log(a / b)
        result[n] = dict(baseline_s=median(a[:, 0]), candidate_s=median(b[:, 0]),
                         paired_speedup=np.exp(ratios[:, 0].mean()),
                         speedup_95=np.exp(interval(ratios[:, 0], np.mean)).tolist(),
                         CPU_speedup_with_checks=np.exp(ratios[:, 1].mean()),
                         faster_blocks=int((a[:, 0] > b[:, 0]).sum()))
    return result


def regression(wheel_sha):
    data = rows("regression.jsonl")
    script = hashlib.sha256((HERE / "regression.py").read_bytes()).hexdigest()
    roles = json.loads((HERE / "verification.json").read_bytes())
    tasks = sorted(roles)
    assert len(data) == 273 and len(tasks) == 13
    by_key = {}
    for r in data:
        checksum = r.pop("row_sha256")
        raw = json.dumps(r, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        assert checksum == hashlib.sha256(raw).hexdigest() and r["status"] == "ok"
        assert r["protocol"]["script_sha256"] == script
        assert r["protocol"]["ct_core_sha256"] == wheel_sha
        assert {k: v["sha256"] for k, v in r["inputs"]["roles"].items()} == roles[r["dataset"]]["roles"]
        by_key[r["library"] + "_" + r["arm"], r["dataset"], r["seed"]] = r

    def averages(label, field):
        return np.array([mean(by_key[label, name, seed][field] for seed in (0, 17, 43)) for name in tasks])

    def contrast(base, trial):
        change = 100 * (1 - averages(trial, "rmse") / averages(base, "rmse"))
        costs = averages(trial, "fit_s") / averages(base, "fit_s")
        return dict(median_reduction_pct=median(change), median_95=interval(change, np.median),
                    wins=int((change > 0).sum()), ties=int((change == 0).sum()),
                    losses=int((change < 0).sum()), median_fit_ratio=median(costs),
                    reduction_pct=dict(zip(tasks, change)))

    archive = json.loads((HERE.parent / "four_model_development_20261117.json").read_bytes())
    old = {r["dataset"]: r["models"] for r in archive["tasks"] if r["problem"] == "regression"}
    replay = {}
    for lib in ("CTBoost", "CatBoost"):
        pairs = [(old[t][lib.lower()], by_key[lib + "_A", t, 0]) for t in tasks]
        replay[lib] = dict(same_hash=sum(a["prediction_sha256"] == b["prediction_sha256"] for a, b in pairs),
                           same_round=sum(a["selected_rounds"] == b["selected_round"] for a, b in pairs),
                           max_relative_rmse_difference=max(abs(a["error"]/b["rmse"]-1) for a, b in pairs))
    arms = {}
    for label in sorted({k[0] for k in by_key}):
        fits = [r for k, r in by_key.items() if k[0] == label]
        assert len(fits) == 39
        arms[label] = dict(mean_rmse=dict(zip(tasks, averages(label, "rmse"))),
                           median_selected_round=median(r["selected_round"] for r in fits),
                           reached_cap=sum(r["reached_cap"] for r in fits),
                           retained=sum(r["retained_rounds"] for r in fits),
                           root_only=sum(r["root_only"] for r in fits))
    contrasts = [(lib + "_A", lib + "_" + arm) for lib, arms_ in
                 (("CTBoost", ("B", "C", "D")), ("CatBoost", ("D", "D_auto"))) for arm in arms_]
    contrasts += [("CTBoost_B", "CTBoost_D"), ("CTBoost_C", "CTBoost_D"),
                  ("CatBoost_A", "CTBoost_A"), ("CatBoost_D", "CTBoost_D"),
                  ("CatBoost_D_auto", "CTBoost_D")]
    return dict(replay=replay, arms=arms, comparisons={a+" to "+b: contrast(a, b) for a, b in contrasts})


if __name__ == "__main__":
    meta, *wheel = rows("wheel.jsonl")
    measured = rows("comparison.jsonl")
    report = dict(wheel=wheel_checks(wheel), regression=regression(meta["binary_sha256"]),
                  pilot=comparison(wheel, rows("pilot.jsonl")),
                  comparison=comparison(wheel, measured), native_controls=native_controls(wheel, measured))
    assert len(report["comparison"]["budget_medians"]) == 2
    (HERE / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n",
                                       encoding="utf-8", newline="\n")
