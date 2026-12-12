"""Verify the stored hashes and derive time ratios and paired confidence intervals."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def read(name, count):
    data = [json.loads(line) for line in (HERE / (name + ".jsonl")).read_bytes().splitlines()]
    assert len(data) == count
    return data


def estimate(log_ratios):
    # A worker measures several cases. The bootstrap unit is the process block.
    rng = np.random.default_rng(166)
    draws = rng.choice(log_ratios, size=(10000, len(log_ratios)))
    return dict(speedup=float(np.exp(log_ratios.mean())),
                saving_pct=float(100*(1-np.exp(-log_ratios.mean()))),
                interval=np.exp(np.percentile(draws.mean(axis=1), [2.5, 97.5])).tolist(),
                faster_blocks=int((log_ratios > 0).sum()))


def compare(rows, baseline, trials, key, metric, blocks):
    cases = defaultdict(dict)
    for row in rows:
        case = key(row)
        idx = row["variant"], row["block"]
        assert idx not in cases[case]
        cases[case][idx] = row[metric]
    summary = {}
    for trial in trials:
        by_case = {}
        deltas = []
        for case, values in cases.items():
            a, b = [np.array([values[label, i] for i in range(blocks)]) for label in (baseline, trial)]
            delta = np.log(a/b)
            by_case[case] = dict(before=float(np.median(a)), after=float(np.median(b)), **estimate(delta))
            deltas.append(delta)
        summary[trial] = dict(cases=by_case, pooled=estimate(np.mean(deltas, axis=0)))
    return summary


def memory(rows):
    peaks = defaultdict(dict)
    for r in rows:
        group, i = r["variant"], r["block"]
        peaks[group][i] = max(peaks[group].get(i, 0), r["process_peak_mib"])
    return {k: float(np.median(list(v.values()))) for k, v in peaks.items()}


def build():
    probes, experiments, confirmed = read("probes", 8), read("histograms", 128), read("confirm", 64)
    stages, controls = read("stages", 96), read("tail_controls", 48)
    pilot = read("pilot_stages", 96) if (HERE / "pilot_stages.jsonl").exists() else []
    parity = read("parity", 16)
    binaries, models, prefixes, mixed = {}, {}, {}, {}
    for r in probes + experiments + confirmed + stages + controls + parity:
        assert binaries.setdefault(r["variant"], r["module_sha256"]) == r["module_sha256"]
    assert len(set(binaries.values())) == len(binaries) == 8
    for r in probes + experiments + confirmed:
        hashes = r["state"], r["prediction"], r["splits"]
        assert models.setdefault(r["n"], hashes) == hashes
    assert len(models) == 4
    for r in stages + pilot + controls:
        assert prefixes.setdefault(r["rounds"], r["stages_sha256"]) == r["stages_sha256"]
    for r in parity:
        hashes = r["state"], r["stages"]
        assert mixed.setdefault(r["case"], hashes) == hashes
    assert len(mixed) == 8
    copies = {}
    for r in probes:
        sites = r["storage"]
        assert sites["root"]["visits"] == r["rounds"]
        assert sites["direct"]["visits"] == r["splits"]
        assert sites["child"]["visits"] == 2*r["splits"]
        totals = {k: sum(item[k] for item in sites.values())
                  for k in ("visits", "copies", "copied_arrays", "copied_payload_bytes")}
        if r["variant"] == "probe_new":
            assert totals["copies"] == totals["copied_payload_bytes"] == 0
        else:
            assert totals["copies"] == totals["visits"]
            copies[str(r["n"])] = totals

    def training_key(r):
        return f'{r["n"]}x{r["width"]}'

    def predictions(data):
        def stage_key(r):
            return f'{r["rounds"]}/{r["consume"]}'
        return {k: compare(data, "both", ["staged"], stage_key, k, 6)["staged"]["cases"]
                for k in ("median_ms", "p95_ms")}

    return dict(modules=binaries, copies=copies, matched_mixed_cases=sorted(mixed),
                training_seconds=compare(experiments, "baseline", ["borrow", "move", "both"],
                                         training_key, "seconds", 8),
                confirmation_seconds=compare(confirmed, "tag", ["staged"], training_key, "seconds", 8)["staged"],
                staged=predictions(stages), controls=predictions(controls),
                pilot=predictions(pilot) if pilot else None,
                median_peak_mib=dict(training=memory(experiments), confirm=memory(confirmed),
                                     staged=memory(stages), controls=memory(controls)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=HERE)
    HERE = parser.parse_args().directory.resolve()
    (HERE / "summary.json").write_text(json.dumps(build(), indent=2, allow_nan=False)+"\n",
                                       encoding="utf-8", newline="\n")
