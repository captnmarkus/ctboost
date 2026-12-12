"""Recheck fixed-round parity and paired latency on the deadline-study builds."""
import json
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent


def read(name, size):
    rows = [json.loads(line) for line in (HERE / name).read_bytes().splitlines()]
    assert len(rows) == size
    return rows


def check():
    modules = {}
    for row in read("budget.jsonl", 312):
        assert modules.setdefault(row["version"], row["core"]) == row["core"]
    assert len(set(modules.values())) == 2
    builds = {"tag": modules["0.1.65"], "staged": modules["0.1.67"]}
    names = {"baseline": "tag", "candidate": "staged"}

    seen, fixed = set(), {}
    for row in read("verify.jsonl", 156):
        assert row["binary"] == builds[names[row["variant"]]]
        case = tuple(row[k] for k in ("n", "width", "objective", "kind", "rounds",
                                      "threads", "patience", "arm"))
        index = case, row["block"], row["variant"]
        assert index not in seen and row["block"] in range(6)
        seen.add(index)
        if row["arm"] != "budget":
            hashes = tuple(row[k] for k in ("pred", "loss", "eval", "best", "retained", "compiler"))
            assert fixed.setdefault(case, hashes) == hashes
    assert len(fixed) == 12 and len({case for case, _, _ in seen}) == 13

    seen, mixed = set(), {}
    for row in read("parity.jsonl", 16):
        assert row["module_sha256"] == builds[row["variant"]]
        index = row["case"], row["variant"]
        assert index not in seen
        seen.add(index)
        hashes = row["state"], row["stages"]
        assert mixed.setdefault(row["case"], hashes) == hashes
    assert len(mixed) == 8

    # Keep the same process-paired bootstrap and peak-memory aggregation as 1B.
    study = runpy.run_path(str(HERE.parent / "performance_0166" / "summarize.py"))

    def key(row):
        return f'{row["rounds"]}/{row["consume"]}'

    prefixes = {}

    def compare(name, samples, controls=False):
        cases = 4 if controls else 8
        rows = read(name, cases * 12)
        for row in rows:
            assert row["samples"] == samples and row["block"] in range(6)
            assert row["module_sha256"] == builds[row["variant"]]
            rounds = row["rounds"]
            assert (rounds, row["input"]) in ((40, "raw"), (200, "pool"))
            assert row["consume"] in ((1, "final") if controls else (1, 10, rounds, "final"))
            assert prefixes.setdefault(rounds, row["stages_sha256"]) == row["stages_sha256"]
            assert 0 < row["median_ms"] <= row["p95_ms"]
        result = {metric: study["compare"](rows, "tag", ["staged"], key, metric, 6)["staged"]["cases"]
                  for metric in ("median_ms", "p95_ms")}
        assert len(result["p95_ms"]) == cases
        result["median_peak_mib"] = study["memory"](rows)
        return result

    controls = read("interleaved.jsonl", 144)
    predictions = {}
    for row in controls:
        version = "tag" if row["variant"] == "duplicate" else row["variant"]
        assert row["module_sha256"] == builds[version]
        assert row["case"] in ("40/1", "40/final", "200/1", "200/final")
        assert predictions.setdefault(row["case"], row["prediction"]) == row["prediction"]
        assert row["samples"] == 1536 and row["block"] in range(12)
        assert 0 < row["median_ms"] <= row["p95_ms"] and row["cycles_per_call"] > 0
    interleaved = {
        metric: study["compare"](controls, "tag", ["duplicate", "staged"],
                                 lambda r: r["case"], metric, 12)
        for metric in ("median_ms", "p95_ms", "cycles_per_call")
    }
    return dict(main=compare("tails.jsonl", 1000), repeat=compare("repeat.jsonl", 4096, True),
                interleaved=interleaved)


if __name__ == "__main__":
    print(json.dumps(check(), indent=2, allow_nan=False))
