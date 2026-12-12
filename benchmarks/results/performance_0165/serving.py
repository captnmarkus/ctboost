"""CTBoost 0.1.65 CPU serving checks. Timings only run with --time."""
import argparse
from functools import partial
from hashlib import sha256
from itertools import islice
import json
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter_ns

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import ctboost as ct
import numpy as np
import pandas as pd
import psutil

HERE = Path(__file__).resolve().parent
SEED = 165
BATCHES = (1, 64, 999, 1000, 4096)
PARAMS = dict(objective="RMSE", max_depth=3, alpha=1.0, random_seed=SEED)
LEVELS = [f"level{i}" for i in range(8)]


def check(got, expected):
    a, b = np.asarray(got), np.asarray(expected)
    if a.shape != b.shape or a.dtype != b.dtype or a.tobytes() != b.tobytes() or not np.isfinite(a).all():
        raise AssertionError("prediction parity or finiteness failure")
    return sha256(a.tobytes()).hexdigest()


def models(X, y, rounds):
    model = ct.train(X, PARAMS.copy(), label=y.astype(np.float32), num_boost_round=rounds)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.ctb"
        model.save_model(path, model_format="json")
        restored = ct.Booster.load_model(path)
    return {"fresh": model, "reload": restored}


def consume(model, data, count):
    for prediction in islice(model.staged_predict(data), count):
        pass
    return prediction


def staged(rng, smoke, checks):
    rounds = 12 if smoke else 40
    X = rng.normal(size=(640, 8)).astype(np.float32)
    y = 2 * X[:, 0] - X[:, 1] + (X[:, 2] > 0)
    pair = models(X[:512], y[:512], rounds)
    query = X[512:]
    reference = [pair["fresh"].predict(query, num_iteration=i) for i in range(1, rounds + 1)]
    checks["1B"] = {"rounds": rounds, "rows": len(query), "prefixes": []}
    for state, model in pair.items():
        stages = list(model.staged_predict(query))
        if len(stages) != rounds:
            raise AssertionError("wrong number of stages")
        for i, pred in enumerate(stages, 1):
            check(model.predict(query, num_iteration=i), reference[i - 1])
            digest = check(pred, reference[i - 1])
            if state == "fresh":
                checks["1B"]["prefixes"].append(digest)
        check(model.predict(query), reference[-1])
        calls = {key: partial(consume, model, query, k)
                 for key, k in (("first", 1), ("ten", 10), ("all", rounds))}
        calls["final"] = partial(model.predict, query)
        yield "1B", state, len(query), calls


def frame(raw, numeric, levels):
    cols = {f"cat{i}": pd.Categorical(values, categories=levels)
            for i, values in enumerate(raw.T)}
    return pd.DataFrame(dict(cols, x=numeric))


def categorical(rng, smoke, checks):
    # Inferred categoricals, no explicit FeaturePipeline. Numeric reference
    # codes use training positions, with missing and unknown both mapped to -1.
    codes = rng.integers(0, len(LEVELS), (512, 4))
    x = rng.normal(size=len(codes)).astype(np.float32)
    X = frame(np.asarray(LEVELS)[codes], x, LEVELS)
    pair = models(X, codes @ [5, -3, 2, 1] + x, 4 if smoke else 16)
    checks["1D"] = {}
    lookup = {name: i for i, name in enumerate(LEVELS)}
    subset = [LEVELS[i] for i in (6, 3, 0, 4)]
    for n in ((1, 64) if smoke else BATCHES):
        raw = rng.choice(subset, (n, 4)).astype(object)
        raw[::7, 0] = None
        raw[0, 1:] = subset[:3]
        numeric = rng.normal(size=n).astype(np.float32)
        manual = np.asarray([[lookup.get(v, -1) for v in row] for row in raw], dtype=np.float32)
        expected = pair["fresh"].predict(np.column_stack([manual, numeric]))
        unseen = raw.copy()
        unseen[::7, 0] = "unseen"
        queries = {
            "identical": frame(raw, numeric, LEVELS),
            "permuted": frame(raw, numeric, LEVELS[::-1]),
            "subset": frame(raw, numeric, subset),
            "unseen": frame(unseen, numeric, LEVELS + ["unseen"]),
        }
        for state, model in pair.items():
            for data in queries.values():
                checks["1D"][str(n)] = check(model.predict(data), expected)
            yield "1D", state, n, {key: partial(model.predict, data) for key, data in queries.items()}


def measure(calls):
    # Eight blocks, each case occupies every position twice. Target 1,000
    # observations per case, reducing all four equally on slower workloads.
    names = list(calls)
    orders = [names[i:] + names[:i] for i in range(4)]
    orders += [row[::-1] for row in orders[::-1]]
    samples = {key: [] for key in names}
    for fn in calls.values():
        for _ in range(3):
            fn()
    start = perf_counter_ns()
    for _ in range(6):
        for fn in calls.values():
            fn()
    cost = max(1, (perf_counter_ns() - start) // 6)
    count = max(1, min(125, int(6e9 / cost / 8)))
    for order in orders:
        for key in order:
            fn = calls[key]
            block = []
            for _ in range(count):
                start = perf_counter_ns()
                fn()
                block.append(perf_counter_ns() - start)
            samples[key].append(block)
    result = {}
    for key, blocks in samples.items():
        ms = np.asarray(blocks) / 1e6
        result[key] = dict(n=ms.size, median_ms=float(np.median(ms)),
                           p95_ms=float(np.percentile(ms, 95)),
                           block_medians_ms=np.median(ms, axis=1).tolist())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke", action="store_true", help="small validation only, no JSON")
    modes.add_argument("--time", action="store_true", help="validate all cases, then time warm calls")
    parser.add_argument("--cpu", type=int, help="optionally pin this process to a logical CPU")
    args = parser.parse_args()
    process = psutil.Process()
    if args.cpu is not None:
        process.cpu_affinity([args.cpu])
    native = Path(ct._core.__file__).resolve()
    if ct.__version__ != "0.1.65" or not native.is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError(f"Expected a venv-installed CTBoost 0.1.65 wheel, got {ct.__version__} at {native}")
    report = dict(python=sys.version, runtime=native.name, core_sha256=sha256(native.read_bytes()).hexdigest(),
                  ctboost=ct.__version__, pandas=pd.__version__, numpy=np.__version__, seed=SEED,
                  cpu_affinity=process.cpu_affinity(), validation={})
    rng = np.random.default_rng(SEED)
    groups = list(staged(rng, args.smoke, report["validation"]))
    groups += list(categorical(rng, args.smoke, report["validation"]))
    print(f"Validated {len(groups)} groups, fresh and reloaded. {native}", flush=True)
    if args.smoke:
        return
    if args.time:
        report["warm_calls"] = [
            dict(case=case, model=state, rows=n, stats=measure(calls))
            for case, state, n, calls in groups
        ]
    path = HERE / ("serving.json" if args.time else "serving.validation.json")
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
