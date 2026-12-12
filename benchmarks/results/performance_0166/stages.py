"""Verify every staged output, then measure warmed requests in fresh processes."""
import argparse
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter_ns


def measure(variant, controls):
    import ctboost as ct
    import numpy as np
    import psutil

    psutil.Process().cpu_affinity([6])
    core = Path(ct._core.__file__).resolve()
    assert core.parent.parent == Path(os.environ["PYTHONPATH"]).resolve()
    assert hasattr(ct._core, "_StagedPrediction") == (variant == "staged")
    digest = hashlib.sha256(core.read_bytes()).hexdigest()
    rng = np.random.default_rng(165)
    x = rng.normal(size=(640, 8)).astype(np.float32)
    y = (2 * x[:, 0] - x[:, 1] + (x[:, 2] > 0)).astype(np.float32)
    raw = x[512:]
    for rounds in (40, 200):
        model = ct.train(x[:512], dict(objective="RMSE", max_depth=3, alpha=1., random_seed=165),
                         label=y[:512], num_boost_round=rounds)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "stages.ctb"
            model.save_model(path, model_format="json")
            size = path.stat().st_size
            restored = ct.load_model(path)
        # One raw request and one caller-prepared Pool. Validate both model forms.
        for data, kind in [(raw, "raw"), (ct.Pool(raw), "pool")]:
            reference = [model.predict(data, num_iteration=i) for i in range(1, rounds+1)]
            for candidate in (model, restored):
                seen = 0
                for pred, expected in zip(candidate.staged_predict(data), reference, strict=True):
                    assert pred.shape == expected.shape and pred.dtype == expected.dtype
                    assert pred.tobytes() == expected.tobytes()
                    seen += 1
                assert seen == rounds
            stages_hash = hashlib.sha256(b"".join(v.tobytes() for v in reference)).hexdigest()
            if (rounds == 40) != (kind == "raw"):
                continue
            current = model if kind == "raw" else restored

            def call(count):
                if not count:
                    return current.predict(data)
                for value in islice(current.staged_predict(data), count):
                    pass
                return value

            counts = [1, 0] if controls else [1, 10, rounds, 0]
            samples = {k: [] for k in counts}
            for k in counts:
                for _ in range(3):
                    call(k)
            for block in range(8):
                start_index = block % len(counts)
                order = counts[start_index:] + counts[:start_index]
                if block >= 4:
                    order.reverse()
                for k in order:
                    repeats = 125 if k in (0, 1) else 32 if k == 10 else 16 if k == 40 else 2
                    if controls:
                        repeats = 512
                    for _ in range(repeats):
                        start = perf_counter_ns()
                        call(k)
                        samples[k].append(perf_counter_ns() - start)
            for k, times in samples.items():
                print(json.dumps(dict(variant=variant, module_sha256=digest, rounds=rounds,
                                      input=kind, saved_bytes=size, stages_sha256=stages_hash,
                                      consume=k or "final", samples=len(times),
                                      median_ms=np.median(times)/1e6, p95_ms=np.percentile(times, 95)/1e6,
                                      block_ms=(np.median(np.array(times).reshape(8, -1), axis=1)/1e6).tolist(),
                                      process_peak_mib=psutil.Process().memory_info().peak_wset / 2**20)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--child")
    parser.add_argument("--controls", action="store_true")
    args = parser.parse_args()
    if args.child:
        measure(args.child, args.controls)
        return
    if not (args.out and args.root):
        parser.error("--root and --out are required")
    reference = {}
    with args.out.open("x", encoding="utf-8") as file:
        for i, order in enumerate(("AB", "BA", "BA", "AB", "AB", "BA")):
            for tag in order:
                variant = "both" if tag == "A" else "staged"
                env = dict(os.environ, PYTHONPATH=str((args.root / variant).resolve()), PYTHONNOUSERSITE="1",
                           CTBOOST_HIST_THREADS="1", CTBOOST_NODE_HIST_THREADS="1")
                command = [sys.executable, "-B", __file__, "--child", variant]
                if args.controls:
                    command.append("--controls")
                result = subprocess.run(command,
                                        capture_output=True, text=True, env=env)
                if result.returncode:
                    raise RuntimeError(result.stderr)
                rows = [json.loads(line) for line in result.stdout.splitlines()]
                assert len(rows) == (4 if args.controls else 8)
                for row in rows:
                    assert reference.setdefault(row["rounds"], row["stages_sha256"]) == row["stages_sha256"]
                    print(json.dumps(dict(row, block=i)), file=file, flush=True)
                print(i, variant, [round(r["median_ms"], 3) for r in rows], flush=True)


if __name__ == "__main__":
    main()
