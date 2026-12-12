"""Windows diagnostic for first-stage and final-call latency under varying load."""
import argparse
from contextlib import ExitStack
import ctypes
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from time import perf_counter_ns


def worker():
    import ctboost as ct
    import numpy as np
    import psutil

    psutil.Process().cpu_affinity([6])
    core = Path(ct._core.__file__).resolve()
    assert core.parent.parent == Path(os.environ["PYTHONPATH"]).resolve()
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentThread.restype = ctypes.c_void_p
    handle = ctypes.c_void_p(kernel.GetCurrentThread())
    cycles = ctypes.c_uint64()

    def clock():
        if not kernel.QueryThreadCycleTime(handle, ctypes.byref(cycles)):
            raise ctypes.WinError(ctypes.get_last_error())
        return cycles.value

    rng = np.random.default_rng(165)
    x = rng.normal(size=(640, 8)).astype(np.float32)
    y = (2 * x[:, 0] - x[:, 1] + (x[:, 2] > 0)).astype(np.float32)
    tests = []
    for rounds in (40, 200):
        model = ct.train(x[:512], dict(objective="RMSE", max_depth=3, alpha=1., random_seed=165),
                         label=y[:512], num_boost_round=rounds)
        data = x[512:]
        if rounds == 200:
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "stages.ctb"
                model.save_model(path, model_format="json")
                model = ct.load_model(path)
            data = ct.Pool(data)
        tests.extend([lambda m=model, d=data: next(m.staged_predict(d)),
                      lambda m=model, d=data: m.predict(d)])
    reference = [hashlib.sha256(call().tobytes()).hexdigest() for call in tests]
    for call in tests:
        for _ in range(16):
            call()
    print(json.dumps([hashlib.sha256(core.read_bytes()).hexdigest(), reference]), flush=True)
    for line in sys.stdin:
        call = tests[int(line)]
        call()  # Warm up on each handoff, outside both clocks.
        times = []
        before = clock()
        for _ in range(64):
            start = perf_counter_ns()
            call()
            times.append(perf_counter_ns() - start)
        print(json.dumps([clock() - before, times]), flush=True)


def run(root, out):
    import numpy as np

    rng = random.Random(167)
    variants = ["tag", "duplicate", "staged"]
    reference = None
    with out.open("x", encoding="utf-8", newline="\n") as file:
        for block in range(12):
            with ExitStack() as stack:
                workers, binaries = {}, {}
                for variant in list(itertools.permutations(variants))[block % 6]:
                    folder = root / ("tag" if variant == "duplicate" else variant)
                    env = dict(os.environ, PYTHONPATH=str(folder.resolve()), PYTHONNOUSERSITE="1",
                               CTBOOST_HIST_THREADS="1", CTBOOST_NODE_HIST_THREADS="1")
                    proc = stack.enter_context(subprocess.Popen(
                        [sys.executable, "-B", __file__, "--worker"], env=env, text=True,
                        stdin=subprocess.PIPE, stdout=subprocess.PIPE))
                    workers[variant] = proc
                    binaries[variant], hashes = json.loads(proc.stdout.readline())
                    if reference is None:
                        reference = hashes
                    assert reference == hashes
                assert binaries["tag"] == binaries["duplicate"] != binaries["staged"]
                for index, case in enumerate(("40/1", "40/final", "200/1", "200/final")):
                    orders = list(itertools.permutations(variants)) * 4
                    rng.shuffle(orders)
                    cycles = {v: [] for v in variants}
                    times = {v: [] for v in variants}
                    for order in orders:
                        for variant in order:
                            proc = workers[variant]
                            print(index, file=proc.stdin, flush=True)
                            elapsed, calls = json.loads(proc.stdout.readline())
                            assert len(calls) == 64
                            cycles[variant].append(elapsed / len(calls))
                            times[variant].extend(calls)
                    for variant in variants:
                        latencies = np.array(times[variant]) / 1e6
                        print(json.dumps(dict(block=block, case=case, variant=variant,
                                              module_sha256=binaries[variant], prediction=reference[index],
                                              samples=len(latencies), median_ms=np.median(latencies),
                                              p95_ms=np.percentile(latencies, 95),
                                              cycles_per_call=np.median(cycles[variant]))),
                              file=file, flush=True)
                for proc in workers.values():
                    proc.stdin.close()
                    if proc.wait():
                        raise RuntimeError("Timing worker failed")
                print("Completed process group", block + 1, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if args.worker:
        worker()
    elif args.root and args.out:
        run(args.root, args.out)
    else:
        parser.error("--root and --out are required")
