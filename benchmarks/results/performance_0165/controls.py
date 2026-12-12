"""Repeat native-only controls in balanced blocks on matched, warmed workers."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

CASES = [(512, 12, 1000, 4), (5000, 32, 200, 1)]


def worker(variant):
    from training import ct, fixture, psutil, run

    native = Path(ct._core.__file__).resolve()
    assert native.parent.parent == Path(os.environ["PYTHONPATH"]).resolve()
    assert hasattr(ct._core.GradientBooster, "_start_training_prefix") == (variant == "candidate")
    assert not ct.build_info()["cuda_enabled"]
    digest = hashlib.sha256(native.read_bytes()).hexdigest()
    psutil.Process().cpu_affinity([6])
    cases = [((n, m, "RMSE", "dense", t, 1, 0), fixture(n, m, "RMSE", "dense"), count)
             for n, m, t, count in CASES]
    for case, data, _ in cases:
        run(case, "native", data)
    print("ready", flush=True)
    for line in sys.stdin:
        output = []
        for case, data, count in cases:
            start = time.process_time()
            rows = [run(case, "native", data) for _ in range(count)]
            cpu = time.process_time() - start
            output.append(dict(rows=rows, cpu_with_checks_s=cpu, binary=digest, variant=variant))
        print(json.dumps(output), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--child")
    args = parser.parse_args()
    if args.child:
        worker(args.child)
        return
    if not (args.out and args.baseline and args.candidate):
        parser.error("Provide --out FILE --baseline DIR --candidate DIR")
    with args.out.open("x", encoding="utf-8") as file:
        for index, order in enumerate(("ABBA", "BAAB", "BAAB", "ABBA") * 2):
            workers = {}
            try:
                for tag, variant in zip("AB", ("baseline", "candidate")):
                    env = dict(os.environ, PYTHONPATH=str(getattr(args, variant).resolve()),
                               CTBOOST_HIST_THREADS="1", CTBOOST_NODE_HIST_THREADS="1", PYTHONNOUSERSITE="1")
                    workers[tag] = subprocess.Popen(
                        [sys.executable, "-B", __file__, "--child", variant],
                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
                for child in workers.values():
                    if child.stdout.readline().strip() != "ready":
                        raise RuntimeError("Warm-up failed")
                for i, tag in enumerate(order):
                    child = workers[tag]
                    print(i, file=child.stdin, flush=True)
                    for item in json.loads(child.stdout.readline()):
                        print(json.dumps(dict(item, block=index, position=i)), file=file, flush=True)
                print(index, order, flush=True)
            finally:
                for child in workers.values():
                    child.stdin.close()
                for child in workers.values():
                    if child.wait():
                        raise RuntimeError("Worker failed")


if __name__ == "__main__":
    main()
