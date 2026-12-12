"""Cross-build fit comparison. Read binary packages from two isolated directories."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def measure(which, block):
    from training import ct, fixture, psutil, run

    module = Path(ct._core.__file__).resolve()
    assert module.parent.parent == Path(os.environ["PYTHONPATH"]).resolve()
    assert hasattr(ct._core.GradientBooster, "_start_training_prefix") == (which == "candidate")
    assert not ct.build_info()["cuda_enabled"]
    process = psutil.Process()
    process.cpu_affinity([6])
    os.environ["CTBOOST_HIST_THREADS"] = os.environ["CTBOOST_NODE_HIST_THREADS"] = "1"
    digest = hashlib.sha256(module.read_bytes()).hexdigest()
    cases = [
        # n, width, objective, kind, rounds, threads, patience + arms
        ((512, 12, "RMSE", "dense", 50, 1, 0), ["callback"]),
        ((512, 12, "RMSE", "dense", 200, 1, 0), ["callback", "multi", "schedule", "deadline"]),
        ((512, 12, "RMSE", "dense", 1000, 1, 0), ["native", "callback"]),
        ((512, 12, "Logloss", "dense", 200, 1, 0), ["callback"]),
        ((512, 12, "Logloss", "dense", 1000, 1, 25), ["callback"]),
        ((5000, 32, "RMSE", "dense", 200, 1, 0), ["native", "callback"]),
        ((1000, 64, "RMSE", "sparse", 50, 1, 0), ["callback"]),
        # A real deadline can select a different round count on each run.
        ((512, 12, "RMSE", "dense", 1000, 1, 0), ["budget"]),
    ]
    first = fixture(*cases[0][0][:4])
    for arm in ("native", "callback"):
        run(cases[0][0], arm, first)
    for case, arms in cases:
        data = fixture(*case[:4])
        for arm in arms:
            cpu = time.process_time()
            row = run(case, arm, data)
            row.update(cpu_with_checks_s=time.process_time()-cpu, block=block, variant=which,
                       binary=digest, compiler=ct.build_info()["compiler"])
            print(json.dumps(row), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--child")
    parser.add_argument("--block", type=int)
    args = parser.parse_args()
    if args.child:
        measure(args.child, args.block)
        return
    if not (args.out and args.baseline and args.candidate):
        parser.error("Provide --out FILE --baseline DIR --candidate DIR")
    keys = ("n", "width", "objective", "kind", "rounds", "threads", "patience", "arm")
    parity = ("pred", "loss", "eval", "best", "retained", "compiler")
    with args.out.open("x", encoding="utf-8") as file:
        by_key = {}
        for block, order in enumerate(("AB", "BA", "BA", "AB", "AB", "BA")):
            for tag in order:
                variant = "baseline" if tag == "A" else "candidate"
                folder = getattr(args, variant).resolve()
                env = dict(os.environ, PYTHONPATH=str(folder), PYTHONNOUSERSITE="1")
                result = subprocess.run(
                    [sys.executable, "-B", __file__, "--child", variant, "--block", str(block)],
                    check=True, stdout=subprocess.PIPE, text=True, env=env)
                for line in result.stdout.splitlines():
                    row = json.loads(line)
                    key = tuple(row[k] for k in keys)
                    values = tuple(row[k] for k in parity)
                    print(line, file=file, flush=True)
                    if row["arm"] != "budget" and by_key.setdefault(key, values) != values:
                        raise ValueError(f"Parity failure for {key}")
                print(block, variant, len(result.stdout.splitlines()), "cases", flush=True)


if __name__ == "__main__":
    main()
