"""Compare single-threaded CPU histogram variants, keeping probe builds separate."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

CASES = [(512, 12, 100, 4), (5000, 32, 50, 4), (2048, 256, 20, 6), (20000, 256, 10, 4)]
VARIANTS = ["baseline", "borrow", "move", "both"]


def child(name):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "performance_0165"))
    from training import fixture, ct, psutil, fingerprint

    core = Path(ct._core.__file__).resolve()
    assert core.parent.parent == Path(os.environ["PYTHONPATH"]).resolve()
    assert not ct.build_info()["cuda_enabled"]
    psutil.Process().cpu_affinity([6])
    digest = hashlib.sha256(core.read_bytes()).hexdigest()
    for i, (n, width, rounds, depth) in enumerate([(512, 12, 5, 4)] + CASES):
        train, valid = fixture(n, width, "RMSE", "dense")
        params = dict(objective="RMSE", learning_rate=.05, max_depth=depth, alpha=.05,
                      random_seed=17, bootstrap_type="Bernoulli", subsample=.8, task_type="CPU")
        if name.startswith("probe"):
            print(f"CASE {i}", file=sys.stderr, flush=True)
        start = time.perf_counter()
        model = ct.train(train, params, num_boost_round=rounds, eval_set=valid)
        seconds = time.perf_counter() - start
        if not i:
            continue
        state = model._handle.export_state()
        state_hash = hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()
        splits = sum(not node["is_leaf"] for tree in state["trees"] for node in tree["nodes"])
        row = dict(n=n, width=width, rounds=rounds, depth=depth, variant=name, seconds=seconds,
                   module_sha256=digest, splits=splits, prediction=fingerprint(model.predict(valid)),
                   state=state_hash, process_peak_mib=psutil.Process().memory_info().peak_wset / 2**20)
        print(json.dumps(row), flush=True)


def collect(log):
    counts = {}
    for site, copied, vectors, size in re.findall(r"HIST (\w+) (\d) (\d+) (\d+)", log):
        item = counts.setdefault(site, Counter())
        item["visits"] += 1
        item["copies"] += int(copied)
        item["copied_arrays"] += int(copied) * int(vectors)
        item["copied_payload_bytes"] += int(copied) * int(size)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--child")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--probe", action="store_true")
    group.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    if args.child:
        child(args.child)
        return
    if not (args.root and args.out):
        parser.error("--root and --out are required")
    # Balanced Latin square, each variant follows every other once per four blocks.
    orders = ["0132", "1203", "2310", "3021"] * 2
    variants = VARIANTS
    if args.probe:
        orders, variants = ["01"], ["probe_old", "probe_new"]
    elif args.confirm:
        orders, variants = ["01", "10", "10", "01"] * 2, ["tag", "staged"]
    reference = {}
    with args.out.open("x", encoding="utf-8") as file:
        for i, order in enumerate(orders):
            for index in order:
                variant = variants[int(index)]
                env = dict(os.environ, PYTHONPATH=str((args.root / variant).resolve()),
                           PYTHONNOUSERSITE="1", CTBOOST_HIST_THREADS="1", CTBOOST_NODE_HIST_THREADS="1")
                result = subprocess.run([sys.executable, "-B", __file__, "--child", variant],
                                        capture_output=True, text=True, env=env)
                if result.returncode:
                    raise RuntimeError(result.stderr[-1200:])
                rows = [json.loads(line) for line in result.stdout.splitlines()]
                assert len(rows) == len(CASES)
                if not args.probe:
                    assert "HIST " not in result.stderr
                for j, r in enumerate(rows, 1):
                    assert r["state"] == reference.setdefault(j, r["state"])
                    r["block"] = i
                    if args.probe:
                        del r["seconds"]
                        counts = collect(result.stderr.split(f"CASE {j}\n")[1].split("CASE ")[0])
                        assert counts["root"]["visits"] == r["rounds"]
                        assert counts["direct"]["visits"] == r["splits"]
                        assert counts["child"]["visits"] == 2*r["splits"]
                        assert all(a["copies"] == (a["visits"] if index == "0" else 0)
                                   for a in counts.values())
                        r["storage"] = counts
                    print(json.dumps(r), file=file, flush=True)
                print(i, variant, [round(r.get("seconds", 0), 3) for r in rows], flush=True)


if __name__ == "__main__":
    main()
