"""Reproduce the 13 archived regression tasks without fitting any models.

Run with Python 3.12 and an isolated --target ROOT/deps containing numpy==2.0.2
pandas==2.3.3 scikit-learn==1.6.1 pyarrow==20.0.0 scipy==1.15.3.
Only original role bytes with matching SHA-256 are placed in the study folders.
"""
import argparse
import concurrent.futures
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--root", type=Path, required=True)
parser.add_argument("--repo", type=Path, required=True)
parser.add_argument("--offline", action="store_true")
args = parser.parse_args()
root = args.root.resolve()
sys.path.insert(0, str(root / "deps"))
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import RepeatedKFold, train_test_split

plans = args.repo / "benchmarks/results/inference_accuracy_20260908/accuracy"
studies = {
    "grouped": ("accuracy-grouped-scout-v1", "d53e13021fb0d5d7f29353876c9f971ca3d56cb7857937c1b3c3afe436904a7b"),
    "remaining37": ("accuracy-remaining-scout-v1", "07cd7841988b2f32cc034470ef295fb54ad68d90c6dcf39a2b81105db1ac2e94"),
}
local = Path.home() / ".openml/org/openml/www"
provenance = json.loads((plans / "remaining37/cache_provenance.json").read_bytes())
raw_hashes = {k.removeprefix("org/openml/www/"): v for case in provenance["tasks"]
              for k, v in case["files_sha256"].items()}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Existing file differs: {path}")
        return
    with path.open("xb") as stream:
        stream.write(data)


def fetch(relative, urls):
    here = root / "sources" / relative
    if here.is_file():
        return here.read_bytes()
    if (local / relative).is_file():
        raw = (local / relative).read_bytes()
    else:
        if args.offline:
            raise FileNotFoundError(relative)
        err = None
        for url in urls:
            try:
                with urllib.request.urlopen(url, timeout=60) as response:
                    raw = response.read()
                if relative.endswith(".pq") and not raw.startswith(b"PAR1"):
                    raise ValueError(f"Unexpected parquet response for {relative}")
                if relative.endswith(".arff") and b"@data" not in raw[:500].lower():
                    raise ValueError(f"Unexpected split response for {relative}")
                if relative.endswith(".xml"):
                    ET.fromstring(raw)
                break
            except Exception as exc:
                err = exc
        else:
            raise OSError(f"{relative}: {err}")
    expected = raw_hashes.get(relative)
    if relative.endswith(".arff") and expected and digest(raw) != expected:
        for ending in (b"\r\n", b"\n"):
            normalized = raw.replace(b"\r\n", b"\n").replace(b"\n", ending)
            if digest(normalized) == expected:
                raw = normalized
                break
    write(here, raw)
    return raw


def read_case(item):
    group, case = item
    name = case["dataset_name"]
    task = case["task_id"]
    hosts = ("https://openml.org", "https://www.openml.org")
    meta = fetch(f"tasks/{task}/task.xml", [f"{host}/api/v1/xml/task/{task}" for host in hosts])
    tree = ET.fromstring(meta)
    dataset = int(tree.findtext(".//{*}data_set_id"))
    target = tree.findtext(".//{*}target_feature")
    assert dataset == case.get("dataset_id", dataset) and target
    p = f"datasets/{dataset}/dataset_{dataset}.pq"
    q = f"tasks/{task}/datasplits.arff"
    parquet = fetch(p, [f"https://data.openml.org/datasets/{dataset // 10000:04d}/{dataset}/dataset_{dataset}.pq"])
    splits = fetch(q, [f"{host}/api_splits/get/{task}/Task_{task}_splits.arff" for host in hosts])
    frame = pd.read_parquet(io.BytesIO(parquet))
    data_rows = splits.decode("utf-8").split("@data", 1)[1]
    train = np.array([int(r[1]) for r in csv.reader(io.StringIO(data_rows))
                      if r and r[0] == "TRAIN" and r[2:4] == ["0", "0"]], dtype="<i8")
    assert len(train) == case["original_rows"] == len(np.unique(train)), "outer train count"
    if "outer_train_index_sha256" in case:
        assert digest(train.tobytes()) == case["outer_train_index_sha256"], "outer train order"
    assert frame.shape[1] == case["num_features"] + 1 and target in frame, "schema"
    X = frame.iloc[:, frame.columns != target].iloc[train].copy().reset_index(drop=True)
    target_series = frame[target].iloc[train]
    if group == "grouped":
        # The September pilot first persisted the outer-training DataFrame
        # and target Series. The pickle round-trip affects dtype sharing.
        original = pickle.loads(pickle.dumps(
            {"X": X, "y": target_series.copy().reset_index(drop=True)}, protocol=5))
        X, target_series = original["X"], original["y"]
    y = np.asarray(target_series)
    selected = np.arange(len(y))
    if len(selected) > 10000:
        selected, _ = train_test_split(selected, train_size=10000, random_state=47)
        selected.sort()
    frame, y = X.iloc[selected].reset_index(drop=True), y[selected]
    # AutoGluon common 1.6.2b20260821 CVSplitter uses RepeatedKFold for
    # unstratified regression. Recover official outer-training rows only.
    folds = [v for _, v in RepeatedKFold(n_splits=8, n_repeats=1, random_state=47).split(frame, y)]
    roles = {"train": np.sort(np.concatenate(folds[:5])), "stop": folds[5],
             "development": folds[6] if group == "grouped" else np.sort(np.concatenate(folds[6:]))}
    encoded = {}
    for role, positions in roles.items():
        idx = selected[positions] if group == "grouped" else train[selected[positions]]
        record = case["roles"][role]
        if len(idx) != record["rows"] or digest(idx.astype("<i8").tobytes()) != record["index_sha256"]:
            raise ValueError(f"{role} index mismatch {digest(idx.astype('<i8').tobytes())}")
        raw = pickle.dumps({"X": frame.iloc[positions].copy(), "y": y[positions],
                            "outer_train_positions": idx}, protocol=5)
        if digest(raw) != record["sha256"]:
            raise ValueError(f"{role} data mismatch {digest(raw)} (index matches)")
        encoded[role] = raw
    destination = root / studies[group][0] / "data" / name
    for role, raw in encoded.items():
        write(destination / (role + ".pkl"), raw)
    return {"task": task, "dataset": dataset, "roles": {k: digest(v) for k,v in encoded.items()},
            "sources": {k: {"actual": digest(v), "archive": raw_hashes.get(k)} for k,v in [(p,parquet),(q,splits)]}}


def main():
    assert (np.__version__, pd.__version__, sklearn.__version__) == ("2.0.2","2.3.3","1.6.1")
    cases = []
    for group, (folder, sha) in studies.items():
        raw = (plans / group / "plan.json").read_bytes()
        assert digest(raw) == sha
        write(root / folder / "plan.json", raw)
        cases.extend((group,c) for c in json.loads(raw)["datasets"] if c["problem_type"] == "regression")
    assert len(cases) == 13
    results = {}
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        futures = {pool.submit(read_case, item):item[1]["dataset_name"] for item in cases}
        for future in concurrent.futures.as_completed(futures):
            name = futures[future]
            try:
                results[name] = future.result()
                print("Verified", name, flush=True)
            except Exception as exc:
                results[name] = {"error": repr(exc)}
                print("Failed", name, repr(exc), flush=True)
    (root / "verification.json").write_text(json.dumps(results,indent=2,sort_keys=True))
    print("Verified tasks",sum("roles" in r for r in results.values()),"/ 13")
    if any("error" in r for r in results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
