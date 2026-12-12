"""Cross-build checks for weighted, sparse, constrained and multiclass fits."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def child():
    import ctboost as ct
    import numpy as np
    import psutil
    from scipy.sparse import csc_matrix

    psutil.Process().cpu_affinity([0, 2, 4, 8])
    module = Path(ct._core.__file__).resolve()
    assert module.parent.parent == Path(os.environ["PYTHONPATH"]).resolve()
    assert not ct.build_info()["cuda_enabled"]
    rng = np.random.default_rng(166)
    x = np.asfortranarray(rng.normal(size=(2048, 8)), dtype=np.float32)
    y = 2*x[:, 0] + x[:, 1]*x[:, 2] + rng.normal(size=len(x)).astype("f")*.3
    x[::17, 0] = np.nan
    x[:, 3] = rng.integers(0, 6, len(x))
    weights = rng.uniform(.2, 2, len(x)).astype("f")
    weights[::9] = 0
    cases = dict(
        grouped=dict(grow_policy="LeafWise", max_leaves=8, feature_test="grouped",
                     feature_test_bins=8, feature_test_adjustment="bonferroni"),
        constrained=dict(interaction_constraints=[[0, 1, 2], [3, 4, 5, 6, 7]],
                         monotone_constraints=[1, 0, 0, 0, 0, 0, 0, 0]),
        sparse=dict(max_bins=300), categorical=dict(max_bins=300),
        dropout=dict(boosting_type="DART", drop_rate=.6, skip_drop=0.),
        logloss=dict(objective="Logloss"), scalar=dict(objective="MultiClass", num_classes=3),
        vector=dict(objective="MultiClass", num_classes=3, multi_strategy="multi_output_tree"),
    )
    for name, changes in cases.items():
        data, target, cats = x, y, None
        if name == "categorical":
            cats = [3]
            target = y + 5*(x[:, 3] == 2)
        elif name == "sparse":
            data = csc_matrix(np.where(np.abs(x) < 1, 0., x))
        elif name == "logloss":
            target = (y > 0).astype("f")
        elif name in ("scalar", "vector"):
            target = np.digitize(y, [-1., 1.]).astype("f")
        params = dict(objective="RMSE", max_depth=5, alpha=.05, random_seed=17, learning_rate=.1)
        params.update(changes)
        pool = ct.Pool(data, target, weight=weights, cat_features=cats)
        query = ct.Pool(data[:128], cat_features=cats)
        model = ct.train(pool, params, num_boost_round=16, eval_set=ct.Pool(data[:128], target[:128], cat_features=cats))
        state = model._handle.export_state()
        state_hash = sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder) / "model.json"
            model.save_model(dest, model_format="json")
            restored = ct.load_model(dest)
        reference = [model.predict(query, num_iteration=j) for j in range(1, 17)]
        for tested in (model, restored):
            for expected, stage in zip(reference, tested.staged_predict(query), strict=True):
                assert expected.shape == stage.shape and expected.dtype == stage.dtype
                assert np.isfinite(stage).all() and expected.tobytes() == stage.tobytes()
        print(json.dumps(dict(case=name, module_sha256=sha256(module.read_bytes()).hexdigest(),
                              state=state_hash, stages=sha256(b"".join(a.tobytes() for a in reference)).hexdigest())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--child", action="store_true")
    args = parser.parse_args()
    if args.child:
        child()
    else:
        if not (args.out and args.root):
            parser.error("--root and --out are required")
        records = []
        reference = {}
        for variant in ("tag", "staged"):
            env = dict(os.environ, PYTHONPATH=str((args.root / variant).resolve()),
                       PYTHONNOUSERSITE="1", CTBOOST_HIST_THREADS="4", CTBOOST_NODE_HIST_THREADS="4")
            result = subprocess.run([sys.executable, "-B", __file__, "--child"],
                                    capture_output=True, text=True, env=env)
            if result.returncode:
                raise RuntimeError(result.stderr)
            for line in result.stdout.splitlines():
                row = json.loads(line)
                hashes = row["state"], row["stages"]
                assert hashes == reference.setdefault(row["case"], hashes), row["case"]
                records.append(dict(row, variant=variant))
        assert len(records) == 16 and len(reference) == 8
        with args.out.open("x", encoding="utf-8") as file:
            for row in records:
                print(json.dumps(row), file=file)
        print("Matched:", list(reference))
