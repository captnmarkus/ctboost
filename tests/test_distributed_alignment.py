"""Fit the same rows centrally and on two deliberately skewed shards."""

import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import numpy as np
import pytest

import ctboost
from tests.helpers import authenticated_tcp_root, find_free_tcp_port, wait_for_tcp_listener


def _fit(case, directory, rank=None, coordinator=None):
    import pandas as pd

    params = dict(max_depth=2, learning_rate=0.3, random_seed=11, alpha=1.0)
    if rank is not None:
        params.update(
            distributed_world_size=2, distributed_rank=rank, distributed_root=coordinator,
            distributed_run_id=case, distributed_timeout=30.0,
        )
    rows = slice(None) if rank is None else slice(80 * rank, 80 * (rank + 1))
    data = pd.DataFrame({"city": ["a"] * 80 + ["b"] * 80})
    target = np.repeat([0, 1, 0, 1], [72, 8, 24, 56]).astype(np.float32)
    probe = data.iloc[[0, -1]]
    if case in {"classifier", "explicit"}:
        # Each rank sees only one class and one categorical value.
        labels = np.repeat(["no", "yes"], 80)
        if case == "explicit":
            params["cat_features"] = ["city"]
        classifier = ctboost.CTBoostClassifier(
            iterations=4, class_weight={"no": 1.0, "yes": 2.0}, **params
        ).fit(data[rows], labels[rows])
        assert classifier.classes_.tolist() == ["no", "yes"]
        model = classifier.get_booster()
    else:
        kwargs = {}
        if case == "validation":
            # Each worker validates the category absent from its training set.
            kwargs["eval_set"] = (data[::-1][rows], target[::-1][rows])
        model = ctboost.train(
            data[rows], dict(params, objective="Logloss", auto_class_weights="balanced"),
            label=target[rows], num_boost_round=4, **kwargs,
        )

    path = directory / f"model-{rank}.ctb"
    model.save_model(path)
    loaded = ctboost.Booster.load_model(path)
    scores = loaded.predict(probe)
    assert scores[0] < scores[1]
    np.testing.assert_array_equal(loaded.predict(probe.iloc[[1]]), scores[1:])
    np.testing.assert_array_equal(model.predict(probe), scores)
    return np.concatenate([scores, model.eval_loss_history])


@pytest.mark.parametrize("backend", ["filesystem", "tcp"])
@pytest.mark.parametrize("case", ["balanced", "validation", "classifier", "explicit"])
def test_distributed_class_weights_categories_and_reload(tmp_path, backend, case):
    pytest.importorskip("pandas")
    if case in {"classifier", "explicit"}:
        pytest.importorskip("sklearn")
    expected = _fit(case, tmp_path)
    port = find_free_tcp_port() if backend == "tcp" else None
    directory = tmp_path / "coordinator"
    if not port and case == "explicit" and sys.platform == "win32":
        # Native metric requests include two nonces and exceed MAX_PATH here.
        directory /= "市" + "x" * max(0, 165 - len(str(directory)))
    root = authenticated_tcp_root(port) if port else str(directory)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path.cwd()) + os.pathsep + env.get("PYTHONPATH", "")
    workers = []
    try:
        for rank in range(2):
            workers.append(subprocess.Popen(
                [sys.executable, __file__, case, str(tmp_path), str(rank), root], env=env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            ))
            if rank == 0 and port:
                wait_for_tcp_listener(port, timeout=30)
        outputs = [worker.communicate(timeout=90)[0] for worker in workers]
        assert all(worker.returncode == 0 for worker in workers), "\n".join(outputs)
        for rank in range(len(workers)):
            actual = np.load(tmp_path / f"result-{rank}.npy")
            np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.kill()
                worker.communicate(timeout=10)


def test_published_manifest_retries_only_transient_open_errors(tmp_path):
    from ctboost.training._distributed_storage_io import _load_manifest

    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"rank": 1}', encoding="utf-8")
    path = Mock(spec=Path)
    path.open.side_effect = [PermissionError("busy"), manifest.open("rb")]
    assert _load_manifest(path) == {"rank": 1}
    assert path.open.call_count == 2

    path.open.side_effect = PermissionError("denied")
    with pytest.raises(PermissionError, match="denied"):
        _load_manifest(path)


def test_distributed_group_identity_across_pools():
    from ctboost.training._distributed_pool import _align_groups, _group_summary

    def pool(group):
        return ctboost.Pool([[0.0], [1.0]], [0, 1], group_id=[group, group])

    pools = [pool("b"), pool("a")]
    summaries = [_group_summary(p) for p in pools]
    for rank, original in enumerate(pools):
        aligned = _align_groups(original, summaries, rank)
        np.testing.assert_array_equal(aligned.group_id, [rank, rank])
        np.testing.assert_array_equal(original.group_id, [0, 0])
        with pytest.raises(ValueError, match="exactly one rank"):
            _align_groups(original, [summaries[rank]] * 2, rank)


if __name__ == "__main__":
    _, case_name, folder, worker_rank, address = sys.argv
    result = _fit(case_name, Path(folder), int(worker_rank), address)
    np.save(Path(folder) / f"result-{worker_rank}.npy", result)
