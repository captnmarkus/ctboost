"""Staged prediction must preserve the observable behavior of direct prefixes."""

import numpy as np
import pytest

import ctboost


def _same_bits(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype == np.float32
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


@pytest.mark.parametrize("objective,strategy", [
    ("RMSE", "one_output_per_tree"),
    ("Logloss", "one_output_per_tree"),
    ("MultiClass", "one_output_per_tree"),
    ("MultiClass", "multi_output_tree"),
])
def test_stages_match_raw_prefixes_with_rates_base_and_baseline(tmp_path, objective, strategy):
    rng = np.random.default_rng(413)
    x = rng.normal(size=(144, 4)).astype(np.float32)
    y = 2.7 * x[:, 0] - x[:, 1]
    params = dict(objective=objective, max_depth=3, alpha=1.0, base_score=[-0.173], random_seed=7)
    if objective == "MultiClass":
        y = np.argmax(x[:, :3], axis=1).astype(np.float32)
        params.update(num_classes=3, multi_strategy=strategy, base_score=[0.17, -0.31, 0.23])
    elif objective == "Logloss":
        y = (y > 0).astype(np.float32)
    rates = [0.123456789, 0.21, 0.09, 0.03, 0.017]
    model = ctboost.train(x, params, label=y, num_boost_round=len(rates), learning_rate_schedule=rates)
    path = tmp_path / "stages.ctb"
    model.save_model(path)

    query = x[:19].copy()
    query[::5, 1] = np.nan
    shape = (len(query), 3) if objective == "MultiClass" else (len(query),)
    baseline = rng.normal(size=shape).astype(np.float32)
    pool = ctboost.Pool(query, baseline=baseline)
    for candidate in (model, ctboost.load_model(path)):
        for data in (query, pool):
            stages = list(candidate.staged_predict(data))
            assert len(stages) == len(rates)
            for i, stage in enumerate(stages, start=1):
                assert stage.shape == shape
                _same_bits(stage, candidate.predict_raw(data, num_iteration=i))
                _same_bits(stage, model.predict_raw(data, num_iteration=i))
            _same_bits(stages[-1], candidate.predict(data))


@pytest.fixture
def stumps():
    # Independent balanced signals. The first stump fits the larger signal,
    # leaving the second feature for the next round.
    x = np.tile(np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]], dtype=np.float32), (32, 1))
    return ctboost.train(
        x, dict(objective="RMSE", max_depth=1, learning_rate=1.0, alpha=1.0,
                nan_mode="Forbidden", random_seed=13),
        label=8 * x[:, 0] + x[:, 1], num_boost_round=5,
    )


def test_forbidden_nan_is_checked_only_when_its_first_split_is_consumed(stumps):
    query = np.array([[1.0, np.nan]], dtype=np.float32)
    expected = stumps.predict(query, num_iteration=1)
    with pytest.raises(ValueError, match="Forbidden"):
        stumps.predict(query, num_iteration=2)

    stages = stumps.staged_predict(query)
    _same_bits(next(stages), expected)
    with pytest.raises(ValueError, match="Forbidden"):
        next(stages)

    # Deferring the first call also defers validation of the input shape.
    invalid = stumps.staged_predict(np.zeros((1, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="same number of columns"):
        next(invalid)


def test_stages_delay_forbidden_nan_after_accumulation_starts():
    x = np.tile(np.indices((2, 2, 2)).reshape(3, -1).T.astype(np.float32), (32, 1))
    model = ctboost.train(
        x, dict(objective="RMSE", max_depth=1, learning_rate=1.0, alpha=1.0,
                nan_mode="Forbidden", random_seed=13),
        label=64 * x[:, 0] + 8 * x[:, 1] + x[:, 2], num_boost_round=5,
    )
    query = np.asfortranarray([[0, 0, np.nan], [1, 1, 0]], dtype=np.float32)
    stages = model.staged_predict(query)
    for i in (1, 2):
        _same_bits(next(stages), model.predict(query, num_iteration=i))
    with pytest.raises(ValueError, match="Forbidden"):
        model.predict(query, num_iteration=3)
    with pytest.raises(ValueError, match="Forbidden"):
        next(stages)


def test_stages_recompute_earlier_splits_after_shared_input_changes(stumps):
    x = np.asfortranarray([[-1, -1], [1, 1]], dtype=np.float32)
    pool = ctboost.Pool(x)
    stages = stumps.staged_predict(pool)
    first = next(stages)
    original = first.copy()
    unchanged = stumps.predict(pool, num_iteration=2)
    x[:, 0] *= -1
    changed = stumps.predict(pool, num_iteration=2)
    assert not np.array_equal(unchanged, changed)
    _same_bits(next(stages), changed)
    _same_bits(first, original)
    x[:, 1] *= -1
    _same_bits(next(stages), stumps.predict(pool, num_iteration=3))
    x[0, 0] = np.nan
    with pytest.raises(ValueError, match="Forbidden"):
        next(stages)


def test_yielded_arrays_and_interleaved_iterators_are_independent(stumps):
    a = np.array([[1, 1], [-1, 1]], dtype=np.float32)
    b = -a
    left = stumps.staged_predict(a)
    right = stumps.staged_predict(b)
    first = next(left)
    first[:] = 99
    for i in range(1, stumps.num_iterations_trained + 1):
        _same_bits(next(right), stumps.predict(b, num_iteration=i))
        if i > 1:
            prediction = next(left)
            _same_bits(prediction, stumps.predict(a, num_iteration=i))
            prediction.fill(42)
    np.testing.assert_array_equal(first, 99)
    for stages in (left, right):
        with pytest.raises(StopIteration):
            next(stages)


def test_stages_follow_replaced_tree_state(stumps):
    x = np.asfortranarray([[-1, -1], [1, 1]], dtype=np.float32)
    stages = stumps.staged_predict(x)
    next(stages)
    next(stages)
    original = stumps.predict(x, num_iteration=3)
    replacement = ctboost.train(
        x, {"objective": "RMSE", "base_score": [100.0]},
        label=np.full(2, 100.0, dtype=np.float32), num_boost_round=5,
    )
    stumps.__setstate__(replacement.__getstate__())
    assert not np.array_equal(original, replacement.predict(x, num_iteration=3))
    _same_bits(next(stages), replacement.predict(x, num_iteration=3))


def test_stages_preserve_wide_bins_and_categorical_routes():
    rng = np.random.default_rng(42)
    x = np.asfortranarray(rng.normal(size=(512, 3)), dtype=np.float32)
    x[:, 2] = rng.integers(0, 4, len(x))
    y = x[:, 0] + 4 * (x[:, 2] == 1)
    model = ctboost.train(
        ctboost.Pool(x, y, cat_features=[2]),
        {"objective": "RMSE", "max_bins": 300, "alpha": 1.0, "max_depth": 3},
        num_boost_round=8,
    )
    state = model._handle.export_state()
    assert max(state["quantization_schema"]["num_bins_per_feature"]) > 256
    pool = ctboost.Pool(x, cat_features=[2])
    for i, stage in enumerate(model.staged_predict(pool), 1):
        _same_bits(stage, model.predict(pool, num_iteration=i))
        if i == 3:
            x[:, 2] = (x[:, 2] + 1) % 4


@pytest.mark.parametrize("kind", ["empty", "sparse"])
def test_empty_and_sparse_batches_match_each_prefix(stumps, kind):
    if kind == "sparse":
        sparse = pytest.importorskip("scipy.sparse")
        batch = sparse.csc_matrix(np.eye(2, dtype=np.float32))
    else:
        batch = np.empty((0, 2), dtype=np.float32)
    stages = list(stumps.staged_predict(batch))
    assert len(stages) == stumps.num_iterations_trained
    for i, prediction in enumerate(stages, start=1):
        _same_bits(prediction, stumps.predict(batch, num_iteration=i))


def test_root_only_stages_keep_constant_updates_and_ignore_unused_nan():
    x = np.arange(32, dtype=np.float32).reshape(-1, 1)
    model = ctboost.train(
        x, dict(objective="RMSE", base_score=[-1.0], min_data_in_leaf=100, nan_mode="Forbidden"),
        label=x[:, 0], num_boost_round=4,
    )
    query = np.full((2, 1), np.nan, dtype=np.float32)
    stages = list(model.staged_predict(query))
    assert len(stages) == 4
    assert stages[0][0] != stages[-1][0]
    for i, prediction in enumerate(stages, start=1):
        _same_bits(prediction, model.predict(query, num_iteration=i))
