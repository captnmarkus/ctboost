"""Raw categorical training must replay prefix statistics only on snapshot resume."""

import numpy as np
import pytest

import ctboost


def _training_data(*, combination=False):
    rng = np.random.default_rng(137)
    data = np.empty((120, 3 if combination else 2), dtype=object)
    data[:, 0] = rng.choice(["berlin", "oslo", "rome"], size=len(data))
    data[:32, 0] = [f"singleton_{i}" for i in range(32)]
    data[:, 1] = rng.normal(size=len(data)).astype(np.float32)
    if combination:
        data[:, 2] = rng.choice(["red", "blue"], size=len(data))
    label = data[:, 1].astype(np.float32) + 0.7 * (data[:, 0] == "berlin").astype(np.float32)
    label[:32] = np.arange(1, 33, dtype=np.float32) / 8
    params = {
        "objective": "RMSE",
        "learning_rate": 0.15,
        "max_depth": 2,
        "alpha": 1.0,
        "cat_features": [0, 2] if combination else [0],
        "ctr_prior_strength": 0.0,
        "random_seed": 31,
    }
    if combination:
        params["categorical_combinations"] = [[0, 2]]
    return data, label, params


@pytest.mark.parametrize(
    "ctr",
    [
        {"simple_ctr": ["Mean"]},
        {"per_feature_ctr": {0: ["Mean"]}},
        {"combinations_ctr": ["Mean"]},
        {"simple_ctr": ["Frequency"]},
        {"ordered_ctr": True},
    ],
    ids=["simple", "per-feature", "combination", "frequency", "ordered"],
)
def test_snapshot_replays_ctr_training_columns_only_for_training(tmp_path, ctr):
    data, label, params = _training_data(combination="combinations_ctr" in ctr)
    params.update(ctr)
    snapshot = tmp_path / "partial.ctb"
    ctboost.train(data, params, label=label, num_boost_round=5, snapshot_path=snapshot)
    checkpoint = ctboost.load_model(snapshot)
    original = ctboost.prepare_training_data(data, params, label=label)
    inference = checkpoint._feature_pipeline.transform_array(data)[0]
    # Singletons have no prior observations, even though their full-data
    # statistics include the current row (and its target for Mean CTR).
    np.testing.assert_array_equal(original.pool.data[:32, -1], 0.0)
    assert np.all(inference[:32, -1] != 0.0)

    warm = ctboost.prepare_training_data(data, params, label=label, init_model=checkpoint)
    np.testing.assert_array_equal(warm.pool.data, inference)
    replay = ctboost.prepare_training_data(
        data, params, label=label, eval_set=(data, label),
        init_model=checkpoint, refit_init_pipeline=True,
    )
    np.testing.assert_array_equal(replay.pool.data, original.pool.data)
    np.testing.assert_array_equal(replay.eval_pools[0].data, inference)

    full = ctboost.train(data, params, label=label, num_boost_round=12, snapshot_path=tmp_path / "full.ctb")
    resumed = ctboost.train(
        data, params, label=label, num_boost_round=12,
        snapshot_path=snapshot, resume_from_snapshot=True,
    )
    np.testing.assert_array_equal(resumed.predict(data), full.predict(data))
    assert resumed._handle.export_state()["trees"] == full._handle.export_state()["trees"]


@pytest.mark.parametrize(
    "key, alias, canonical, changed",
    [
        ("simple_ctr", ["mean"], ["Mean"], ["Frequency"]),
        ("simple_ctr", ("freq",), ["Frequency"], ["Mean"]),
        ("combinations_ctr", ["target_mean"], ["Mean"], ["Frequency"]),
        ("per_feature_ctr", {0: ["counter"]}, {0: ["Frequency"]}, {0: ["Mean"]}),
    ],
)
def test_ctr_aliases_are_compatible_on_resume_and_warm_start(tmp_path, key, alias, canonical, changed):
    data, label, params = _training_data(combination=key == "combinations_ctr")
    snapshot = tmp_path / "partial.ctb"
    first = ctboost.train(
        data, {**params, key: alias}, label=label, num_boost_round=2, snapshot_path=snapshot,
    )
    for continuation in (
        {"resume_from_snapshot": snapshot, "num_boost_round": 3},
        {"init_model": first, "num_boost_round": 1},
    ):
        for value in (alias, canonical):
            model = ctboost.train(data, {**params, key: value}, label=label, **continuation)
            assert model.num_iterations_trained == 3
        with pytest.raises(ValueError, match="feature-pipeline parameters"):
            ctboost.train(data, {**params, key: changed}, label=label, **continuation)
