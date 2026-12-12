import numpy as np
import pytest

import ctboost

pd = pytest.importorskip("pandas")


@pytest.mark.parametrize("kind", ["raw", "pool", "sklearn"])
def test_implicit_categories_are_independent_of_batch_and_survive_reload(kind, tmp_path):
    frame = pd.DataFrame({"city": ["a", "b"] * 64})
    y = np.tile([0.0, 1.0], 64).astype(np.float32)
    options = dict(max_depth=2, alpha=1.0, learning_rate=0.4, random_seed=4)
    if kind == "sklearn":
        model = ctboost.CTBoostRegressor(iterations=6, **options).fit(frame, y)
    else:
        data = ctboost.Pool(frame, y) if kind == "pool" else frame
        model = ctboost.train(data, dict(options, objective="RMSE"),
                              label=None if kind == "pool" else y, num_boost_round=6)
    expected = model.predict(frame.iloc[:2])
    assert expected[1] > expected[0]
    alone = frame.iloc[[1]]
    reordered = pd.DataFrame({"city": pd.Categorical(["b", "a"], categories=["b", "a"])})
    local = ctboost.Pool(alone)
    for suffix in (".ctb", ".pkl"):
        path = tmp_path / ("saved" + suffix)
        model.save_model(path)
        for predictor in (model, type(model).load_model(path)):
            for batch in (alone, local):
                np.testing.assert_array_equal(predictor.predict(batch), expected[1:])
            np.testing.assert_array_equal(predictor.predict(reordered), expected[::-1])
            unknown = pd.DataFrame({"city": ["unseen", None, "b"]})
            scores = predictor.predict(unknown)
            assert scores[0] == scores[1]
            assert scores[2] == expected[1]
    np.testing.assert_array_equal(local.data, [[0.0]])


def test_eval_and_warm_start_keep_fitted_category_order_and_row_metadata():
    train = pd.DataFrame({"city": pd.Categorical(["a", "b"] * 32, categories=["b", "a"])})
    y = np.tile([0.0, 1.0], 32).astype(np.float32)
    params = {"objective": "RMSE", "alpha": 1.0}
    subset = pd.DataFrame({"city": ["a", "a"]})
    evaluation = ctboost.Pool(subset, [0.0, 0.0], weight=[2.0, 3.0], baseline=[0.1, 0.2])
    prepared = ctboost.prepare_training_data(train, params, label=y, eval_set=evaluation)
    mapped = prepared.eval_pools[0]
    np.testing.assert_array_equal(mapped.data, [[1.0], [1.0]])
    np.testing.assert_array_equal(mapped.weight, evaluation.weight)
    np.testing.assert_array_equal(mapped.baseline, evaluation.baseline)
    initial = ctboost.train(prepared, params, num_boost_round=2)
    continuation = ctboost.prepare_training_data(subset, params, label=[0.0, 0.0], init_model=initial)
    np.testing.assert_array_equal(continuation.pool.data, mapped.data)
    np.testing.assert_array_equal(evaluation.data, [[0.0], [0.0]])


def test_low_level_prediction_rejects_reordered_named_columns():
    frame = pd.DataFrame({"a": np.arange(32), "b": np.arange(32)[::-1]})
    model = ctboost.train(frame, {"objective": "RMSE"}, label=frame["a"], num_boost_round=1)
    with pytest.raises(ValueError, match="feature names and order"):
        model.predict(frame[["b", "a"]])
    np.testing.assert_array_equal(model.predict(frame), model.predict(frame.to_numpy()))


def test_snapshot_validates_recorded_vocabulary_and_accepts_legacy_schema(tmp_path):
    frame = pd.DataFrame({"city": ["a", "b"] * 32})
    y = np.tile([0.0, 1.0], 32).astype(np.float32)
    params = {"objective": "RMSE", "alpha": 1.0}
    path = tmp_path / "snapshot.ctb"
    initial = ctboost.train(frame, params, label=y, num_boost_round=2, snapshot_path=path)
    with pytest.raises(ValueError, match="data_schema"):
        ctboost.train(frame.replace("b", "c"), params, label=y,
                      num_boost_round=4, resume_from_snapshot=path)
    initial._training_metadata["data_schema"].pop("pandas_categories")
    initial.save_model(path)
    resumed = ctboost.train(frame, params, label=y, num_boost_round=4, resume_from_snapshot=path)
    full = ctboost.train(frame, params, label=y, num_boost_round=4)
    np.testing.assert_array_equal(resumed.predict(frame), full.predict(frame))


@pytest.mark.parametrize("as_pool", [False, True])
def test_streamed_pandas_codes_require_consistent_vocabulary(as_pool, tmp_path):
    def batch(city, vocabulary):
        frame = pd.DataFrame({"city": pd.Categorical([city], categories=vocabulary)})
        return ctboost.Pool(frame) if as_pool else frame

    first = batch("b", ["a", "b"])
    second = batch("a", ["a", "b"])
    streamed = ctboost.pool_from_batches([first, second], directory=tmp_path)
    np.testing.assert_array_equal(streamed.data, [[1.0], [0.0]])
    assert streamed.cat_features == [0]
    with pytest.raises(ValueError, match="category vocabularies"):
        ctboost.pool_from_batches([first, batch("a", ["b", "a"])], directory=tmp_path)
