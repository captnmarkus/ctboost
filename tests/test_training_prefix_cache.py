"""Compare Python-controlled fits with explicit one-round replay."""

import gc
import weakref

import numpy as np
import pytest

import ctboost
from ctboost.training import _train_python


def _data():
    rng = np.random.default_rng(413)
    x = np.asfortranarray(rng.normal(size=(96, 5)), dtype=np.float32)
    return x, 2 * x[:, 0] - x[:, 1] + 0.3 * x[:, 3]


def _replay(monkeypatch, run):
    with monkeypatch.context() as patch:
        patch.setattr(_train_python, "_start_training_prefix", lambda booster: None)
        return run()


def _result(model, x):
    return (
        model._handle.export_state(),  # Includes trees, RNG, rates and native losses.
        model.evals_result_,
        model.best_iteration,
        model._training_metadata.get("best_score"),
        model.learning_rate_history,
        model.predict(x).tobytes(),
    )


@pytest.mark.parametrize("objective", ["RMSE", "Logloss"])
def test_prefix_preserves_rounds_rates_and_checkpoint(monkeypatch, tmp_path, objective):
    x, y = _data()
    schedule = None
    if objective == "Logloss":
        y = (y > 0).astype(np.float32)
        schedule = [0.2, 0.18, 0.15, 0.1, 0.09, 0.08, 0.07]
    params = {
        "objective": objective, "learning_rate": 0.2, "base_score": [-0.173],
        "max_depth": 3, "alpha": 1.0, "subsample": 0.8, "colsample_bytree": 0.7,
        "random_seed": 13, "first_feature_use_penalties": [0.1] * x.shape[1],
    }

    def run():
        events = []
        checkpoint = tmp_path / "round3.json"

        def observe(env):
            events.append((
                env.iteration, env.learning_rate, env.evaluation_result_list, env.history,
                env.best_iteration, env.best_score, env.model.predict(x).tobytes(),
            ))
            if env.iteration == 1:
                env.model.set_learning_rate(0.037)
            return env.iteration == 4

        model = ctboost.train(
            ctboost.Pool(x, y, weight=np.linspace(0.3, 1.7, len(y))),
            params, num_boost_round=7, eval_set=(x, y), learning_rate_schedule=schedule,
            callbacks=[observe, ctboost.checkpoint_callback(checkpoint, interval=3)],
        )
        assert [event[0] for event in events] == list(range(5))
        assert model.learning_rate_history == (schedule or [0.2, 0.2] + [0.037] * 3)[:5]
        saved = ctboost.load_model(checkpoint)
        assert saved.num_iterations_trained == 3
        assert saved.predict(x).tobytes() == events[2][-1]
        return events, _result(model, x), _result(saved, x)

    assert run() == _replay(monkeypatch, run)


def test_prefix_early_stopping_restores_best_round(monkeypatch):
    x, y = _data()
    metric = ctboost.make_eval_metric(
        lambda prediction, label: 1.0, name="constant",
        higher_is_better=False, allow_early_stopping=True,
    )

    def run():
        rounds = []
        pool = ctboost.Pool(x, y)
        model = ctboost.train(
            pool, {"objective": "RMSE", "alpha": 1.0, "eval_metric": metric},
            num_boost_round=8, eval_set=pool, early_stopping_rounds=3,
            callbacks=[lambda env: rounds.append(env.model.predict(x).tobytes())],
        )
        assert len(rounds) == 4
        assert model.best_iteration == 0 and model.num_iterations_trained == 1
        assert model.predict(x).tobytes() == rounds[0]
        return rounds, _result(model, x)

    assert run() == _replay(monkeypatch, run)


def test_prefix_invalidates_when_caller_mutates_shared_features(monkeypatch):
    def run(mutate=True):
        x, y = _data()
        pool = ctboost.Pool(x, y)
        assert np.shares_memory(x, pool._dense_data_ref)

        def change_rows(env):
            if mutate and env.iteration in (2, 4):
                x[:] *= -1

        model = ctboost.train(
            pool, {"objective": "RMSE", "alpha": 1.0, "max_depth": 2},
            num_boost_round=7, callbacks=[change_rows],
        )
        return _result(model, x)

    replay = _replay(monkeypatch, run)
    assert replay != _replay(monkeypatch, lambda: run(mutate=False))
    assert run() == replay


def test_prefix_preserves_deadline_stop_at_equal_elapsed_times(monkeypatch):
    x, y = _data()

    def run():
        elapsed_times = iter([0.01, 0.02, 0.04, 0.06, 0.08])
        seen = []

        def deadline(env):
            elapsed = next(elapsed_times)
            seen.append(env.iteration)
            return elapsed * (1 + 2 / (env.iteration + 1)) >= 0.1

        model = ctboost.train(
            ctboost.Pool(x, y), {"objective": "RMSE"},
            num_boost_round=10, callbacks=[deadline],
        )
        assert seen == list(range(5))
        assert model.num_iterations_trained == 5
        return _result(model, x)

    assert run() == _replay(monkeypatch, run)


@pytest.mark.parametrize("fail", [False, True])
def test_prefix_lifetime_ends_with_fit_even_if_model_retained(monkeypatch, fail):
    start = _train_python._start_training_prefix
    tokens, models = [], []

    def track(booster):
        token = start(booster)
        if token is None:
            pytest.skip("This build disables the prefix workspace")
        tokens.append(weakref.ref(token))
        return token

    def retain(env):
        assert tokens[0]() is not None
        models.append(env.model)
        if fail and env.iteration == 3:
            raise RuntimeError("callback failed")

    monkeypatch.setattr(_train_python, "_start_training_prefix", track)
    x, y = _data()

    def fit():
        ctboost.train(ctboost.Pool(x, y), {"objective": "RMSE"}, num_boost_round=5, callbacks=[retain])

    if fail:
        with pytest.raises(RuntimeError, match="callback failed") as caught:
            fit()
    else:
        fit()
    gc.collect()
    if fail:
        assert caught.traceback
    assert len(tokens) == 1 and tokens[0]() is None
    assert len(models) == (4 if fail else 5)
    assert np.isfinite(models[-1].predict(x)).all()


@pytest.mark.parametrize("case", ["baseline", "DART", "sparse"])
def test_ineligible_fits_match_replay(monkeypatch, case):
    x, y = _data()
    data = pytest.importorskip("scipy.sparse").csc_matrix(x) if case == "sparse" else x
    baseline = x[:, 2] if case == "baseline" else None
    params = {"objective": "RMSE", "alpha": 1.0}
    if case == "DART":
        params.update(boosting_type="DART", drop_rate=0.8, skip_drop=0.0)

    def run():
        model = ctboost.train(
            ctboost.Pool(data, y, baseline=baseline), params,
            num_boost_round=6, callbacks=[lambda env: False],
        )
        return _result(model, x)

    assert run() == _replay(monkeypatch, run)
