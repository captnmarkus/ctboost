"""Numerical checks against direct likelihoods and equivalent weighted fits."""

import numpy as np
import pytest

import ctboost
import ctboost._core as _core


@pytest.mark.parametrize("initializer", [{}, {"base_score": 0.0}, {"boost_from_average": False}])
@pytest.mark.parametrize("invalid", [-1.0, 2.0])
def test_logloss_validates_each_training_and_validation_label(initializer, invalid):
    X = np.arange(32, dtype=np.float32)[:, None]
    y = (X[:, 0] > 23).astype(np.float32)
    bad = y * invalid
    params = {"objective": "Logloss", "eval_metric": "AUC", **initializer}
    for train_y, valid_y in [(bad, y), (y, bad)]:
        with pytest.raises(ValueError, match="binary labels"):
            ctboost.train(ctboost.Pool(X, train_y), params, eval_set=(X, valid_y), num_boost_round=1)
    with pytest.raises(ValueError, match="binary labels"):
        _core._debug_compute_objective("Logloss", y, bad)
    with pytest.raises(ValueError, match="binary labels"):
        _core._evaluate_metric(y, bad, np.ones_like(y), "Logloss")


@pytest.mark.parametrize("callback", [False, True])
@pytest.mark.parametrize("label", [0.0, 1.0])
def test_binary_early_stopping_distinguishes_large_margins(callback, label):
    X = np.zeros((32, 1), dtype=np.float32)
    y = np.full(len(X), label, dtype=np.float32)
    baseline = np.full_like(y, 20.0 if label == 0 else -20.0)
    valid = ctboost.Pool(X, y, baseline=baseline)
    model = ctboost.train(
        ctboost.Pool(X, y),
        {"objective": "Logloss", "learning_rate": 0.25, "boost_from_average": False},
        num_boost_round=5,
        eval_set=valid,
        early_stopping_rounds=2,
        callbacks=[lambda env: False] if callback else None,
    )
    assert model.best_iteration == 4
    assert np.all(np.diff(model.eval_loss_history) < 0)
    margin = float(model.predict(valid)[0])
    assert model.eval_loss_history[-1] == pytest.approx(np.logaddexp(0.0, (1 - 2 * label) * margin))


def test_weighted_logloss_accepts_soft_labels_without_probability_clipping():
    x = np.array([1000, -1000, 17, -17], dtype=np.float32)
    y = np.array([0, 1, 0.25, 0.75], dtype=np.float32)
    weights = np.array([2, 1, 1, 3], dtype=np.float32)
    expected = np.average(np.logaddexp(0.0, x.astype(float)) - x * y, weights=weights)
    assert _core._evaluate_metric(x, y, weights, "Logloss") == pytest.approx(expected)


def _cox_reference(margins, labels, weights):
    """Direct event-by-event computation with tied event and censoring times."""
    margins = margins.astype(float)
    gradient = np.zeros(len(labels))
    curvature = np.zeros(len(labels))
    loss = 0.0
    for event in np.flatnonzero((labels > 0) & (weights > 0)):
        active = (np.abs(labels) >= labels[event]) & (weights > 0)
        offset = margins[active].max()
        risk = weights[active] * np.exp(margins[active] - offset)
        probability = risk / risk.sum()
        loss += weights[event] * (np.log(risk.sum()) + (offset - margins[event]))
        gradient[active] += weights[event] * probability
        gradient[event] -= weights[event]
        curvature[active] += weights[event] * probability * (1 - probability)
    return loss / weights[labels > 0].sum(), gradient, curvature


@pytest.mark.parametrize("shift", [0, -20, -35, 400, 800, None])
def test_cox_loss_and_derivatives_use_each_risk_sets_own_scale(shift):
    labels = np.array([4, -3, 2, 1, 2, -2], dtype=np.float32)
    if shift is None:
        # A global maximum shift would underflow the risk sets for later events.
        x = np.array([-810, -804, -808, 40, -808, -805], dtype=np.float32)
    else:
        x = np.array([0.75, -0.5, 0.25, -0.75, 0.5, 0.25], dtype=np.float32) + shift
    weights = np.ones_like(x)
    loss, g, h = _cox_reference(x, labels, weights)
    assert _core._evaluate_metric(x, labels, weights, "Cox") == pytest.approx(loss, abs=1e-10)
    gradient, curvature = _core._debug_compute_objective("Cox", x, labels)
    np.testing.assert_allclose(gradient, g, atol=1e-7)
    np.testing.assert_allclose(curvature, h, atol=1e-7)


@pytest.mark.parametrize("steps", [1, 2, 3, 4, 5])
def test_weighted_cox_matches_direct_newton_updates_and_replicated_likelihood(steps):
    y = np.tile(np.array([4, -3, 2, 1, 2, -2], dtype=np.float32), 8)
    weights = np.tile(np.array([2, 3, 1, 4, 0, 2], dtype=np.int64), 8)
    X = (np.abs(y) <= 2).astype(np.float32)[:, None]
    expanded = np.repeat(np.arange(len(y)), weights)
    params = dict(objective="Cox", learning_rate=0.25, alpha=1.0, max_depth=1,
                  leaf_estimation_iterations=steps)
    model = ctboost.train(ctboost.Pool(X, y, weight=weights), params, num_boost_round=2)
    raw = model.predict(X)
    # There is only one possible split. Evaluate the regularized update
    # directly for each leaf using the diagonal Hessian of the weighted loss.
    margins = np.zeros(len(y))
    for _ in range(2):
        update = np.zeros(len(y))
        for _ in range(steps):
            _, g, h = _cox_reference(margins + update, y, weights)
            for value in (0, 1):
                rows = X[:, 0] == value
                update[rows] -= (g[rows].sum() + update[rows]) / (h[rows].sum() + 1.0)
        margins += 0.25 * update
    np.testing.assert_allclose(raw, margins, atol=1e-6)
    expected, _, _ = _cox_reference(raw, y, weights)
    assert model.loss_history[-1] == pytest.approx(expected)
    replicated = _core._evaluate_metric(raw[expanded], y[expanded], np.ones_like(y[expanded]), "Cox")
    assert replicated == pytest.approx(expected)


def test_cox_requires_effective_events():
    with pytest.raises(ValueError, match="observed event with positive weight"):
        ctboost.train(
            ctboost.Pool(np.zeros((2, 1)), [1, -2], weight=[0, 1]),
            {"objective": "Cox"}, num_boost_round=1,
        )


@pytest.mark.parametrize("steps", [1, 2, 3, 4, 5])
def test_pairlogit_uses_both_endpoint_weights_in_all_leaf_updates(steps):
    groups = np.repeat(np.arange(32), 3)
    y = np.tile(np.array([1, 0, 0], dtype=np.float32), 32)
    X = y[:, None]
    weights = np.tile([1.0, 4.0, 0.0], 32)
    rows = np.arange(len(y)).reshape(-1, 3)
    active = rows[:, [0, 1]]
    both = np.vstack([active, rows[:, [0, 2]]])
    params = dict(objective="PairLogit", alpha=1.0, max_depth=1, learning_rate=1.0,
                  lambda_l2=1.0, leaf_estimation_iterations=steps)
    # Each active pair has mass sqrt(1 * 4) = 2. The third document has zero mass.
    control = ctboost.train(
        ctboost.Pool(X, y, group_id=groups, pairs=active, pairs_weight=np.full(32, 2.0)),
        params, num_boost_round=1,
    )
    expected = control.predict(X)
    assert np.ptp(expected) > 0
    if steps == 1:
        np.testing.assert_allclose(expected[:2], [32 / 17, -32 / 17], atol=1e-6)
    for pairs in (active, both, None):
        model = ctboost.train(
            ctboost.Pool(X, y, group_id=groups, pairs=pairs, weight=weights),
            params, num_boost_round=1,
        )
        np.testing.assert_allclose(model.predict(X), expected, atol=1e-6)


def test_pairlogit_large_margin_and_unequal_nonzero_endpoint_weights():
    x = np.array([-1000, 0, 1, 0], dtype=np.float32)
    y = np.array([1, 0, 1, 0], dtype=np.float32)
    weights = np.array([1, 4, 4, 9], dtype=np.float32)
    groups = np.array([0, 0, 1, 1], dtype=np.int64)
    value = _core._evaluate_metric(x, y, weights, "PairLogit", 1, groups)
    assert value == pytest.approx((2 * 1000 + 6 * np.logaddexp(0.0, -1.0)) / 8)


@pytest.mark.parametrize("objective", ["PairLogit", "LambdaMART"])
def test_ranking_query_weights_match_group_weights(objective):
    groups = np.repeat(np.arange(80), 2)
    y = np.tile(np.array([1, 0], dtype=np.float32), 80)
    X = np.tile(np.array([1, 0, 0, 1], dtype=np.float32), 40)[:, None]
    weights = np.tile([3.0, 3.0, 1.0, 1.0], 40)
    params = dict(objective=objective, alpha=1.0, max_depth=1, learning_rate=0.3,
                  eval_metric=["NDCG", "PairLogit", "MAP", "MRR"])
    row = ctboost.Pool(X, y, group_id=groups, weight=weights)
    group = ctboost.Pool(X, y, group_id=groups, group_weight=weights)
    a = ctboost.train(row, params, num_boost_round=3, eval_set=row)
    b = ctboost.train(group, params, num_boost_round=3, eval_set=group)
    np.testing.assert_allclose(a.predict(X), b.predict(X), atol=1e-6)
    for name, history in a.evals_result_["validation"].items():
        np.testing.assert_allclose(history, b.evals_result_["validation"][name], atol=1e-6)
    assert a.evals_result_["validation"]["MAP"][-1] == pytest.approx(0.875)
    assert a.evals_result_["validation"]["MRR"][-1] == pytest.approx(0.875)


@pytest.mark.parametrize("metric", ["MAP", "MRR"])
def test_query_metrics_reject_nonuniform_document_weights(metric):
    labels = np.array([0, 1], dtype=np.float32)
    weights = np.array([1, 2], dtype=np.float32)
    with pytest.raises(ValueError, match="uniform within each group_id"):
        _core._evaluate_metric(labels, labels, weights, metric, 1, np.zeros(2, dtype=np.int64))
