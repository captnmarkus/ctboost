"""Python-surface training loop for ctboost.training."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from ..core import Pool, _clone_pool
from ._distributed_payloads import _distributed_allgather_value, _distributed_broadcast_value
from ._early_stopping import _prune_booster_to_best_iteration
from ._eval_runtime import (
    _collect_prediction_metric_inputs,
    _evaluate_metric_distributed,
    _evaluate_metric_from_inputs,
    _merge_prediction_metric_inputs,
)
from ._train_native import _make_native_booster
from .booster import Booster
from .callbacks import TrainingCallbackEnv
from .objectives import ObjectiveSpec, _custom_objective_callback
from .resume import (
    _best_observed_iteration,
    _initial_evals_result_from_model,
    _initial_learning_rate_history_from_model,
    _initial_metric_history,
    _resolve_learning_rate_for_iteration,
)
from .schema import _pool_schema_metadata


def _start_training_prefix(booster):
    # Older extensions support the same one-round calls without reuse.
    start = getattr(booster, "_start_training_prefix", None)
    return start() if start is not None else None


def _train_with_python_surface(
    *,
    native_params: Dict[str, Any],
    iterations: int,
    init_state: Optional[Dict[str, Any]],
    distributed_quantization_schema: Optional[Dict[str, Any]],
    weighted_pool: Pool,
    weighted_eval_pools: List[Pool],
    class_weighting: Dict[str, Any],
    resolved_eval_names: List[str],
    metric_runtime: Dict[str, Any],
    feature_pipeline: Any,
    resolved_init_model: Any,
    resolved_learning_rate_schedule: Any,
    distributed_config: Optional[Dict[str, Any]],
    custom_objective: Optional[ObjectiveSpec] = None,
) -> Booster:
    init_booster = getattr(resolved_init_model, "_booster", resolved_init_model)
    booster = _make_native_booster(
        native_params,
        iterations,
        native_eval_metric=metric_runtime["native_eval_metric"],
        state=init_state,
        distributed_quantization_schema=distributed_quantization_schema,
    )
    wrapped_booster = Booster(
        booster,
        feature_pipeline=feature_pipeline,
        training_metadata={
            **(getattr(init_booster, "_training_metadata", None) or {}),
            "class_weighting": class_weighting,
        },
    )
    custom_objective_callable = None
    if custom_objective is not None:
        custom_objective_callable = _custom_objective_callback(
            custom_objective,
            weighted_pool,
            native_params,
        )
        objective_metadata = (
            {}
            if wrapped_booster._training_metadata is None
            else dict(wrapped_booster._training_metadata)
        )
        objective_metadata.update(
            objective_name=str(custom_objective.name),
            native_objective_name=str(custom_objective.native_objective),
            custom_objective=True,
        )
        wrapped_booster._training_metadata = objective_metadata
    train_pool_template = _clone_pool(weighted_pool, releasable_feature_storage=True)
    seeded_evals_result = _initial_evals_result_from_model(resolved_init_model)
    seeded_learning_rate_history = _initial_learning_rate_history_from_model(resolved_init_model)
    evals_result: Dict[str, Dict[str, List[float]]] = {
        "learn": {"loss": [float(value) for value in booster.loss_history()]}
    }
    begin_iteration = int(booster.num_iterations_trained())
    for eval_name in resolved_eval_names:
        evals_result[eval_name] = {}
        for metric_name in metric_runtime["eval_metric_names"]:
            evals_result[eval_name][metric_name] = _initial_metric_history(
                seeded_evals_result, init_state, eval_name, metric_name, begin_iteration
            )
    end_iteration = begin_iteration + iterations
    learning_rate_history = (
        [float(value) for value in seeded_learning_rate_history]
        if seeded_learning_rate_history is not None
        else [wrapped_booster.learning_rate] * begin_iteration
    )
    if resolved_learning_rate_schedule is not None and begin_iteration < end_iteration:
        wrapped_booster.set_learning_rate(
            _resolve_learning_rate_for_iteration(
                resolved_learning_rate_schedule,
                iteration=begin_iteration,
                total_iterations=end_iteration,
            )
        )
    if metric_runtime["primary_eval_name"] is not None:
        monitor_history = evals_result[metric_runtime["primary_eval_name"]][metric_runtime["primary_eval_metric"]]
        best_iteration = _best_observed_iteration(monitor_history, metric_runtime["primary_metric_direction"])
        best_score = monitor_history[best_iteration] if best_iteration >= 0 else None
    else:
        monitor_history = []
        best_iteration = begin_iteration - 1 if begin_iteration > 0 else -1
        best_score = float(evals_result["learn"]["loss"][best_iteration]) if best_iteration >= 0 and evals_result["learn"]["loss"] else None
    snapshot_best_dart_ensemble = (
        booster.boosting_type() == "DART"
        and native_params["early_stopping"] > 0
        and metric_runtime["primary_eval_name"] is not None
    )
    if (
        snapshot_best_dart_ensemble
        and begin_iteration > 0
        and wrapped_booster.best_iteration == begin_iteration - 1
        and len(monitor_history) >= begin_iteration
        and not np.isnan(monitor_history[begin_iteration - 1])
    ):
        # A previously rebased, retained checkpoint can have better historical
        # scores from unavailable ensembles. Do not select those again.
        best_iteration = begin_iteration - 1
        best_score = float(monitor_history[best_iteration])
    rebase_dart_checkpoint = (
        snapshot_best_dart_ensemble and 0 <= best_iteration < begin_iteration - 1
    )
    if rebase_dart_checkpoint:
        # Earlier DART rounds have been rescaled in an untrimmed init_model.
        # Its full supplied ensemble is the first checkpoint we can restore.
        eval_index = resolved_eval_names.index(metric_runtime["primary_eval_name"])
        eval_pool = weighted_eval_pools[eval_index]
        metric_spec = next(
            spec for spec in metric_runtime["eval_metric_specs"]
            if spec["name"] == metric_runtime["primary_eval_metric"]
        )
        best_score = _evaluate_metric_distributed(
            distributed_config,
            key=f"{native_params['distributed_run_id']}/dart_resume_baseline/{begin_iteration}",
            metric_name=metric_spec,
            predictions=wrapped_booster.predict(eval_pool),
            pool=eval_pool,
            num_classes=native_params["num_classes"],
            params=native_params,
        )
        best_iteration = begin_iteration - 1
        monitor_history[-1] = best_score
    best_dart_state = (
        dict(booster.export_state())
        if snapshot_best_dart_ensemble and best_iteration >= 0
        else None
    )
    wrapped_booster._set_training_metadata(
        evals_result=evals_result,
        eval_loss_history=monitor_history,
        best_iteration=best_iteration,
        best_score=best_score,
        eval_metric_name=metric_runtime["primary_eval_metric"],
        data_schema=_pool_schema_metadata(weighted_pool),
        learning_rate_history=learning_rate_history,
    )
    stopped_by_early_stopping = False
    callback_stop_requested = False
    # The booster holds only a weak reference. Keep the workspace local so a
    # model returned to the caller never retains its training rows.
    prefix = None
    if (
        iterations > 2
        and init_state is None
        and custom_objective_callable is None
        and distributed_config is None
    ):
        prefix = _start_training_prefix(booster)
    try:
        for _ in range(iterations):
            booster = wrapped_booster._handle
            current_learning_rate = float(wrapped_booster.learning_rate)
            iteration_train_pool = _clone_pool(train_pool_template, releasable_feature_storage=True)
            booster.set_iterations(1)
            if custom_objective_callable is None:
                booster.fit(
                    iteration_train_pool._handle,
                    None,
                    0,
                    booster.num_iterations_trained() > 0,
                )
            else:
                booster.fit_custom_objective(
                    iteration_train_pool._handle,
                    custom_objective_callable,
                    None,
                    0,
                    booster.num_iterations_trained() > 0,
                )
            booster.set_iterations(iterations)
            evals_result["learn"]["loss"] = [float(value) for value in booster.loss_history()]
            current_iteration = int(booster.num_iterations_trained()) - 1
            learning_rate_history.append(current_learning_rate)
            evaluation_result_list: List[tuple[str, str, float, bool]] = [
                ("learn", "loss", float(evals_result["learn"]["loss"][-1]), False)
            ]
            for eval_name, weighted_eval_pool in zip(resolved_eval_names, weighted_eval_pools):
                prediction_inputs = _collect_prediction_metric_inputs(
                    wrapped_booster.predict(weighted_eval_pool),
                    weighted_eval_pool,
                )
                if distributed_config is not None:
                    prediction_inputs = _merge_prediction_metric_inputs(
                        _distributed_allgather_value(
                            distributed_config,
                            f"{native_params['distributed_run_id']}/py_eval/{current_iteration}/{eval_name}",
                            prediction_inputs,
                        )
                    )
                for metric_spec in metric_runtime["eval_metric_specs"]:
                    metric_name = str(metric_spec["name"])
                    metric_value = _evaluate_metric_from_inputs(
                        metric_spec,
                        prediction_inputs,
                        num_classes=native_params["num_classes"],
                        params=native_params,
                    )
                    evals_result[eval_name][metric_name].append(metric_value)
                    evaluation_result_list.append(
                        (
                            eval_name,
                            metric_name,
                            float(metric_value),
                            bool(metric_runtime["metric_directions"][metric_name]),
                        )
                    )
            if metric_runtime["primary_eval_name"] is not None:
                current_score = float(
                    evals_result[metric_runtime["primary_eval_name"]][metric_runtime["primary_eval_metric"]][-1]
                )
                improved = (
                    best_iteration < 0
                    or (metric_runtime["primary_metric_direction"] and current_score > float(best_score))
                    or ((not metric_runtime["primary_metric_direction"]) and current_score < float(best_score))
                )
                if improved:
                    best_iteration = current_iteration
                    best_score = current_score
                    if snapshot_best_dart_ensemble:
                        best_dart_state = dict(booster.export_state())
                elif current_iteration - best_iteration >= native_params["early_stopping"]:
                    stopped_by_early_stopping = native_params["early_stopping"] > 0
            else:
                best_iteration = current_iteration
                best_score = float(evals_result["learn"]["loss"][-1])
            wrapped_booster._set_training_metadata(
                evals_result=evals_result,
                eval_loss_history=(
                    evals_result[metric_runtime["primary_eval_name"]][metric_runtime["primary_eval_metric"]]
                    if metric_runtime["primary_eval_name"] is not None
                    else []
                ),
                best_iteration=best_iteration,
                best_score=best_score,
                eval_metric_name=metric_runtime["primary_eval_metric"],
                data_schema=_pool_schema_metadata(weighted_pool),
                learning_rate_history=learning_rate_history,
            )
            if metric_runtime["callback_list"]:
                env = TrainingCallbackEnv(
                    model=wrapped_booster,
                    iteration=current_iteration,
                    begin_iteration=begin_iteration,
                    end_iteration=end_iteration,
                    evaluation_result_list=evaluation_result_list,
                    history=wrapped_booster.evals_result_,
                    best_iteration=best_iteration,
                    best_score=None if best_score is None else float(best_score),
                    learning_rate=current_learning_rate,
                )
                if distributed_config is None or int(distributed_config["rank"]) == 0:
                    for callback in metric_runtime["callback_list"]:
                        if callback(env):
                            callback_stop_requested = True
                            break
                if distributed_config is not None:
                    callback_stop_requested = bool(
                        _distributed_broadcast_value(
                            distributed_config,
                            f"{native_params['distributed_run_id']}/py_callback_stop/{current_iteration}",
                            value=callback_stop_requested,
                        )
                    )
            if stopped_by_early_stopping or callback_stop_requested:
                break
            next_iteration = current_iteration + 1
            if resolved_learning_rate_schedule is not None and next_iteration < end_iteration:
                wrapped_booster.set_learning_rate(
                    _resolve_learning_rate_for_iteration(
                        resolved_learning_rate_schedule,
                        iteration=next_iteration,
                        total_iterations=end_iteration,
                    )
                )
    finally:
        del prefix
    booster = wrapped_booster._handle
    booster.set_iterations(iterations)
    if rebase_dart_checkpoint and best_dart_state is not None:
        # Keep the native snapshot consistent for pruning and later resumes
        # through the native path, including a changed validation dataset.
        best_dart_state["best_iteration"] = best_iteration
        best_dart_state["best_score"] = best_score
        best_dart_state["eval_loss_history"] = list(monitor_history[:best_iteration + 1])
    if native_params["early_stopping"] > 0 and best_iteration >= 0 and best_iteration + 1 < booster.num_iterations_trained():
        if best_dart_state is not None:
            # Later DART rounds rescale earlier trees, so truncating the current
            # ensemble cannot recover the weights evaluated at the best round.
            booster.load_state(best_dart_state)
        wrapped_booster._handle = _prune_booster_to_best_iteration(booster, best_iteration)
        booster = wrapped_booster._handle
        retained_iterations = best_iteration + 1
        learning_rate_history = learning_rate_history[:retained_iterations]
        evals_result["learn"]["loss"] = evals_result["learn"]["loss"][:retained_iterations]
        for eval_name in resolved_eval_names:
            for metric_name in metric_runtime["eval_metric_names"]:
                evals_result[eval_name][metric_name] = evals_result[eval_name][metric_name][:retained_iterations]
    if rebase_dart_checkpoint:
        final_state = dict(booster.export_state())
        final_state["best_iteration"] = best_iteration
        final_state["best_score"] = best_score
        final_state["eval_loss_history"] = list(
            evals_result[metric_runtime["primary_eval_name"]][metric_runtime["primary_eval_metric"]]
        )
        booster.load_state(final_state)
    wrapped_booster._set_training_metadata(
        evals_result=evals_result,
        eval_loss_history=(
            evals_result[metric_runtime["primary_eval_name"]][metric_runtime["primary_eval_metric"]]
            if metric_runtime["primary_eval_name"] is not None
            else []
        ),
        best_iteration=best_iteration,
        best_score=best_score,
        eval_metric_name=metric_runtime["primary_eval_metric"],
        data_schema=_pool_schema_metadata(weighted_pool),
        learning_rate_history=learning_rate_history,
    )
    return wrapped_booster
