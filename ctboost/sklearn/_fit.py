"""Fit-time mixin for ctboost.sklearn."""

from __future__ import annotations

from typing import Any, Dict, Iterable, Optional

import numpy as np

from ..core import Pool
from ..core.columnar import _array_protocol_to_numpy
from ..core.normalization import _is_pandas_dataframe
from ..core.pandas_categories import align_pandas_categories, pandas_category_schema
from ..feature_pipeline import FeaturePipeline
from ..training import _apply_sample_weight_to_pool, _normalize_eval_sets, _pool_from_data_and_label, train
from ..training._distributed_pool import _fit_distributed_feature_pipeline
from ..training.distributed import _distributed_collective_context, _normalize_distributed_config
from ..training.eval_metrics import (
    _eval_metric_direction,
    _metric_higher_is_better,
    _normalize_eval_metrics,
)
from ..training.objectives import ObjectiveSpec, _with_native_objective
from ..training.booster import Booster
from ..training.resume import _resolve_resume_snapshot_path
from ..training._pool_build import (
    _assert_compatible_feature_pipeline,
    _resolve_init_model_pipeline,
)
from .serialization import PathLike


class _BaseFitMixin:
        def _fit_impl(
            self,
            X: Any,
            y: Any = None,
            *,
            group_id: Any = None,
            group_weight: Any = None,
            subgroup_id: Any = None,
            baseline: Any = None,
            pairs: Any = None,
            pairs_weight: Any = None,
            init_model: Any = None,
            sample_weight: Any = None,
            eval_set: Any = None,
            eval_names: Any = None,
            early_stopping_rounds: Optional[int] = None,
            early_stopping_metric: Optional[Any] = None,
            early_stopping_name: Optional[str] = None,
            callbacks: Optional[Iterable[Any]] = None,
            learning_rate_schedule: Any = None,
            snapshot_path: Optional[PathLike] = None,
            snapshot_interval: int = 1,
            snapshot_save_best_only: bool = False,
            snapshot_model_format: Optional[str] = None,
            resume_from_snapshot: Any = None,
            objective: Any,
            num_classes: int = 1,
            extra_train_params: Optional[Dict[str, Any]] = None,
        ) -> Any:
            if not hasattr(X, "shape"):
                X = _array_protocol_to_numpy(X)
            raw_feature_count, raw_feature_names = self._input_feature_metadata(X)
            resolved_eval_sets = _normalize_eval_sets(eval_set)
            resolved_init_model = init_model
            if resolved_init_model is None and self.warm_start and hasattr(self, "_booster"):
                resolved_init_model = self._booster
            init_pipeline = _resolve_init_model_pipeline(resolved_init_model)
            if self._uses_feature_pipeline():
                if isinstance(X, Pool):
                    raise ValueError("feature pipeline parameters require raw array or DataFrame input")
                if y is None:
                    raise ValueError("y must be provided when feature pipeline parameters are enabled")
                if any(isinstance(entry, Pool) for entry in resolved_eval_sets):
                    raise ValueError("feature pipeline parameters require raw eval_set input, not a Pool")
                configured_pipeline = self._build_feature_pipeline()
                if init_pipeline is None:
                    self._feature_pipeline = configured_pipeline
                    distributed = _normalize_distributed_config(vars(self))
                    if distributed is None:
                        transformed = self._feature_pipeline.fit_transform_array(X, y)
                    else:
                        with _distributed_collective_context(distributed):
                            transformed = _fit_distributed_feature_pipeline(
                                self._feature_pipeline, X, y, distributed
                            )
                    transformed_X, transformed_cat_features, transformed_feature_names = transformed
                else:
                    _assert_compatible_feature_pipeline(
                        init_pipeline, configured_pipeline.to_state()
                    )
                    # Preserve the fitted preprocessing space used by the seed
                    # trees.  Cloning avoids mutating the init model; transform
                    # must not learn unseen categories or recompute CTR state.
                    self._feature_pipeline = FeaturePipeline.from_state(
                        init_pipeline.to_state()
                    )
                    transformed_X, transformed_cat_features, transformed_feature_names = (
                        self._feature_pipeline.transform_array(X)
                    )
                train_pool = Pool(
                    data=transformed_X,
                    label=y,
                    cat_features=transformed_cat_features,
                    group_id=group_id,
                    group_weight=group_weight,
                    subgroup_id=subgroup_id,
                    baseline=baseline,
                    pairs=pairs,
                    pairs_weight=pairs_weight,
                    feature_names=transformed_feature_names,
                    _releasable_feature_storage=True,
                )
                train_pool._feature_pipeline = self._feature_pipeline
                eval_pools = []
                for resolved_eval_set in resolved_eval_sets:
                    if len(resolved_eval_set) == 2:
                        X_eval, y_eval = resolved_eval_set
                        group_eval = None
                    else:
                        X_eval, y_eval, group_eval = resolved_eval_set
                    eval_pools.append(
                        self._feature_pipeline.transform_pool(
                            X_eval,
                            y_eval,
                            group_id=group_eval,
                        )
                    )
            else:
                self._feature_pipeline = None
                seed_booster = getattr(resolved_init_model, "_booster", resolved_init_model)
                fitted_cat_features = None
                fitted_categories = None
                if seed_booster is None and resume_from_snapshot and _is_pandas_dataframe(X):
                    snapshot = _resolve_resume_snapshot_path(resume_from_snapshot, snapshot_path)
                    seed_booster = Booster.load_model(snapshot)
                if seed_booster is None:
                    category_schema = pandas_category_schema(X)
                else:
                    # Earlier models have no fitted vocabulary. Keep their code
                    # space intact on continuation as well as on prediction.
                    data_schema = getattr(seed_booster, "data_schema", {})
                    saved_schema = data_schema.get("categorical_schema")
                    category_schema = None
                    if isinstance(saved_schema, dict) and any(
                        isinstance(column, dict) and (
                            "pandas_category_labels" in column or "pandas_category_labels_by_position" in column
                        )
                        for column in saved_schema.values()
                    ):
                        category_schema = saved_schema
                        fitted_cat_features = data_schema.get("cat_features")
                        fitted_categories = data_schema.get("pandas_categories")
                        if not fitted_categories:
                            X = align_pandas_categories(X, category_schema, fitted_cat_features)
                train_pool = (
                    X
                    if (
                        isinstance(X, Pool)
                        and y is None
                        and group_id is None
                        and group_weight is None
                        and subgroup_id is None
                        and baseline is None
                        and pairs is None
                        and pairs_weight is None
                        and category_schema is None
                    )
                    else _pool_from_data_and_label(
                        X,
                        y,
                        group_id=group_id,
                        group_weight=group_weight,
                        subgroup_id=subgroup_id,
                        baseline=baseline,
                        pairs=pairs,
                        pairs_weight=pairs_weight,
                        cat_features=fitted_cat_features,
                        categorical_schema=category_schema,
                    )
                )
                legacy_categories = fitted_cat_features is not None and not fitted_categories
                if legacy_categories:
                    # The older encoder returns a DataFrame of prepared codes.
                    # Those codes are not the original pandas category labels.
                    train_pool._pandas_categories = None
                elif fitted_categories:
                    train_pool = train_pool._align_pandas_categories(fitted_categories)
                eval_pools = []
                for resolved_eval_set in resolved_eval_sets:
                    if isinstance(resolved_eval_set, Pool):
                        eval_pools.append(resolved_eval_set)
                    else:
                        X_eval, y_eval = resolved_eval_set[:2]
                        group_eval = resolved_eval_set[2] if len(resolved_eval_set) == 3 else None
                        eval_pools.append(_pool_from_data_and_label(
                            align_pandas_categories(X_eval, category_schema, train_pool.cat_features)
                            if legacy_categories else X_eval, y_eval,
                            group_id=group_eval,
                            cat_features=train_pool.cat_features if category_schema else None,
                        ))
    
            train_pool = _apply_sample_weight_to_pool(train_pool, sample_weight)
            if not eval_pools:
                eval_arg = None
            elif len(eval_pools) == 1:
                eval_arg = eval_pools[0]
            else:
                eval_arg = eval_pools
            configured_loss = self.loss_function
            if callable(configured_loss) or isinstance(configured_loss, ObjectiveSpec):
                resolved_objective = _with_native_objective(configured_loss, objective)
            else:
                resolved_objective = objective if num_classes > 2 else (configured_loss or objective)
            train_params = {
                "iterations": self.iterations,
                "learning_rate": self.learning_rate,
                "max_depth": self.max_depth,
                "alpha": self.alpha,
                "lambda_l2": self.lambda_l2,
                "subsample": self.subsample,
                "bootstrap_type": self.bootstrap_type,
                "bagging_temperature": self.bagging_temperature,
                "boosting_type": self.boosting_type,
                "drop_rate": self.drop_rate,
                "skip_drop": self.skip_drop,
                "max_drop": self.max_drop,
                "monotone_constraints": self.monotone_constraints,
                "interaction_constraints": self.interaction_constraints,
                "colsample_bytree": self.colsample_bytree,
                "feature_weights": self.feature_weights,
                "first_feature_use_penalties": self.first_feature_use_penalties,
                "random_strength": self.random_strength,
                "grow_policy": self.grow_policy,
                "max_leaves": self.max_leaves,
                "min_samples_split": self.min_samples_split,
                "min_data_in_leaf": self.min_data_in_leaf,
                "min_child_weight": self.min_child_weight,
                "gamma": self.gamma,
                "max_leaf_weight": self.max_leaf_weight,
                "leaf_estimation_iterations": self.leaf_estimation_iterations,
                "multi_strategy": self.multi_strategy,
                "leaf_estimation_backtracking": self.leaf_estimation_backtracking,
                "multiclass_leaf_solver": self.multiclass_leaf_solver,
                "multiclass_feature_test": self.multiclass_feature_test,
                "feature_test": self.feature_test,
                "feature_test_bins": self.feature_test_bins,
                "feature_test_adjustment": self.feature_test_adjustment,
                "max_bins": self.max_bins,
                "max_bin_by_feature": self.max_bin_by_feature,
                "border_selection_method": self.border_selection_method,
                "nan_mode_by_feature": self.nan_mode_by_feature,
                "feature_borders": self.feature_borders,
                "boost_from_average": self.boost_from_average,
                "base_score": self.base_score,
                "random_seed": self.random_seed,
                "objective": resolved_objective,
                "num_classes": num_classes,
                "quantile_alpha": self.quantile_alpha,
                "huber_delta": self.huber_delta,
                "tweedie_variance_power": self.tweedie_variance_power,
                "nan_mode": self.nan_mode,
                "task_type": self.task_type,
                "devices": self.devices,
                "distributed_world_size": self.distributed_world_size,
                "distributed_rank": self.distributed_rank,
                "distributed_root": self.distributed_root,
                "distributed_run_id": self.distributed_run_id,
                "distributed_timeout": self.distributed_timeout,
                "verbose": self.verbose,
            }
            if self.eval_metric is not None:
                train_params["eval_metric"] = self.eval_metric
            if extra_train_params:
                train_params.update(extra_train_params)
            self._booster = train(
                train_pool,
                train_params,
                num_boost_round=self.iterations,
                eval_set=eval_arg,
                eval_names=eval_names,
                early_stopping_rounds=early_stopping_rounds,
                early_stopping_metric=early_stopping_metric,
                early_stopping_name=early_stopping_name,
                callbacks=callbacks,
                learning_rate_schedule=learning_rate_schedule,
                snapshot_path=snapshot_path,
                snapshot_interval=snapshot_interval,
                snapshot_save_best_only=snapshot_save_best_only,
                snapshot_model_format=snapshot_model_format,
                resume_from_snapshot=resume_from_snapshot,
                init_model=resolved_init_model,
            )
            if self._feature_pipeline is not None:
                self._booster._feature_pipeline = self._feature_pipeline
            self.n_features_in_ = raw_feature_count
            self.n_transformed_features_ = train_pool.num_cols
            if raw_feature_names is None:
                if hasattr(self, "feature_names_in_"):
                    del self.feature_names_in_
            else:
                self.feature_names_in_ = np.asarray(raw_feature_names, dtype=object)
            self.best_iteration_ = self._booster.best_iteration
            self.evals_result_ = self._booster.evals_result_
            self.best_score_ = self._compute_best_score()
            return self
        @property
        def data_schema_(self) -> Dict[str, Any]:
            return self._booster.data_schema
        def _compute_best_score(self) -> Dict[str, Any]:
            result: Dict[str, Any] = {}
            evals_result = self._booster.evals_result_
            best_index = self.best_iteration_ if self.best_iteration_ >= 0 else len(self._booster.loss_history) - 1
            if best_index < 0:
                return result
            metric_params = {
                "quantile_alpha": self.quantile_alpha,
                "huber_delta": self.huber_delta,
                "tweedie_variance_power": self.tweedie_variance_power,
            }
            configured_metrics = _normalize_eval_metrics(self.eval_metric)
            configured_directions = {
                str(metric["name"]).lower(): _eval_metric_direction(metric, metric_params)
                for metric in configured_metrics
            }
            for dataset_name, metric_histories in evals_result.items():
                dataset_scores = {}
                for metric_name, history in metric_histories.items():
                    # Pruning can discard every round observed by a validation
                    # set that was added during a warm start.
                    if not history or np.isnan(history).all():
                        continue
                    normalized_metric_name = str(metric_name).lower()
                    direction = (
                        False
                        if normalized_metric_name == "loss"
                        else configured_directions.get(normalized_metric_name)
                    )
                    if direction is None:
                        try:
                            direction = _metric_higher_is_better(metric_name, metric_params)
                        except (RuntimeError, ValueError):
                            direction = None
                    if direction is None:
                        resolved_index = min(best_index, len(history) - 1)
                        if np.isnan(history[resolved_index]):
                            continue
                        dataset_scores[metric_name] = float(history[resolved_index])
                    elif direction:
                        dataset_scores[metric_name] = float(np.nanmax(history))
                    else:
                        dataset_scores[metric_name] = float(np.nanmin(history))
                if not dataset_scores:
                    continue
                result[dataset_name] = dataset_scores
            return result
