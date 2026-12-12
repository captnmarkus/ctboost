"""Objective-specific weighting helpers for CTBoost."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from ..core import Pool, _clone_pool
from .schema import (
    _is_binary_classification_objective,
    _is_classification_objective,
    _is_ranking_objective,
)

def _combine_weight_arrays(*arrays: Optional[np.ndarray]) -> Optional[np.ndarray]:
    combined: Optional[np.ndarray] = None
    for array in arrays:
        if array is None:
            continue
        resolved = np.asarray(array, dtype=np.float32)
        combined = resolved.copy() if combined is None else combined * resolved
    return combined

def _apply_sample_weight_to_pool(pool: Pool, sample_weight: Optional[Any]) -> Pool:
    if sample_weight is None:
        return pool

    resolved_weight = np.asarray(sample_weight, dtype=np.float32)
    if resolved_weight.ndim != 1:
        raise ValueError("sample_weight must be a 1D array")
    if resolved_weight.shape[0] != len(pool):
        raise ValueError("sample_weight size must match the number of rows")

    combined_weight = _combine_weight_arrays(pool.weight, resolved_weight)
    return _clone_pool(
        pool,
        weight=combined_weight,
        releasable_feature_storage=True,
    )

def _class_counts(labels: np.ndarray) -> Dict[Any, int]:
    unique_labels, counts = np.unique(labels, return_counts=True)
    return dict(zip(unique_labels.tolist(), counts.tolist()))


def _balanced_class_weight(labels: np.ndarray, *, class_counts=None) -> Dict[Any, float]:
    counts = _class_counts(labels) if class_counts is None else class_counts
    total = sum(counts.values())
    return {label: total / (len(counts) * count) for label, count in counts.items()}

def _resolve_class_weight_map(
    labels: np.ndarray,
    class_weights: Optional[Any],
    auto_class_weights: Optional[str],
    *,
    class_counts: Optional[Mapping[Any, int]] = None,
) -> Optional[Dict[Any, float]]:
    if class_weights is not None and auto_class_weights is not None:
        raise ValueError("class_weights and auto_class_weights cannot be used together")

    if auto_class_weights is not None:
        normalized = str(auto_class_weights).lower()
        if normalized != "balanced":
            raise ValueError("auto_class_weights must be 'balanced'")
        return _balanced_class_weight(labels, class_counts=class_counts)

    if class_weights is None:
        return None

    if isinstance(class_weights, Mapping):
        return {
            key.item() if hasattr(key, "item") else key: float(value)
            for key, value in class_weights.items()
        }

    weight_values = np.asarray(class_weights, dtype=np.float32).reshape(-1)
    unique_labels = sorted(class_counts) if class_counts is not None else np.unique(labels).tolist()
    if weight_values.shape[0] != len(unique_labels):
        raise ValueError("class_weights must match the number of unique labels")
    return {
        label.item() if hasattr(label, "item") else label: float(weight)
        for label, weight in zip(unique_labels, weight_values.tolist())
    }

def _resolve_objective_weighting(
    pool: Pool,
    params: Mapping[str, Any],
    objective_name: str,
    *,
    class_counts: Optional[Mapping[Any, int]] = None,
) -> Optional[Dict[str, Any]]:
    if (
        params.get("class_weights") is None
        and params.get("auto_class_weights") is None
        and params.get("scale_pos_weight") is None
    ):
        return None

    if not _is_classification_objective(objective_name):
        raise ValueError("class weighting parameters require a classification objective")

    labels = np.asarray(pool.label)
    if labels.ndim != 1:
        raise ValueError("classification labels must be a 1D array")

    if class_counts is None and (
        params.get("auto_class_weights") is not None or params.get("class_weights") is not None
    ):
        class_counts = _class_counts(labels)
    class_weight_map = _resolve_class_weight_map(
        labels,
        params.get("class_weights"),
        params.get("auto_class_weights"),
        class_counts=class_counts,
    )
    if class_weight_map is not None:
        if set(class_weight_map) != set(class_counts):
            raise ValueError("class_weights must provide a weight for every class in the data")
        for weight in class_weight_map.values():
            if not np.isfinite(weight) or weight <= 0.0:
                raise ValueError("class weights must be positive")

    scale_pos_weight = params.get("scale_pos_weight")
    if scale_pos_weight is not None:
        if not _is_binary_classification_objective(objective_name):
            raise ValueError("scale_pos_weight is only supported for binary classification")
        scale_value = float(scale_pos_weight)
        if not np.isfinite(scale_value) or scale_value <= 0.0:
            raise ValueError("scale_pos_weight must be positive")
        scale_pos_weight = scale_value

    return {
        "class_weight_map": class_weight_map,
        "scale_pos_weight": scale_pos_weight,
    }

def _apply_objective_weights(
    pool: Pool,
    objective_name: str,
    resolved_weighting: Optional[Mapping[str, Any]],
) -> Pool:
    if resolved_weighting is None:
        return pool

    labels = np.asarray(pool.label)
    if labels.ndim != 1:
        raise ValueError("classification labels must be a 1D array")
    objective_weight = np.ones(labels.shape[0], dtype=np.float32)
    class_weight_map = resolved_weighting.get("class_weight_map")
    if class_weight_map is not None:
        unique_labels = {
            label.item() if hasattr(label, "item") else label for label in np.unique(labels).tolist()
        }
        missing_labels = unique_labels - set(class_weight_map)
        if missing_labels:
            raise ValueError("class_weights must provide a weight for every class in the data")
        for label_value, class_weight in class_weight_map.items():
            objective_weight[labels == label_value] *= float(class_weight)

    scale_pos_weight = resolved_weighting.get("scale_pos_weight")
    if scale_pos_weight is not None:
        if not _is_binary_classification_objective(objective_name):
            raise ValueError("scale_pos_weight is only supported for binary classification")
        objective_weight[labels == 1] *= float(scale_pos_weight)

    combined_weight = _combine_weight_arrays(pool.weight, objective_weight)
    return _clone_pool(
        pool,
        weight=combined_weight,
        releasable_feature_storage=True,
    )

def _apply_objective_weights_to_pools(
    pool: Pool,
    eval_pools: List[Pool],
    params: Mapping[str, Any],
    objective_name: str,
    *,
    class_counts: Optional[Mapping[Any, int]] = None,
) -> Tuple[Pool, List[Pool], Dict[str, Any]]:
    resolved_weighting = _resolve_objective_weighting(
        pool, params, objective_name, class_counts=class_counts
    )
    # Keep the effective class map independent of dict order and of whether
    # callers supplied a mapping or a sequence. Row weights are input data.
    weighting = resolved_weighting or {}
    class_map = weighting.get("class_weight_map") or {}
    signature = {
        "auto_class_weights": "balanced" if params.get("auto_class_weights") is not None else None,
        "class_weights": [
            [float(label), float(np.float32(weight))] for label, weight in sorted(class_map.items())
        ],
        "scale_pos_weight": weighting.get("scale_pos_weight"),
    }
    return (
        _apply_objective_weights(pool, objective_name, resolved_weighting),
        [
            _apply_objective_weights(eval_pool, objective_name, resolved_weighting)
            for eval_pool in eval_pools
        ],
        signature,
    )

