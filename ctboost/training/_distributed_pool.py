"""Feature-pipeline preparation for distributed training."""

from __future__ import annotations

import os
import pickle
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import numpy as np

from ..core import Pool, _clone_pool
from ..core.pandas_categories import _category_key
from ..feature_pipeline import FeaturePipeline
from ._distributed_config import (
    _feature_pipeline_from_params,
    _merge_raw_feature_pipeline_shards,
    _serialize_raw_feature_pipeline_shard,
)
from ._distributed_payloads import _distributed_allgather_value, _gather_metadata
from ._distributed_storage_io import _open_published_file
from .weights import _class_counts


def _shared_categories(shards):
    vocabularies = [shard["categories"] or {} for shard in shards]
    reference = vocabularies[0]
    if any(v.keys() != reference.keys() for v in vocabularies):
        raise ValueError("distributed shards must agree on pandas categorical columns")
    # Keep an explicit shared category order, including unused categories.
    # Otherwise use the same deterministic union on every rank.
    result = {}
    for column, tokens in reference.items():
        if all(v[column] == tokens for v in vocabularies):
            result[column] = tokens
        else:
            labels = {_category_key(t): t for v in vocabularies for t in v[column]}
            try:
                keys = sorted(labels)
            except TypeError:
                keys = sorted(labels, key=repr)
            result[column] = [labels[key] for key in keys]
    return result or None


def _group_summary(pool: Pool):
    if pool.group_id is None:
        return None
    labels = pool._identifier_values.get("group_id")
    if labels is None:
        return {"encoded": False, "values": np.unique(pool.group_id).tolist()}
    # Match the original identities, not the per-shard factorization codes.
    return {"encoded": True, "values": [repr(label) for label in labels.tolist()]}


def _align_groups(pool, summaries, rank):
    if all(summary is None for summary in summaries):
        return pool
    if any(summary is None for summary in summaries):
        raise ValueError("distributed shards must either all include group_id or all omit it")
    if any(summary["encoded"] != summaries[0]["encoded"] for summary in summaries):
        raise ValueError("distributed group_id cannot mix integer and encoded IDs")
    seen = set()
    offset = 0
    for index, summary in enumerate(summaries):
        values = summary["values"]
        if not seen.isdisjoint(values):
            raise ValueError(
                "distributed ranking/group training requires each group_id to live on exactly one rank"
            )
        seen.update(values)
        if index < rank:
            offset += len(values)
    if not summaries[0]["encoded"]:
        return pool
    # A query cannot straddle ranks. Disjoint ranges preserve membership and
    # leave caller-owned IDs untouched, including in reusable prepared pools.
    return _clone_pool(pool, group_id=pool.group_id + offset)


def _align_distributed_pools(pool, eval_pools, distributed, *, count_classes):
    counts = _class_counts(pool.label) if count_classes else {}
    local = {
        "categories": pool._pandas_categories,
        "class_counts": list(counts.items()),
        "groups": [_group_summary(p) for p in (pool, *eval_pools)],
    }
    shards = _gather_metadata(distributed, "training_metadata", local)
    categories = _shared_categories(shards)
    if any(len(s["groups"]) != len(local["groups"]) for s in shards):
        raise ValueError("distributed shards must agree on evaluation set count")
    aligned = []
    for index, p in enumerate((pool, *eval_pools)):
        p = p._align_pandas_categories(categories)
        aligned.append(_align_groups(p, [s["groups"][index] for s in shards], distributed["rank"]))
    global_counts = Counter()
    for shard in shards:
        global_counts.update(dict(shard["class_counts"]))
    return aligned[0], aligned[1:], dict(global_counts) if count_classes else None


def _atomic_pickle_dump(path: Path, value: Any) -> None:
    """Publish a pickle only after its complete payload is durable."""

    temporary_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary_path.open("wb") as stream:
            pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _prepare_transformed_training_pool(
    data: Any,
    label: Any,
    *,
    cat_features: List[int],
    weight: Any,
    group_id: Any,
    group_weight: Any,
    subgroup_id: Any,
    baseline: Any,
    pairs: Any,
    pairs_weight: Any,
    feature_names: Optional[List[str]],
    column_roles: Any,
    feature_metadata: Optional[Mapping[str, Any]],
    categorical_schema: Optional[Mapping[str, Any]],
    params: Mapping[str, Any],
) -> Pool:
    del params
    return Pool(
        data=np.asarray(data, dtype=np.float32),
        label=np.asarray(label, dtype=np.float32).reshape(-1),
        cat_features=list(cat_features),
        weight=weight,
        group_id=group_id,
        group_weight=group_weight,
        subgroup_id=subgroup_id,
        baseline=baseline,
        pairs=pairs,
        pairs_weight=pairs_weight,
        feature_names=None if feature_names is None else list(feature_names),
        column_roles=column_roles,
        feature_metadata=feature_metadata,
        categorical_schema=categorical_schema,
        _releasable_feature_storage=True,
    )

def _fit_distributed_feature_pipeline(
    pipeline: FeaturePipeline, data: Any, label: Any, distributed: Dict[str, Any], *,
    feature_names: Optional[List[str]] = None,
):
    """Fit once in rank order and return the training columns for this rank."""
    local_shard = _serialize_raw_feature_pipeline_shard(data, label, feature_names)
    if distributed["backend"] == "tcp":
        shard_payloads = _distributed_allgather_value(
            distributed,
            f"{distributed['run_id']}/feature_pipeline/fit",
            local_shard,
        )
    else:
        run_root = Path(distributed["root"]) / distributed["run_id"]
        run_root.mkdir(parents=True, exist_ok=True)
        shard_path = run_root / f"feature_pipeline_rank_{distributed['rank']:05d}.pkl"
        _atomic_pickle_dump(shard_path, local_shard)

        shard_paths = [
            run_root / f"feature_pipeline_rank_{rank:05d}.pkl"
            for rank in range(distributed["world_size"])
        ]
        deadline = time.monotonic() + float(distributed["timeout"])
        while any(not path.exists() for path in shard_paths):
            if time.monotonic() >= deadline:
                raise TimeoutError("timed out waiting for distributed feature-pipeline shards")
            time.sleep(0.1)
        shard_payloads = []
        for path in shard_paths:
            with _open_published_file(path) as stream:
                shard_payloads.append(pickle.load(stream))

    merged = _merge_raw_feature_pipeline_shards(shard_payloads)
    row_counts = [int(np.asarray(shard["data"], dtype=object).shape[0]) for shard in shard_payloads]
    row_offsets = np.cumsum([0, *row_counts])
    transformed_data, transformed_cat_features, transformed_feature_names = pipeline.fit_transform_array(
        merged["data"],
        merged["label"],
        feature_names=merged["feature_names"],
    )
    row_begin = int(row_offsets[distributed["rank"]])
    row_end = int(row_offsets[distributed["rank"] + 1])
    return transformed_data[row_begin:row_end], transformed_cat_features, transformed_feature_names


def _prepare_distributed_feature_pipeline_pool(
    data: Any,
    label: Any,
    *,
    group_id: Any,
    weight: Any,
    group_weight: Any,
    subgroup_id: Any,
    baseline: Any,
    pairs: Any,
    pairs_weight: Any,
    feature_names: Optional[List[str]],
    column_roles: Any,
    feature_metadata: Optional[Mapping[str, Any]],
    categorical_schema: Optional[Mapping[str, Any]],
    params: Mapping[str, Any],
    distributed: Dict[str, Any],
    pipeline: Optional[FeaturePipeline] = None,
) -> tuple[Pool, FeaturePipeline]:
    if pipeline is None:
        pipeline = _feature_pipeline_from_params(params)
    transformed_data, transformed_cat_features, transformed_feature_names = (
        _fit_distributed_feature_pipeline(pipeline, data, label, distributed, feature_names=feature_names)
    )
    local_pool = _prepare_transformed_training_pool(
        transformed_data,
        np.asarray(label, dtype=np.float32).reshape(-1),
        cat_features=list(transformed_cat_features),
        weight=weight,
        group_id=group_id,
        group_weight=group_weight,
        subgroup_id=subgroup_id,
        baseline=baseline,
        pairs=pairs,
        pairs_weight=pairs_weight,
        feature_names=list(transformed_feature_names),
        column_roles=column_roles,
        feature_metadata=feature_metadata,
        categorical_schema=categorical_schema,
        params=params,
    )
    local_pool._feature_pipeline = pipeline
    return local_pool, pipeline

