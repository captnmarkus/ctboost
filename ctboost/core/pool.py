"""Pool wrapper for the native CTBoost core."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, List, Mapping, Optional, Tuple

import numpy as np

from .. import _core
from ._handle import _pool_from_handle
from .columnar import (
    _array_protocol_to_numpy,
    _columnar_frame_metadata,
    _columnar_frame_to_numpy,
    _columnar_vector_to_numpy,
    _is_columnar_frame,
    _is_polars_lazy_frame,
)
from .normalization import (
    _is_pandas_dataframe,
    _is_pandas_series,
    _normalize_categorical_features,
    _normalize_column_roles,
    _normalize_json_metadata,
)
from .pandas_categories import _category_key
from .ranking_metadata import (
    _clone_pool,
    _normalize_baseline,
    _normalize_group_id,
    _normalize_group_weight,
    _normalize_identifier_array,
    _normalize_pairs,
)
from .sparse import (
    _dataframe_to_numpy,
    _is_scipy_sparse_matrix,
    _scipy_sparse_to_csc_components,
)


class _CudaQuantizedOwner:
    """Retain the exporter and freeze its synchronization metadata."""

    def __init__(self, source: Any, interface: Mapping[str, Any]) -> None:
        self.source = source
        self.__cuda_array_interface__ = dict(interface)


class Pool:
    """Python wrapper around the native `ctboost::Pool`."""

    @classmethod
    def from_batches(cls, batches: Any, **kwargs: Any) -> "Pool":
        """Assemble a one-pass iterable into a disk-backed numeric pool.

        See :func:`ctboost.pool_from_batches` for accepted batch formats and
        metadata consistency requirements.
        """
        from ..streaming import pool_from_batches

        return pool_from_batches(batches, **kwargs)

    @classmethod
    def from_cuda_quantized(
        cls,
        data: Any,
        quantization_schema: Mapping[str, Any],
        label: Any = None,
        *,
        cat_features: Optional[List[int]] = None,
        weight: Any = None,
        group_id: Any = None,
        group_weight: Any = None,
        subgroup_id: Any = None,
        baseline: Any = None,
        pairs: Any = None,
        pairs_weight: Any = None,
        feature_names: Optional[List[str]] = None,
        column_roles: Any = None,
        feature_metadata: Optional[Mapping[str, Any]] = None,
        categorical_schema: Optional[Mapping[str, Any]] = None,
        _releasable_feature_storage: bool = False,
    ) -> "Pool":
        """Create a device-only Pool from pre-quantized CUDA bins.

        ``data`` must expose CUDA Array Interface version 3 as a 2D, C- or
        Fortran-contiguous uint8/uint16 array. The supplied schema is
        authoritative and must describe every bin exactly. Feature values are
        never copied to host; GPU training makes an owned device-to-device copy.
        """
        interface = getattr(data, "__cuda_array_interface__", None)
        if not isinstance(interface, dict):
            raise TypeError(
                "data must expose __cuda_array_interface__ as a dictionary"
            )
        cuda_owner = (
            data
            if isinstance(data, _CudaQuantizedOwner)
            else _CudaQuantizedOwner(data, interface)
        )
        shape = interface.get("shape")
        if not isinstance(shape, tuple) or len(shape) != 2:
            raise ValueError("CUDA quantized data must have a 2D shape")
        num_rows, num_cols = (int(shape[0]), int(shape[1]))
        if num_rows < 0 or num_cols < 0:
            raise ValueError("CUDA quantized data dimensions must be non-negative")

        if not isinstance(quantization_schema, Mapping):
            raise TypeError("quantization_schema must be a mapping")
        required_schema_fields = {
            "num_bins_per_feature",
            "cut_offsets",
            "cut_values",
            "categorical_mask",
            "missing_value_mask",
            "nan_mode",
        }
        missing_fields = sorted(required_schema_fields - set(quantization_schema))
        if missing_fields:
            raise ValueError(
                "quantization_schema is missing required fields: "
                + ", ".join(missing_fields)
            )
        schema_state = deepcopy(dict(quantization_schema))
        schema_categorical = [
            index
            for index, value in enumerate(schema_state["categorical_mask"])
            if int(value) != 0
        ]
        resolved_cat_features = (
            schema_categorical
            if cat_features is None
            else _normalize_categorical_features(cat_features)
        )
        if resolved_cat_features != schema_categorical:
            raise ValueError(
                "cat_features must exactly match quantization_schema['categorical_mask']"
            )

        resolved_feature_names = (
            None if feature_names is None else [str(name) for name in feature_names]
        )
        resolved_column_roles = _normalize_column_roles(
            column_roles,
            num_cols=num_cols,
            feature_names=resolved_feature_names,
        )
        resolved_feature_metadata = _normalize_json_metadata(
            feature_metadata, name="feature_metadata"
        )
        resolved_categorical_schema = _normalize_json_metadata(
            categorical_schema, name="categorical_schema"
        )

        label = _columnar_vector_to_numpy(label)
        weight = _columnar_vector_to_numpy(weight)
        group_id = _columnar_vector_to_numpy(group_id)
        group_weight = _columnar_vector_to_numpy(group_weight)
        subgroup_id = _columnar_vector_to_numpy(subgroup_id)
        pairs_weight = _columnar_vector_to_numpy(pairs_weight)
        label_array = (
            np.empty(0, dtype=np.float32)
            if label is None
            else np.ascontiguousarray(label, dtype=np.float32)
        )
        native_weight = (
            np.ones(num_rows, dtype=np.float32)
            if weight is None
            else np.ascontiguousarray(weight, dtype=np.float32)
        )
        resolved_weight = None if weight is None else native_weight
        identifier_values = {}
        resolved_group_id = _normalize_group_id(group_id, vocabularies=identifier_values)
        resolved_subgroup_id = _normalize_identifier_array(
            subgroup_id, name="subgroup_id", vocabularies=identifier_values
        )
        native_group_id = (
            None
            if resolved_group_id is None
            else np.ascontiguousarray(resolved_group_id, dtype=np.int64)
        )
        native_group_weight = _normalize_group_weight(
            group_weight,
            group_id=resolved_group_id,
            num_rows=num_rows,
        )
        native_subgroup_id = (
            None
            if resolved_subgroup_id is None
            else np.ascontiguousarray(resolved_subgroup_id, dtype=np.int64)
        )
        native_baseline = _normalize_baseline(baseline, num_rows=num_rows)
        native_pairs, native_pairs_weight = _normalize_pairs(
            pairs,
            pairs_weight=pairs_weight,
            group_id=resolved_group_id,
            num_rows=num_rows,
        )
        handle = _core.Pool.from_cuda_quantized(
            cuda_owner,
            schema_state,
            label_array,
            resolved_cat_features,
            native_weight,
            native_group_id,
            native_group_weight,
            native_subgroup_id,
            native_baseline,
            native_pairs,
            native_pairs_weight,
        )
        return _pool_from_handle(
            cls,
            handle,
            weight=resolved_weight,
            group_id=native_group_id,
            group_weight=native_group_weight,
            subgroup_id=native_subgroup_id,
            baseline=native_baseline,
            pairs=native_pairs,
            pairs_weight=native_pairs_weight,
            feature_names=resolved_feature_names,
            column_roles=resolved_column_roles,
            feature_metadata=resolved_feature_metadata,
            categorical_schema=resolved_categorical_schema,
            releasable_feature_storage=_releasable_feature_storage,
            dense_data=None,
            sparse_components=None,
            cuda_quantized_data=cuda_owner,
            quantization_schema_state=schema_state,
            identifier_values=identifier_values,
        )

    @classmethod
    def from_csc_components(
        cls,
        sparse_data: np.ndarray,
        sparse_indices: np.ndarray,
        sparse_indptr: np.ndarray,
        shape: Tuple[int, int],
        label: Any = None,
        *,
        cat_features: Optional[List[int]] = None,
        weight: Any = None,
        group_id: Any = None,
        group_weight: Any = None,
        subgroup_id: Any = None,
        baseline: Any = None,
        pairs: Any = None,
        pairs_weight: Any = None,
        feature_names: Optional[List[str]] = None,
        column_roles: Any = None,
        feature_metadata: Optional[Mapping[str, Any]] = None,
        categorical_schema: Optional[Mapping[str, Any]] = None,
        _releasable_feature_storage: bool = False,
    ) -> "Pool":
        resolved_cat_features = _normalize_categorical_features(cat_features)
        resolved_feature_names = None if feature_names is None else [str(name) for name in feature_names]
        resolved_column_roles = _normalize_column_roles(
            column_roles,
            num_cols=int(shape[1]),
            feature_names=resolved_feature_names,
        )
        resolved_feature_metadata = _normalize_json_metadata(feature_metadata, name="feature_metadata")
        resolved_categorical_schema = _normalize_json_metadata(categorical_schema, name="categorical_schema")
        if _is_pandas_series(label):
            label = label.to_numpy(copy=False)
        identifier_values = {}
        resolved_group_id = _normalize_group_id(group_id, vocabularies=identifier_values)
        resolved_subgroup_id = _normalize_identifier_array(
            subgroup_id, name="subgroup_id", vocabularies=identifier_values
        )
        resolved_group_weight = _normalize_group_weight(group_weight, group_id=resolved_group_id, num_rows=int(shape[0]))
        resolved_baseline = _normalize_baseline(baseline, num_rows=int(shape[0]))
        resolved_pairs, resolved_pairs_weight = _normalize_pairs(
            pairs,
            pairs_weight=pairs_weight,
            group_id=resolved_group_id,
            num_rows=int(shape[0]),
        )
        label_array = (
            np.empty(0, dtype=np.float32)
            if label is None
            else np.ascontiguousarray(label, dtype=np.float32)
        )
        native_weight = np.ones(int(shape[0]), dtype=np.float32) if weight is None else np.ascontiguousarray(weight, dtype=np.float32)
        resolved_weight = None if weight is None else native_weight
        native_group_id = None if resolved_group_id is None else np.ascontiguousarray(resolved_group_id, dtype=np.int64)
        native_group_weight = None if resolved_group_weight is None else np.ascontiguousarray(resolved_group_weight, dtype=np.float32)
        native_subgroup_id = None if resolved_subgroup_id is None else np.ascontiguousarray(resolved_subgroup_id, dtype=np.int64)
        native_baseline = None if resolved_baseline is None else np.ascontiguousarray(resolved_baseline, dtype=np.float32)
        native_pairs = None if resolved_pairs is None else np.ascontiguousarray(resolved_pairs, dtype=np.int64)
        native_pairs_weight = None if resolved_pairs_weight is None else np.ascontiguousarray(resolved_pairs_weight, dtype=np.float32)
        handle = _core.Pool.from_csc(
            np.ascontiguousarray(sparse_data, dtype=np.float32),
            np.ascontiguousarray(sparse_indices, dtype=np.int64),
            np.ascontiguousarray(sparse_indptr, dtype=np.int64),
            int(shape[0]),
            int(shape[1]),
            label_array,
            resolved_cat_features,
            native_weight,
            native_group_id,
            native_group_weight,
            native_subgroup_id,
            native_baseline,
            native_pairs,
            native_pairs_weight,
        )
        return _pool_from_handle(
            cls,
            handle,
            weight=resolved_weight,
            identifier_values=identifier_values,
            group_id=native_group_id,
            group_weight=native_group_weight,
            subgroup_id=native_subgroup_id,
            baseline=native_baseline,
            pairs=native_pairs,
            pairs_weight=native_pairs_weight,
            feature_names=resolved_feature_names,
            column_roles=resolved_column_roles,
            feature_metadata=resolved_feature_metadata,
            categorical_schema=resolved_categorical_schema,
            releasable_feature_storage=_releasable_feature_storage,
            dense_data=None,
            sparse_components=(
                np.ascontiguousarray(sparse_data, dtype=np.float32),
                np.ascontiguousarray(sparse_indices, dtype=np.int64),
                np.ascontiguousarray(sparse_indptr, dtype=np.int64),
                (int(shape[0]), int(shape[1])),
            ),
        )

    def __init__(
        self,
        data: Any,
        label: Any = None,
        cat_features: Optional[List[int]] = None,
        weight: Any = None,
        group_id: Any = None,
        group_weight: Any = None,
        subgroup_id: Any = None,
        baseline: Any = None,
        pairs: Any = None,
        pairs_weight: Any = None,
        feature_names: Optional[List[str]] = None,
        column_roles: Any = None,
        feature_metadata: Optional[Mapping[str, Any]] = None,
        categorical_schema: Optional[Mapping[str, Any]] = None,
        _releasable_feature_storage: bool = False,
    ) -> None:
        resolved_cat_features = _normalize_categorical_features(cat_features)
        sparse_components = None
        pandas_categories = None
        if _is_pandas_dataframe(data):
            if feature_names is None:
                feature_names = [str(column_name) for column_name in data.columns]
            data, resolved_cat_features, pandas_categories = _dataframe_to_numpy(
                data, resolved_cat_features
            )
        elif _is_columnar_frame(data):
            metadata = _columnar_frame_metadata(data)
            if metadata is None:  # pragma: no cover - guarded by the predicate
                raise TypeError("unsupported columnar frame")
            if feature_names is None:
                feature_names = metadata[2]
            data = _columnar_frame_to_numpy(data, dtype=np.float32, order="F")
        elif _is_polars_lazy_frame(data):
            raise TypeError(
                "Polars LazyFrame input is not eager; call collect() before passing it to CTBoost"
            )
        elif _is_scipy_sparse_matrix(data):
            sparse_components = _scipy_sparse_to_csc_components(data)
        else:
            data = _array_protocol_to_numpy(data)
        resolved_feature_names = None if feature_names is None else [str(name) for name in feature_names]
        if _is_pandas_series(label):
            label = label.to_numpy(copy=False)
        else:
            label = _columnar_vector_to_numpy(label)
        weight = _columnar_vector_to_numpy(weight)
        group_id = _columnar_vector_to_numpy(group_id)
        group_weight = _columnar_vector_to_numpy(group_weight)
        subgroup_id = _columnar_vector_to_numpy(subgroup_id)
        pairs_weight = _columnar_vector_to_numpy(pairs_weight)
        identifier_values = {}
        resolved_group_id = _normalize_group_id(group_id, vocabularies=identifier_values)
        resolved_subgroup_id = _normalize_identifier_array(
            subgroup_id, name="subgroup_id", vocabularies=identifier_values
        )
        label_array = (
            np.empty(0, dtype=np.float32)
            if label is None
            else np.ascontiguousarray(label, dtype=np.float32)
        )
        num_rows = sparse_components[3][0] if sparse_components is not None else int(np.asarray(data).shape[0])
        num_cols = sparse_components[3][1] if sparse_components is not None else int(np.asarray(data).shape[1])
        native_weight = np.ones(num_rows, dtype=np.float32) if weight is None else np.ascontiguousarray(weight, dtype=np.float32)
        self.weight = None if weight is None else native_weight
        resolved_column_roles = _normalize_column_roles(column_roles, num_cols=num_cols, feature_names=resolved_feature_names)
        resolved_feature_metadata = _normalize_json_metadata(feature_metadata, name="feature_metadata")
        resolved_categorical_schema = _normalize_json_metadata(categorical_schema, name="categorical_schema")
        native_group_id = None if resolved_group_id is None else np.ascontiguousarray(resolved_group_id, dtype=np.int64)
        native_group_weight = _normalize_group_weight(group_weight, group_id=resolved_group_id, num_rows=num_rows)
        native_subgroup_id = None if resolved_subgroup_id is None else np.ascontiguousarray(resolved_subgroup_id, dtype=np.int64)
        native_baseline = _normalize_baseline(baseline, num_rows=num_rows)
        native_pairs, native_pairs_weight = _normalize_pairs(
            pairs,
            pairs_weight=pairs_weight,
            group_id=resolved_group_id,
            num_rows=num_rows,
        )
        if sparse_components is None:
            data_array = np.asfortranarray(data, dtype=np.float32)
            handle = _core.Pool(
                data_array,
                label_array,
                resolved_cat_features,
                native_weight,
                native_group_id,
                native_group_weight,
                native_subgroup_id,
                native_baseline,
                native_pairs,
                native_pairs_weight,
            )
        else:
            sparse_data, sparse_indices, sparse_indptr, shape = sparse_components
            handle = _core.Pool.from_csc(
                sparse_data,
                sparse_indices,
                sparse_indptr,
                shape[0],
                shape[1],
                label_array,
                resolved_cat_features,
                native_weight,
                native_group_id,
                native_group_weight,
                native_subgroup_id,
                native_baseline,
                native_pairs,
                native_pairs_weight,
            )
            data_array = None
        initialized = _pool_from_handle(
            type(self),
            handle,
            weight=self.weight,
            identifier_values=identifier_values,
            group_id=native_group_id,
            group_weight=native_group_weight,
            subgroup_id=native_subgroup_id,
            baseline=native_baseline,
            pairs=native_pairs,
            pairs_weight=native_pairs_weight,
            feature_names=resolved_feature_names,
            column_roles=resolved_column_roles,
            feature_metadata=resolved_feature_metadata,
            categorical_schema=resolved_categorical_schema,
            releasable_feature_storage=_releasable_feature_storage,
            dense_data=data_array,
            sparse_components=sparse_components,
        )
        self.__dict__.update(initialized.__dict__)
        self._pandas_categories = pandas_categories or None

    def _align_pandas_categories(self, fitted: Optional[dict]) -> "Pool":
        """Map batch-local categorical codes into the training vocabulary."""
        local = self._pandas_categories
        if not fitted or not local or local == fitted:
            return self
        if local.keys() != fitted.keys():
            raise ValueError("pandas categorical columns must match the training columns")
        # Never change a caller-owned Pool. Missing codes (-1) and previously
        # unseen labels share the same fallback, even for an empty vocabulary.
        data = self._dense_data_ref.copy(order="F")
        for key, labels in local.items():
            if labels == fitted[key]:
                continue
            column = int(key)
            lookup = {_category_key(name): code for code, name in enumerate(fitted[key])}
            codes = np.asarray([lookup.get(_category_key(label), -1) for label in labels] + [-1], dtype=np.float32)
            data[:, column] = codes[data[:, column].astype(np.intp)]
        aligned = _clone_pool(
            self, dense_data_override=data,
            releasable_feature_storage=self._releasable_feature_storage,
        )
        aligned._pandas_categories = fitted
        # The sklearn manifest also exposes these labels under column names.
        if self.categorical_schema and self.feature_names is not None:
            aligned.categorical_schema = deepcopy(self.categorical_schema)
            for key, labels in fitted.items():
                entry = aligned.categorical_schema.get(self.feature_names[int(key)])
                if not isinstance(entry, dict):
                    continue
                if "pandas_category_labels" in entry:
                    entry["pandas_category_labels"] = labels
                elif "pandas_category_labels_by_position" in entry:
                    entry["pandas_category_labels_by_position"][key] = labels
        return aligned

    @property
    def feature_data(self) -> np.ndarray:
        return self._handle.feature_data()

    @property
    def has_cuda_quantized_features(self) -> bool:
        """Whether this Pool stores schema-bound quantized bins on a CUDA device."""
        return bool(self._handle.has_cuda_quantized_features())

    @property
    def label(self) -> np.ndarray:
        return self._handle.label()

    @property
    def data(self) -> np.ndarray:
        return self.feature_data.reshape((self.num_cols, self.num_rows)).T.copy()

    def __len__(self) -> int:
        return self.num_rows
