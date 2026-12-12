# CTBoost Agent Notes

## Project Summary

CTBoost is a gradient boosting library centered on Conditional Inference Trees. The repository combines a C++17 core, `pybind11` bindings, a Python API layer, optional CUDA sources, and optional scikit-learn compatible estimators.

## Non-Negotiable Constraint

- Preserve the current conditional-inference-tree split logic and the conditional evaluation of candidate features during tree growth.
- Prefer work in data plumbing, preprocessing, metrics, orchestration, serialization, profiling, packaging, and deployment.

## Current Baseline

- Low-level `ctboost.train(...)` plus `Booster` persistence, staged prediction, warm start via `init_model`, leaf-index output, and path-based contributions
- Optional scikit-learn compatible `CTBoostClassifier`, `CTBoostRegressor`, and `CTBoostRanker`
- NumPy, pandas, and SciPy sparse ingestion without dense conversion
- External-memory pool staging through `ctboost.prepare_pool(..., external_memory=True)` and reusable preparation through `ctboost.prepare_training_data(...)`
- Native feature pipeline support for categorical, text, and embedding inputs through `FeaturePipeline`
- Callable eval metrics, multi-metric reporting, early stopping, per-iteration callbacks, and learning-rate schedules or callback-driven learning-rate changes
- Built-in `log_evaluation(...)`, `checkpoint_callback(...)`, `snapshot_path`, and `resume_from_snapshot` with strict config and schema validation
- Richer schema metadata via `feature_names`, `column_roles`, `feature_metadata`, `categorical_schema`, and `Booster.data_schema`
- Standalone Python export plus lightweight JSON predictor export through `export_format="json_predictor"`
- Regression, classification, ranking, and survival objectives in the native package, plus expectile regression through the Python callable-objective interface
- Ranking metadata in `Pool`: `group_id`, `group_weight`, `subgroup_id`, `pairs`, `pairs_weight`, and `baseline`
- TCP-based distributed training, optional CUDA builds, and Python CV with an optional refit round selected from validation scores shared by all folds

## Training and inference checks

See [0.1.65 release notes](docs/release-0.1.65.md) and
[model compatibility](docs/reference/compatibility.md) before changing these paths.

- Compare binary validation loss at large margins against a direct calculation.
  Check the chosen round with both native and callback training.
- Test weighted ranking and survival against the cases in
  `tests/test_numerical_invariants.py`. Include zero weights and tied times.
- Compare a category predicted alone, in a batch and after reload. Keep
  duplicate column names distinct by position. For distributed fits, compare
  the two workers with a central fit on the same rows in rank order.
- Snapshot replay rebuilds training statistics from earlier rows. A warm
  start applies the fitted pipeline. Exercise both paths before changing
  [snapshot handling](docs/guides/training.md#snapshots-and-warm-starts).
- For exported predictors, check raw scores, class decisions near zero and
  forbidden missing values against the [deployment guide](docs/guides/deployment.md).

## Builds and releases

Use the [development guide](docs/development.md) for commands. Confirm the
loaded extension comes from the intended build with
`python -c "import ctboost; print(ctboost.__version__, ctboost._core.__file__)"`.
Run the focused tests first, then the full suite and the native CTest when
changing C++. Build the docs with `python -m mkdocs build --strict`.

For a release, compare the remote default branch, Git tags and PyPI before
choosing the next version. Keep Python, CMake, R and JVM metadata, the
Publish workflow, release notes and navigation in sync. A push of a
`vX.Y.Z` tag starts publication. Verify both the GitHub release assets and
the PyPI files against the validated build. Keep archived benchmark sources
and historical release notes intact.

## Benchmark maintenance

- Verify the current TabArena Space revision and filters when reporting Elo. The [benchmark guide](docs/benchmarks.md) distinguishes the official ratings from the author-run Lite roster and local development folds.
- Compare outstanding work with the latest remote default branch before preparing a release. Older benchmark branches can contain local copies of already published evidence.

## Active Generic Backlog

- Tighten the exact-equivalence guarantee surface for snapshot / resume beyond the current warm-start-based convenience flow
- Evaluate release-specific changes on the TabArena protocol and report paired results with their dataset and method roster

See [BACKLOG.md](BACKLOG.md) for the prioritized roadmap.

## Already Covered, Not Open Backlog Items

- Native sparse ingestion and sparse-preserving pool plumbing
- Callback-based training control, including learning-rate schedules and callback-driven learning-rate changes
- Callable evaluation metrics with safe early-stopping flags
- Schema metadata round-tripping for boosters and sklearn estimators
- Inference manifests, JSON, Python, C++ and ONNX export surfaces
- Dask, Ray and Spark training adapters
- Text and embedding preprocessing layered around the existing learner

## Deferred Work

- Any feature that would replace or materially rewrite the conditional-inference-tree split-selection principle
- Native custom objectives inside the optimization loop
- Full distributed algorithm redesign beyond the current single-model orchestration paths
- New native multi-output objectives beyond the existing wrappers
- New survival or ranking objective families that require deeper native optimization changes
- Constraint redesign beyond the current `monotone_constraints` and `interaction_constraints` support

## Repository Layout

- `ctboost/`: Python API surface
- `include/`: public C++ headers
- `src/core/`: core training, data, objectives, trees, statistics
- `src/bindings/`: `pybind11` extension module
- `cuda/`: optional CUDA backend sources
- `tests/`: Python test suite

## Maintenance Notes

- Keep the Python package surface, native build metadata, and release workflows aligned when Python-version support changes
- Treat wheel coverage as part of the public install contract
- Keep standard `pip install ctboost` CPU-friendly and independent of a CUDA installation or a local compiler toolchain on supported wheel platforms.
- Preserve JSON booster compatibility when changing native persistence internals, or version the schema explicitly
- Be explicit when documentation is describing warm-start-based resume semantics, strict config and schema validation, versus stronger exact-equivalence guarantees
- When adding generic library features, prefer changes in data handling, preprocessing, metrics, orchestration, or export rather than in the core learner
