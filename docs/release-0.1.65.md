# CTBoost 0.1.65

## Training and model selection

- Binary Logloss validates every training and evaluation label, including
  fractional targets in [0, 1]. Computing loss directly from margins lets
  early stopping distinguish improving rounds at extreme scores.
- Weighted Cox training and evaluation use the same risk sets and remain
  stable under large shifts of the prediction scores.
- PairLogit uses both documents' weights. The geometric mean of the two
  weights scales each pair, in addition to pair and group weights. A zero
  weight at either endpoint excludes that pair. MAP and MRR require uniform
  document weights within each query.
- Snapshot replay rebuilds ordered categorical statistics from earlier
  rows. Warm starts preserve the fitted pipeline. Missing validation rounds
  in JSON histories are stored as null.

## Data and distributed training

- Low-level training now retains inferred pandas category codes for
  validation, prediction and model reload. Unseen labels follow the missing
  value route. Keep named columns in training order.
- Workers share class counts, label mappings and category vocabularies.
  Each ranking query must stay on a single worker. Streaming batches keep
  string group and subgroup identities consistent.
- Windows filesystem training supports long Unicode paths and retries
  brief file-sharing conflicts when reading newly published worker files.

## Prediction and deployment

- Binary classifiers use the raw margin for class decisions near zero.
  Raw JSON prediction preserves the shape of an embedding-only row.
- Exported scorers check forbidden missing values on features used by splits.
  C++ returns status 6 before writing predictions for an invalid batch.
  ONNX returns NaN for affected rows. Large C++ manifests now compile on MSVC.
- The TabArena command displays help without the optional benchmark packages.

## Upgrading

Rebuild standalone Python, C++ and ONNX exports to pick up the scorer fixes.
Update the JSON readers used for deployment. If a previously saved model
lacks an inferred pandas vocabulary, provide the original training codes
or refit it. Retraining weighted ranking and survival models can change
their predictions. Conditional-inference split selection is unchanged.
