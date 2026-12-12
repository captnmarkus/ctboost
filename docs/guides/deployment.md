# Deployment

Every supported export carries or can be paired with an inference manifest describing
input schema, preprocessing expectations, objective/link semantics, outputs, build
identity, and a deterministic model fingerprint.

```python
model.export_inference_manifest("model.manifest.json")
model.save_model("model.json", model_format="json")
```

## Save, resume, and inspect

JSON is the safe default for native CTBoost model persistence. Pickle supports
Python convenience wrappers and resumable wrapper state, but it must be treated
as trusted code/data. Training snapshots validate their saved configuration and
data schema before resuming:

```python
booster = ctboost.train(
    pool,
    {"objective": "RMSE", "learning_rate": 0.1},
    num_boost_round=200,
    snapshot_path="run_snapshot.ctb",
    resume_from_snapshot=True,
)

manifest = booster.get_inference_manifest()
booster.export_inference_manifest("model.manifest.json")
```

Snapshot resume is a validated warm-start convenience, not a blanket
bit-for-bit equivalence promise for every training path. Use `init_model` when
you intentionally change a later-stage configuration.

New snapshots also record `class_weights`, `auto_class_weights` and
`scale_pos_weight`. Resuming checks those settings when the snapshot has
them. Older snapshots remain readable but cannot verify earlier weighting
choices. For raw categorical data, resume with the original rows, labels
and order so that training can replay the prefix statistics used for
explicit CTR features.

With a nonzero `Pool.baseline`, resumed and uninterrupted training can add
floating-point updates in a different order. Small rounding differences can
change later split decisions, so those runs need not produce identical models.

Starting in 0.1.60, enabling early stopping when resuming an
untrimmed DART model starts selection from the full supplied ensemble if its
historical best round is no longer recoverable. CTBoost evaluates that ensemble
on the current validation data before adding rounds. It can then retain that
checkpoint or a later improvement. DART rescales earlier trees, so taking a
prefix of the supplied model would not recreate its historical best predictions.
Already-trimmed DART resumes and Plain boosting keep their existing behavior.
For the selected model's monitored score, use
`booster.eval_loss_history[booster.best_iteration]`. The sklearn `best_score_`
dictionary continues to report each metric's historical minimum or maximum.
When validation starts partway through training, earlier rounds have no
observations for that metric. Their history entries are `NaN` in Python
and `null` in JSON. Best-round selection ignores these gaps.

When specifying `model_format`, use `.ctb`, `.ctboost` or `.json` for JSON
and `.pkl` or `.pickle` for pickle. A conflicting recognized suffix raises
an error before the file is opened for writing.

## CPU prediction

The Python JSON predictor and newly generated standalone Python predictors
round prepared inputs to float32 before binning. Existing JSON predictors
use this behavior with the updated runtime. Regenerate standalone Python
files to pick up the change.

Starting in 0.1.61, CTBoost caches a compact traversal representation on the first
CPU prediction that uses trees. Matching scalar multiclass trees share a
traversal, and root-only trees add their leaf updates directly. The cache keeps
the original floating-point update order, physical tree indices, and
leaf-index output. It does not change training or statistical feature selection.

The first call builds the cache for the complete ensemble, even when predicting
only a prefix. This adds cold-call work and resident memory; later calls reuse
it. Training, loading model state, or changing the quantization schema or
learning rate invalidates the cache. The cache is derived state and is not
written to model files. Saved models keep their existing format and behavior.
Builds using fast-math, and GCC targets with fused multiply-add instructions,
retain the previous score-accumulation path to preserve their rounding behavior.

Fitted preprocessing also avoids serializing its metadata on every prediction.
Supported numeric arrays and uniform numeric frames use typed conversion.
Float16 inputs and mixed numeric frames containing float32 columns retain
object conversion to preserve NumPy warning, callback, and exception behavior.
Version 0.1.62 also avoids quantization-schema copies during cached prediction
and accelerates eligible categorical inputs. The wide-batch path requires at
least 1,000 rows and 32 independently categorical columns, small exact-string
vocabularies, and object-dtype category and column-name indexes. Extension-string
indexes, including pandas 3's inferred string indexes, use the general conversion
path. Both paths preserve the established categorical encoding semantics.

Measure both the first prediction and repeated predictions with your actual
batch sizes. Include preprocessing when comparing libraries, and report the
model size and prediction quality alongside latency. See the
[0.1.62 release notes](../release-0.1.62.md) for measured results and limitations.

## Staged prediction

Use `booster.predict(X)` for the final scores or
`booster.predict(X, num_iteration=k)` for a single chosen round. To inspect
several successive rounds, consume one iterator. This example computes
validation RMSE for the first ten rounds of a regression model.

```python
from itertools import islice
import numpy as np

target = np.asarray(y_valid, dtype=np.float64).reshape(-1)
for k, scores in enumerate(islice(booster.staged_predict(X_valid), 10), start=1):
    rmse = np.sqrt(np.mean((target - scores) ** 2))
    print(k, rmse)
```

In 0.1.67 the first request scores one round directly. On eligible CPU
inputs, the second request initializes running scores through round two.
Later requests add the new trees. Each result is an independent array,
with any pool baseline applied once. Consume results as you go to avoid
retaining one array per round. Each iterator has its own temporary storage.

Features are binned when a split first uses them. A forbidden missing value
can therefore raise an error partway through iteration. If a previously
used column in a shared pool changes, CTBoost recalculates the accumulated
scores. Keep the input fixed when comparing rounds.

Reuse requires a nonempty, column-major dense pool and the cached CPU
arithmetic described above. The dense feature data and running scores must
each fit in 4 MiB. A separate limit applies to per-column bookkeeping.
Bins and returned arrays use additional memory. Other inputs, including
sparse pools and GPU models, still support staged prediction by scoring
each requested prefix directly.

## Export choices

Install table-oriented CLI support with `python -m pip install "ctboost[cli]"`.
ONNX export additionally requires `python -m pip install "ctboost[onnx]"`.

| Format | Best for | Important limit |
|---|---|---|
| pickle | Python round-trip | Treat files as trusted code/data |
| JSON predictor | Python inference, including fitted preprocessing | CTBoost Python runtime; trusted artifact |
| generated Python | dependency-free numeric inference | prepared numeric features for fitted pipelines |
| generated C++ / C ABI | native embedding | model-specific generated interface |
| ONNX | interoperable numeric inference | prepared numeric features for fitted pipelines |
| R/JVM JSON scorers | portable inference | prepared numeric features only; inference-only |

Scalar version-2 and vector version-3 JSON predictors can embed a fitted categorical,
text, or embedding pipeline for the Python `load_exported_predictor` runtime.
Raw-feature exports require a matching
inference manifest, pipeline format 3, 4 or 5, and categorical key encoding 2; fingerprints and the
full native pipeline state are validated before construction. Treat the JSON as trusted
input: its SHA-256 fingerprint detects accidental or uncoordinated changes but is not a
signature or authenticity boundary.

Release 0.1.60 introduced format 4 to correct fractional CTR smoothing.
Release 0.1.59 uses format 3. Loaded
format-3 pipelines retain their original smoothing and re-export as format 3.
Older CTBoost runtimes that support only format 3 reject format-4 pipelines.

New pipelines now use format 5 to store Mean CTR priors and target totals in
double precision. Feature outputs remain float32. Formats 1–4 load with their
original float32 accumulation and rounding, including ordered training replay
and warm-start continuation. Explicit refitting of those loaded pipelines keeps
legacy accumulation; formats 1–3 still upgrade smoothing to format 4 as before.
Create a fresh pipeline to obtain format 5. Older runtimes reject format 5, so
update the prediction runtime before deploying a newly fitted pipeline. Existing
saved models retain their predictions. Formats 3 and 4 retain their format when
loaded and saved; formats 1 and 2 re-export as format 3, as before.

Generated Python/C++/ONNX predictors and the R/JVM scorers do not silently reproduce a
fitted pipeline. Their manifest/profile requires prepared features. See
[portable inference](portable-inference.md) for the cross-language boundary.

Compact multiclass vector predictors require the Python version-3 reader; the
R/JVM source runtimes reject these artifacts. C++ and ONNX exports expand vector
trees into scalar trees. See [vector leaves](vector-leaves.md) for layout and
compatibility details.

Classification exports preserve the fitted class-label order. Standalone
Python and JSON predictors expose raw prediction; classification helpers also
provide probabilities/classes where supported. A deterministic model
fingerprint in the manifest binds the model state used for deployment.

In 0.1.65, `CTBoostClassifier.predict`, `staged_predict` and the exported
class helpers select the positive binary label when the raw margin is at
least zero. A displayed probability of `0.5` can hide a tiny negative margin.
Multiclass predictions select the first class with the highest raw score.

For a Python JSON predictor with a fitted embedding pipeline, pass one vector
per embedding cell. For example, with one embedding feature, `[[1, 2]]` is a
single row and `[[[1, 2]], [[3, 4]]]` is a batch. A DataFrame or a 2D object
array with vectors in its cells also represents a batch.

## Missing values at inference

Manifests generated by 0.1.65 list zero-based prepared columns that reject `NaN` under
`input.missing_values.forbidden_prepared_indices`. This includes every
`Forbidden` feature used by any split, even when a particular row takes a
different branch. Keep unused columns in the input to preserve feature order.

- Native, Python, R, and JVM predictors raise an error for forbidden values.
- Generated C++ batch functions return status `6` and leave the output untouched.
- ONNX produces `NaN` in all outputs of an invalid row. Valid rows in the
  same batch still score normally. To reject the entire batch before scoring,
  check the manifest in the calling application.

For example, with an ONNX Runtime session and a prepared float32 feature matrix,
validate the input before calling `run`.

```python
import json
import numpy as np

metadata = session.get_modelmeta().custom_metadata_map
manifest = json.loads(metadata["ctboost.inference_manifest"])
forbidden = manifest["input"]["missing_values"]["forbidden_prepared_indices"]
if np.isnan(features[:, forbidden]).any():
    raise ValueError("NaN in a forbidden feature")
outputs = session.run(None, {"features": features})
```

Regenerate standalone Python, C++, and ONNX exports to pick up these checks
and the new manifest fields. Update the JSON predictor runtime for existing
JSON models.

## CLI

```bash
ctboost train --input train.csv --target label --model model.ctboost
ctboost predict --model model.ctboost --input test.csv --output predictions.csv
ctboost inspect --model model.ctboost
ctboost export --model model.ctboost --format cpp --output generated_model.cpp
```

Use `--force` to overwrite an existing output file. When training with
`--model-format`, match the model filename suffix to the format. The CLI
also rejects mismatched model content and recognized suffixes when loading.

Loading or creating a trusted pickle model requires `--allow-unsafe-pickle`.
The CLI deserializes the model once. Pickle can execute arbitrary code, so
only enable it for trusted files. NumPy inputs always load with pickling disabled.

The CLI accepts NPY, NPZ, CSV, TSV, Parquet, and Feather input. Prediction
output additionally supports JSON. Explicit flags override values supplied by
`--params`. Expected input and model errors return a nonzero status with
an actionable message.
