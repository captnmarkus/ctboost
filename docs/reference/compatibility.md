# Compatibility and limits

## Runtime matrix

- Python: 3.8 through 3.14 in package metadata;
- CPU wheels: Linux, Windows, and macOS according to release artifacts;
- CUDA: Linux x86-64 and Windows AMD64 only, according to release artifacts;
- source builds: CMake 3.24+, a C++17 compiler, and pybind11 through the build backend.

## Upgrading from 0.1.65 to 0.1.67

The CPU improvements require the updated native extension. Upgrade the
Python package and rebuild applications linked against CTBoost's C++ headers
or static library. The saved model and exported predictor formats are
unchanged. Training and staged prediction keep temporary state in memory
only. Existing models can use [staged prediction](../guides/deployment.md#staged-prediction)
after loading. A callback that stops by elapsed time may now allow more
rounds, so compare at a fixed round count when checking prediction parity.

## Upgrading to 0.1.65

| What you use | What to check |
|---|---|
| Saved pandas models | A model can reuse only the category labels it saved. Keep named columns in order. For missing vocabularies, use the original codes or refit. See [categorical features](../guides/categorical-text.md). |
| Training snapshots | Preserve the training order and configuration, including class weights. See [snapshots and warm starts](../guides/training.md#snapshots-and-warm-starts). |
| Weighted ranking or survival | Retraining can change scores. PairLogit excludes pairs with a zero-weight endpoint. Cox includes weights in risk sets and event terms. See [training](../guides/training.md). |
| Existing scorers | Regenerate Python, C++ and ONNX exports and update JSON readers. C++ reports status 6 for forbidden missing values on used features. ONNX emits NaN for affected rows. See [deployment](../guides/deployment.md). |

## Explicit limitations

- Multi-output and multilabel wrappers fit independent boosters rather than vector-leaf trees.
- Compact vector leaves are opt-in for CPU multiclass classification with more
  than two classes; GPU and distributed vector training are unsupported.
- AFT uses a Python log-normal objective, numeric/prepared input, and no distributed fit.
- Continuing a callable-objective model requires supplying the callable again.
- Exact SHAP is empirical interventional and currently CPU-oriented.
- Object importance is approximate shared-leaf influence.
- Spark barrier training is an initial native-shard path; `mode="collect"` remains the
  explicit driver-memory fallback. Distributed evaluation sets are not supported.
- Ordinary Arrow/Polars/cuDF/CuPy/DLPack inputs materialize into CTBoost-owned host
  arrays. The explicit quantized-CUDA pool API has a narrower device-resident contract.
- Streaming Pools store numeric values and category codes. Keep pandas category vocabularies and code order consistent across batches. See [streaming input](../guides/data-input.md#streaming-numeric-batches).
- Generated Python/C++ and ONNX exports require prepared numeric features for models with
  fitted categorical, text, or embedding pipelines.
- Fresh feature pipelines since 0.1.62 use format 5 for higher-precision Mean CTR
  accumulation. Older runtimes reject that format. Existing formats 1–4 retain
  their legacy accumulation when loaded; use a compatible runtime with new raw
  exports. See [deployment](../guides/deployment.md) for replay and refit behavior.
- The repository's R and JVM packages are inference-only and prepared-feature-only;
  they are not training bindings and are not yet published to CRAN/Maven Central.
  They accept scalar JSON predictor versions 1 and 2 and reject vector version 3.
- No CoreML or PMML export is currently shipped.
- Multi-node GPU still uses the trusted-network TCP reference coordinator rather than
  mature NCCL/GPU-direct collectives, elasticity, or fault recovery.

## Security boundary for distributed training

Authenticated TCP roots contain a high-entropy per-run bearer token. Requests are
bounded and authenticated before payload dispatch, and tokens are excluded from saved
models and snapshots. The transport is not TLS: use a trusted/private network and do
not expose the coordinator directly to the public internet.
