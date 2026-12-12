# CTBoost 0.1.66 development results for phases 1B and 1C

12 December 2026 · Windows CPU · [Original plan](../performance_0165/plan.md) · [Phase 1A](../performance_0165/README.md) · [All estimates](summary.json)

**Keep both changes on the development branch.** Iterating over all 40 stages was 7.16× faster on a raw batch. Iterating over all 200 was 33.05× faster on a prepared pool. Removing two sources of histogram copying reduced ordinary CPU training time by 15.25% across the four workloads in the isolated comparison. The benefits depend on the request. An application asking only for the final prediction should expect little change.

The comparisons use independent commits so one result does not get credited to two changes. Starting from phase 1A (`bc80fb7`), the first commit isolates histogram ownership (`297545b`, phase 1C). The second adds the iterator (`8750d37`, phase 1B). A separate check compares both changes together with a CPU build of [v0.1.65](https://github.com/captnmarkus/ctboost/tree/3fb6f4377f90c139b9c84681b2296f538741cb13). The public wheel was measured in the earlier study. This branch retains version 0.1.65 in package metadata.

## 1B. Staged prediction

The [Python iterator](../../../ctboost/training/booster.py) still answers the first request with direct prediction. If the caller continues, a [native cursor](../../../src/core/booster_predict.cpp) computes the second prefix, then adds only the subsequent trees. It checks active columns against their original bytes and [bins each new feature when first needed](../../../src/core/booster_prediction.cpp). Changing a previously used column causes a replay. Replacing the model invalidates the cursor. Every output is independent. The base score is applied before the trees, and the pool baseline is added to a fresh copy at each stage.

The optimization covers CPU builds using cached prediction arithmetic and eligible column-major dense pools. The feature snapshot and score buffer each have a 4 MiB guard. Bins, column metadata and output arrays use additional memory. Sparse, empty, oversized and GPU inputs, along with builds that need legacy arithmetic, retain direct prefix prediction. The ordinary scoring code is specialized for a zero starting tree.

### Measured latency

Both cases use 128 rows, eight features and a depth-three RMSE model. The 40-round case uses a fresh model and raw NumPy input. The 200-round case uses a JSON-reloaded model and a prepared pool. Compare within each row. Changes in model length, preparation and reload state prevent attributing the difference between the two workloads to tree count alone.

| Model | Request | Before, ms | After, ms | Paired speedup [95% interval] |
|---|---|---:|---:|---:|
| 40, raw | First | 0.03155 | 0.03065 | 1.02× [1.01, 1.04] |
| 40, raw | First ten | 0.14280 | 0.07175 | 1.99× [1.96, 2.02] |
| 40, raw | All | 1.31653 | 0.18325 | **7.16× [7.10, 7.23]** |
| 40, raw | Final only | 0.07975 | 0.07920 | 0.99× [0.94, 1.03] |
| 200, pool | First | 0.00740 | 0.00720 | 1.02× [1.01, 1.03] |
| 200, pool | First ten | 0.11645 | 0.04610 | 2.53× [2.51, 2.54] |
| 200, pool | All | 23.94400 | 0.72963 | **33.05× [32.76, 33.35]** |
| 200, pool | Final only | 0.22185 | 0.22075 | 1.00× [1.00, 1.01] |

The [pilot](pilot_stages.jsonl) suggested a 4% final-only slowdown on the 200-round case. The final implementation specializes the ordinary traversal and caps retained score memory. [Six new process pairs](stages.jsonl) produced the table above. A [further six pairs](tail_controls.jsonl) measured 4,096 calls per control per process. For final-only requests the repeat speedups were 1.003× and 0.997×. Median process peak working set in the main comparison was 93.01 MiB before and 92.90 MiB after.

**Tail latency remains uncertain.** Initial p95 estimates for several controls worsened by more than 3%. In the longer repeat, all four paired p95 point estimates favored the candidate, but three intervals included slowdowns beyond 3%. This machine cannot certify the 3% limit. For the main study we took 1,000 observations each for first and final, 256 for ten stages, 128 for all 40 and 16 for all 200 per process. Use the medians for the longer sequences.

## 1C. Ordinary CPU training

Two kinds of copies occurred during CPU recursion. The [local reduction](../../../src/core/tree_distributed.cpp) now takes ownership of a computed histogram, allowing the no-communication case to move it back. The [recursive builder](../../../src/core/tree_build_cpu.cpp) borrows both precomputed child histograms from their parent, whose lifetime covers both synchronous calls. Smaller-child selection, sibling subtraction, distributed reductions, row order, conditional feature tests, significance thresholds and split selection are unchanged.

[Separate probe builds](probes.jsonl) compared the address of the outer feature-vector storage before and after each handoff. A different live allocation indicates a deep copy here because the features own their three vectors by value. For each such copy the probe counted the nonempty gradient, Hessian and weight arrays and their payload bytes. This counts copied vector storage at the measured sites. It excludes allocator overhead, capacity slack, the outer vector itself and allocations elsewhere in training.

| Training shape | Rounds / depth | Old histogram copies | Copied arrays | Cumulative payload | New copies |
|---|---:|---:|---:|---:|---:|
| 512 × 12 | 100 / 4 | 586 | 21,096 | 43.20 MB | 0 |
| 5,000 × 32 | 50 / 4 | 2,018 | 193,728 | 396.75 MB | 0 |
| 2,048 × 256 | 20 / 6 | 1,031 | 791,808 | 1,621.62 MB | 0 |
| 20,000 × 256 | 10 / 4 | 460 | 353,280 | 723.52 MB | 0 |

The payload totals accumulate over a fit. Median process peak working set changed from 165.66 to 166.01 MiB. Eliminating a large cumulative copy volume need not reduce peak memory.

### Isolating the changes

The [four-way experiment](histograms.jsonl) used separate uninstrumented builds. The two middle columns show the speedup from each change alone. Times compare the phase 1A baseline with the combined histogram changes.

| Training shape | Before, ms | Borrow only | Move only | Both, ms | Combined speedup [95% interval] |
|---|---:|---:|---:|---:|---:|
| 512 × 12 | 14.75 | 0.97× | 1.03× | 12.84 | 1.09× [0.99, 1.15] |
| 5,000 × 32 | 156.72 | 1.03× | 0.96× | 131.41 | 1.16× [1.08, 1.25] |
| 2,048 × 256 | 805.87 | 1.19× | 1.01× | 589.49 | 1.41× [1.34, 1.51] |
| 20,000 × 256 | 1,189.29 | 0.97× | 0.99× | 1,091.04 | 1.09× [1.05, 1.13] |
| Equal-weight geometric mean | | 1.04× | 1.00× | | **1.18× [1.14, 1.22]** |

Neither change alone clearly reached the 10% time-saving target across cases. Together they did. The study does not identify a particular hardware cause for the interaction. The largest gain occurred on the deeper 2,048-row fit where copy volume was greatest. The 20,000-row case shows that the same feature count can give a much smaller benefit.

### Repeating against the release

The [release comparison](confirm.jsonl) paired the tag with the completed 1A–1C build, using ordinary native fits with no callbacks. Every one of the 32 paired fits was faster in this run.

| Training shape | v0.1.65, ms | Final build, ms | Time saved | Speedup [95% interval] |
|---|---:|---:|---:|---:|
| 512 × 12 | 15.78 | 13.75 | 16.57% | 1.20× [1.12, 1.29] |
| 5,000 × 32 | 174.76 | 140.73 | 17.39% | 1.21× [1.14, 1.28] |
| 2,048 × 256 | 847.90 | 619.12 | 26.91% | 1.37× [1.32, 1.41] |
| 20,000 × 256 | 1,245.12 | 1,193.10 | 4.49% | 1.05× [1.03, 1.06] |
| Equal-weight geometric mean | | | **16.71%** | **1.20× [1.16, 1.24]** |

## Validation and limits

- All four training fixtures matched on exported model-state hashes, predictions and split counts across the probe builds, component variants, original tag and final build. [Eight additional comparisons](parity.jsonl) with four histogram threads matched full exported state and every stage before and after JSON reload. They included zero weights, missing data, grouped leaf-wise growth, constraints, sparse and categorical inputs, DART, Logloss and both multiclass layouts. Their validation slices overlap the training rows because these are equivalence checks only.
- The [iterator tests](../../../tests/test_staged_prediction_stream.py) exercise delayed forbidden-NaN errors, input and output mutation, model replacement, concurrent iterators, wide bins, empty and sparse inputs, baseline order and reload. The focused run passed 230 tests with two CUDA skips. The full run passed **2,720 tests with 29 skips** and 101 pandas warnings. Skips covered CUDA and optional integrations including TabArena, Dask and PySpark. The native CTest and strict documentation build passed.
- Windows 11, Ryzen 7 5800X3D, Python 3.12.11, MSVC 19.44, C++17, Release, CUDA disabled. All timing workers used logical CPU 6 with one histogram thread. An unrelated workload was active and some build and test jobs overlapped the timings. These are local results. Validate Linux, GPU fallbacks and tail latency under controlled load before release.
- Medians of process observations give the absolute times. Ratios are the geometric mean of paired before/after times. Bootstrap intervals use 10,000 resamples of complete process blocks and seed 166. All four training cases receive equal weight within a block. Six process pairs were used for each prediction study, eight blocks for the four training variants and eight more pairs for the final comparison. The four-way order balances which variant runs first and which follows another. No outliers were discarded.

## Reproduction

Run `python -B benchmarks/results/performance_0166/summarize.py` from the checkout with Python 3.12 and NumPy to verify the stored comparisons and regenerate [summary.json](summary.json). Leave assertions enabled. The [prior study](../performance_0165/README.md) lists dependency versions and the training fixture. All timed fits exclude pool construction and post-fit checks. The staged measurements include input conversion for raw requests and exclude fitting and model loading.

To rebuild, start in the repository root in a Visual Studio developer PowerShell with CMake, Ninja, pybind11 2.13.6, NumPy, SciPy, pandas and psutil available. [prepare.py](prepare.py) creates eight separate archives and applies temporary probes only to the two diagnostic variants. These commands create new outputs in a scratch directory. The preliminary staged pilot is historical and is excluded from the final estimates.

```powershell
$study = Join-Path (Get-Location) 'benchmarks/results/performance_0166'
$root = Join-Path $env:TEMP ([guid]::NewGuid().ToString())
$env:PYTHONPATH = ''
$env:CTBOOST_PROFILE = ''
$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = '1'
python -B "$study/prepare.py" --root $root
foreach ($variant in 'tag','baseline','borrow','move','both','probe_old','probe_new','staged') {
    $src = Join-Path $root $variant
    cmake -S $src -B "$src/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCTBOOST_ENABLE_CUDA=OFF -DCTBOOST_BUILD_NATIVE_TESTS=ON "-DPython_EXECUTABLE=$(python -c 'import sys; print(sys.executable)')" "-Dpybind11_DIR=$(python -m pybind11 --cmakedir)"
    cmake --build "$src/build" --parallel 4
    cmake --install "$src/build" --prefix $src
}
Set-Location $root
python -B "$study/histograms.py" --root $root --out probes.jsonl --probe
python -B "$study/histograms.py" --root $root --out histograms.jsonl
python -B "$study/histograms.py" --root $root --out confirm.jsonl --confirm
python -B "$study/stages.py" --root $root --out stages.jsonl
python -B "$study/stages.py" --root $root --out tail_controls.jsonl --controls
python -B "$study/parity.py" --root $root --out parity.jsonl
python -B "$study/summarize.py" --directory $root
```
