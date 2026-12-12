# CTBoost 0.1.65 performance study and Phase 1A

12 December 2026 · Windows CPU · [Research plan](plan.md) · [Measured results](summary.json) · [Implementation](../../../ctboost/training/_train_python.py)

**Decision.** Keep the Phase 1A prototype on the development branch. Across nine eligible workloads it reduced fit time by **58.7%** on this host. All 54 target pairs were faster. The two ordinary native fit controls were noisy, so this study cannot establish a 3% non-regression bound. Keep the current learner, stopping settings and defaults. Rerun the controls on an idle host and verify a Linux build before a release decision.

The baseline was the published [0.1.65 wheel](wheel.json) on CPU. The code comparison used separate CPU Release builds of [v0.1.65](https://github.com/captnmarkus/ctboost/tree/3fb6f4377f90c139b9c84681b2296f538741cb13) and commit `46a37f8` with the same compiler. The branch name is `0.1.66`. Package metadata remains at 0.1.65.

## 1. What the release does

The no-op callback moves a fit into the Python loop. Checking the old trees on each successive round gets more expensive as the model grows. On the released wheel, the single-metric native fit and the callback fit agreed exactly on predictions, training and primary validation losses, best iteration and retained rounds for all 60 matched measurements below.

| 512 × 12 dense RMSE | Native median | No-op callback median | Callback / native |
|---|---:|---:|---:|
| 50 rounds | 13.3 ms | 52.3 ms | 3.94× |
| 200 rounds | 40.7 ms | 304.8 ms | 7.49× |
| 1,000 rounds | 148.5 ms | 2,807.4 ms | 18.91× |

One separate callback trace rose from 0.60 ms per round for rounds 2–21 to 4.50 ms for the last 20. The bars show median milliseconds within consecutive 100-round windows. Each block represents approximately 0.25 ms.

```text
   1–100    ███                0.75
 101–200    ████               1.08
 201–300    ███████            1.64
 301–400    █████████          2.24
 401–500    █████████          2.33
 501–600    ████████           1.98
 601–700    █████████████      3.17
 701–800    ██████████         2.39
 801–900    █████████████      3.36
 901–1000   █████████████████  4.23
```

With 5,000 × 32 rows and columns over 200 rounds, one native and one callback observation took 0.710 and 5.518 s on one thread, and 0.689 and 5.416 s with four histogram threads. The 20,000 × 256 case at ten rounds took 1.230 and 3.873 s with four threads. This wide case is outside the prototype's memory limit.

[Separate instrumented runs](attribution.json) give two clues about the cause. On 5,000 × 32, rebuilding training bins alone took 1.960 s out of 5.958 s. On 512 × 12 at 1,000 rounds, the native calls took 2.144 s of 3.390 s, including 428 ms for training quantization and 218 ms for the iteration loop. Validation prediction and Python metadata updates took 338 and 315 ms. These are inclusive measurements with instrumentation overhead. The residual includes replay and other setup. Isolating the exact replay share would require additional counters.

## 2. What changed

The [native implementation](../../../src/core/booster_fit.cpp) keeps the training bins and running prediction scores across successive one-round calls within a single fit. The first call establishes borders. The second uses the usual continuation path. Later rounds reuse the previous work only if the tree count, shape and all feature bytes still match. Mutable NumPy arrays can change in a callback. A mismatch rebuilds the training inputs. Loading state or a quantization schema disconnects the workspace. A weak reference and Python cleanup limit its lifetime, even when a caller retains a callback exception.

The scope is fresh, local, non-verbose CPU gradient boosting with scalar RMSE or Logloss, at least three requested rounds and column-major dense features. The 4 MiB limit applies to the **feature snapshot**. The bins and scores use additional memory. Sparse, larger, GPU, external-memory, distributed, DART, random forest, baseline, custom-objective, explicit warm-start and fast-math paths continue without reuse. Conditional feature testing, significance gates, split search and tree updates are unchanged. The validation path still scores the full prefix, and Python still copies histories. The experiment measures training-bin and score reuse together.

### Matched builds

Each row has six process pairs. Times are medians. Speedup is the geometric mean of the six baseline/candidate ratios. Brackets give a paired 95% bootstrap interval. Each fit used one CPU thread. Ratios need not equal ratios of the displayed medians.

| Workflow | Rows × features | Rounds | Tag, ms | Phase 1A, ms | Speedup [95% interval] |
|---|---:|---:|---:|---:|---:|
| RMSE callback | 512 × 12 | 50 | 47.5 | 25.5 | 1.91× [1.51, 2.54] |
| RMSE callback | 512 × 12 | 200 | 279.0 | 130.5 | 2.05× [1.59, 2.60] |
| RMSE + MAE | 512 × 12 | 200 | 287.8 | 121.8 | 2.47× [2.05, 2.94] |
| Constant learning-rate schedule | 512 × 12 | 200 | 297.0 | 122.1 | 2.29× [1.87, 2.79] |
| Nonbinding deadline | 512 × 12 | 200 | 301.5 | 148.1 | 2.05× [1.69, 2.56] |
| RMSE callback | 512 × 12 | 1,000 | 2,901.7 | 946.2 | 2.91× [2.65, 3.15] |
| Logloss callback | 512 × 12 | 200 | 187.7 | 76.3 | 2.61× [2.20, 3.06] |
| Logloss callback, patience 25 | 512 × 12 | 1,000 cap, 134 retained | 152.1 | 60.3 | 2.41× [2.03, 2.78] |
| RMSE callback | 5,000 × 32 | 200 | 6,028.0 | 1,755.2 | 3.45× [3.34, 3.58] |
| Native RMSE control | 512 × 12 | 1,000 | 121.3 | 123.6 | 0.89× [0.70, 1.08] |
| Native RMSE control | 5,000 × 32 | 200 | 828.7 | 826.2 | 0.95× [0.88, 1.02] |
| Sparse callback control | 1,000 × 64 | 50 | 269.5 | 252.8 | 1.04× [0.95, 1.13] |

The equally weighted target speedup was **2.42× [2.19, 2.64]**. At 1,000 rounds on 512 rows, throughput rose from about 345 to 1,057 rounds/s at median time. Median process peak working set increased from 86.48 to 87.82 MiB (+1.55%). It is a process high-water mark across all cases, measured after each fit and checks. It does not isolate cache allocation or cover worst-case inputs.

The 12 fixed-protocol cases matched the release wheel and each other on all 144 measured fits. The checks cover byte hashes of validation predictions, training and primary validation losses, best iteration and retained rounds. [Focused tests](../../../tests/test_training_prefix_cache.py) also compare tree state, RNG, per-round predictions, rates, callback events, checkpoints, mutations, early-stop pruning, exception cleanup and fallback behavior with replay explicitly forced.

**Noise and controls.** Five unchanged-wheel A/A blocks gave ratios from 0.94 to 2.13. Unrelated CPU load was present and some test jobs overlapped measurement. The first [pilot](pilot.jsonl) used a preliminary build before the lifetime and compiler safeguards. Its two native geometric speedups were 0.95× and 0.96×. The table uses only the revised build. Both native estimates again fell below 1.00×, with intervals spanning 1.00×. The sparse control changed direction.

A [native-only follow-up](controls.jsonl) repeated the same two ordinary fits on eight new pairs of warmed workers with balanced ABBA and BAAB blocks. Each block contained four timed batches, each with four small fits and one medium fit. For 512 rows the paired speedup was **0.988× [0.935, 1.045]**. For 5,000 rows it was **0.994× [0.961, 1.032]**. Each build won four blocks in each case. The repeat estimates are close to parity, but neither interval rules out a 3% slowdown.

**Real deadline.** A separate 250 ms callback stopped when elapsed time plus two average rounds reached the allowance. In six pairs the tag completed a median 164.5 rounds (140–216), and Phase 1A completed 370.5 (298–447). Median elapsed times were 247.8 and 249.2 ms. The two models can differ here because the clock selects different rounds. A controlled-clock test confirmed matching stops for equal elapsed-time sequences. This synthetic run does not establish an equal-time accuracy gain on real tasks.

## 3. Regression budgets on the released wheel

All 39 archived training, stopping and development payloads and their row-index hashes were verified. They contain 44,728 training rows, 8,942 stopping rows and 16,016 development rows across 13 tasks. Only the stop partition selected rounds. The development rows were reused for this exploratory study. No confirmation or official test scores were opened. The old seed-0 runs for **both** libraries matched all 13 archived prediction hashes, selected rounds and RMSEs at the historical budget.

Seven conditions × three seeds × 13 tasks yielded **273 successful fits**. CTBoost used the same depth-6 recipe throughout, learning rate 0.05, alpha 0.05 and Bernoulli subsampling at 0.8. The four settings below vary just the cap and patience. CatBoost 1.2.10 used its automatic rate at 200 rounds. At the larger budget we repeated the fit both with that same rate and with its usual automatic choice.

| Change from 200 rounds and patience 25 | Median RMSE reduction [95% interval] | Better / tied / worse | Median fit-time ratio |
|---|---:|---:|---:|
| CTBoost B, 1,000 / 25 | 0.47% [0.02, 0.80] | 11 / 2 / 0 | 1.15× |
| CTBoost C, 200 / 50 | 0.00% [0.00, 0.00] | 3 / 10 / 0 | 1.20× |
| CTBoost D, 1,000 / 50 | 0.90% [0.36, 2.33] | 11 / 2 / 0 | 2.44× |
| CatBoost D, 1,000 / 50, rate held fixed | 1.77% [0.00, 2.53] | 9 / 3 / 1 | 2.34× |
| CatBoost D, 1,000 / 50, rate recalculated | 2.57% [1.04, 3.55] | 13 / 0 / 0 | 3.82× |

Average the three seeds within each task first. The reduction is 100 × (1 − trial RMSE / reference RMSE), then the median across tasks. Fit-time ratios use the same aggregation. Time measurements here include estimator setup and are sensitive to load and arm order. No callbacks or refits were used.

The cap had more effect than patience alone. With the larger cap, increasing patience from 25 to 50 gained a further 0.27% at 1.83× the fit time. CTBoost A retained 6,808 trees, including 1,519 root-only trees. D retained 17,051 trees, including 9,271 root-only trees. Thus 7,752 of the 10,243 net additional trees had no split. A root-only tree can still change the intercept. CTBoost trims history at the retained round, so completed rounds are inferred and marked as such in the records.

CTBoost's median excess RMSE over CatBoost was 4.65% under A. Under D it was 4.27% with the competitor rate held fixed and 5.58% with the rate recalculated. More rounds help both methods. These results do not justify weakening the significance gate or changing the existing 1,000 / 50 adapter. The next quality comparison needs matched time budgets and independent tasks. Full-precision per-task means for every arm are in [summary.json](summary.json).

## 4. Other diagnostics on the release

- **Staged prediction.** On 128 rows, all 40 prefixes agreed with direct prefix requests on fresh and reloaded models. Median fresh-model times were 0.045 ms for stage one, 0.258 ms for ten stages, 2.123 ms for all and 0.161 ms for the final prediction alone. The reloaded all-stage and final-only times were 1.909 and 0.096 ms.
- **Tree building.** The [CPU profile](histograms.json) recorded 8,192 bins for 5,000 × 32 and 65,536 for 20,000 × 256. Three double arrays would occupy 192 KiB and 1.5 MiB per full copy. The profiler does not count actual copies, so these numbers cannot establish a saving from changing ownership.
- **Category alignment.** [Pandas 3.1.2 checks](serving.json) passed with inferred dictionaries that were identical, reordered, subsets or included unseen labels and missing values. Both fresh and reloaded predictions matched manually aligned codes at 1, 64, 999, 1,000 and 4,096 rows. Timing order varied. The largest cases used 360 or 560 calls per variant. Treat p95 as exploratory. No changes were made to staged prediction, histogram ownership or category handling.

## 5. Verification and reproduction

**Environment.** Windows 11 build 26300, Ryzen 7 5800X3D, Python 3.12.11, MSVC 19.44, pybind11 2.13.6, NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1, scikit-learn 1.10.0 and psutil 7.2.2. The public Windows AMD64 wheel had CUDA 12.8 support. All work used CPU. The native extension SHA-256 from the wheel was `b7d6aca77887e800efa12acc498859ba44aa24b6151a744cd3c7f8e92ba48526`. The two local CMake builds used Ninja, Release, C++17, CUDA off and native tests on. Each benchmark process checked which extension it loaded.

[Training fixtures](training.py) use NumPy seed 42, model seed 17, depth 4, learning rate 0.05, Bernoulli 0.8, alpha 0.05 and an extra 20% validation sample rounded down. Fit timing excludes construction of pools, interpreter startup and post-fit checks. Wheel measurements used five warm process blocks for A/A and five for the matched pairs with alternating ABBA and BAAB order. The broader wheel screen ran once per case. The [matched build comparison](comparison.jsonl) used fresh processes in AB, BA, BA, AB, AB, BA order on logical CPU 6. The nine eligible cases share a process in each block. Intervals use 10,000 bootstrap draws, seed 165, resampling whole process pairs or whole datasets. Small samples and background load limit inference.

The revised build passed 130 focused tests, the CTest native smoke test and a strict MkDocs build. Its full Python run with three workers passed **2,592** tests with **144 skips** and three warnings. Skips included CUDA, optional integrations and comparison packages. A separate rerun of 16 test modules with LightGBM 4.7.0 and XGBoost 3.4.1 passed all 247 tests. That count overlaps the full run. There were pandas deprecation warnings. Neither Linux nor GPU execution was validated.

### Verify the recorded results without fitting models

From the repository root, use Python 3.12 with NumPy installed. [summarize.py](summarize.py) reads the compressed records directly, checks the regression script and row hashes, compares the historical task scores, and checks output parity across the wheel and matched builds. Run without Python's optimization flag to keep assertions enabled.

```powershell
python -B benchmarks/results/performance_0165/summarize.py
git diff --exit-code -- benchmarks/results/performance_0165/summary.json
```

### Rerun the experiments

Use a fresh scratch directory outside the checkout. Copy the Python scripts there to keep the archived files intact. Use a separate Python environment with the pinned packages above, CatBoost 1.2.10 and the wheel in [wheel.json](wheel.json). Keep `CTBOOST_PROFILE` unset for all timed runs. The selected affinity requires logical CPU 6. Four-thread checks additionally use 8, 10 and 12 when available. Start with the released wheel.

```powershell
$repo = (Get-Location).Path
$scratch = New-Item -ItemType Directory -Path (Join-Path $env:TEMP ([guid]::NewGuid().ToString()))
Copy-Item "$repo/benchmarks/results/performance_0165/*.py" -Destination $scratch
Set-Location $scratch
$env:PYTHONPATH = ''
$env:CTBOOST_HIST_THREADS = $env:CTBOOST_NODE_HIST_THREADS = '1'
python -B training.py --out wheel.jsonl
python -B attribution.py attribution.json
python -B histograms.py histograms.json
python -B serving.py --time --cpu 6
```

For the regression screen, [recover.py](recover.py) reconstructs the three roles from OpenML and compares the serialized files with the original plans. Install the older serialization stack in an isolated target directory. The newer wheel environment loads only verified roles. To reuse cached downloads add `--offline` to recovery. No downloaded features, labels or fitted models are included in this branch.

```powershell
python -m pip install --target regdata/deps numpy==2.0.2 pandas==2.3.3 scikit-learn==1.6.1 pyarrow==20.0.0 scipy==1.15.3
python -I -B recover.py --root regdata --repo $repo
python -I -B regression.py --data regdata --cpus 0,2,4,6 --out regression.jsonl
python -I -B regression.py --data regdata --cpus 0,2,4,6 --out regression.jsonl --check
```

The [compressed log](regression.jsonl.gz) contains all 273 records, stopping trajectories, model sizes and tree counts. The uncompressed SHA-256 is `bf5afbed031aab0653f1a50c32a7f27624e9572c8b9692a0fb4191688d900d70`. [verification.json](verification.json) lists the task identifiers, source hashes and role hashes.

Finally, from a Visual Studio developer shell with CMake, Ninja, Python and pybind11 available, build both source revisions in separate directories. Each destination must contain its matching Python package and compiled extension. Run these commands in the same scratch directory with the variables above.

```powershell
foreach ($build in @('baseline','candidate')) {
    $revision = if ($build -eq 'baseline') { 'v0.1.65' } else { '46a37f8' }
    $source = New-Item -ItemType Directory -Path "$scratch/$build"
    git -C $repo archive -o "$scratch/$build.tar" $revision CMakeLists.txt ctboost include src cuda tests/native
    tar -xf "$scratch/$build.tar" -C $source
    cmake -S $source -B "$source/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCTBOOST_ENABLE_CUDA=OFF -DCTBOOST_BUILD_NATIVE_TESTS=ON "-DPython_EXECUTABLE=$(python -c 'import sys; print(sys.executable)')" "-Dpybind11_DIR=$(python -m pybind11 --cmakedir)"
    cmake --build "$source/build" --parallel 4
    cmake --install "$source/build" --prefix $source
}
python -B compare.py --baseline baseline --candidate candidate --out comparison.jsonl
python -B controls.py --baseline baseline --candidate candidate --out controls.jsonl
```

The historical pilot is retained for transparency. Reproduction targets the revised candidate. Host timings and exact binary digests can vary across builds.
