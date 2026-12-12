# CTBoost 0.1.67 release evaluation

12 December 2026 · [Original plan](../performance_0165/plan.md) · [Per-task results](summary.json) · [Timed fits](budget.jsonl) · [Frozen limits](limits.json)

**Decision.** Ship the three execution improvements. Keep conditional testing, split search and existing training settings. The proposed lower learning rate failed the development criterion. No new training policy advanced to confirmation.

## Phase 2. What changes under a deadline?

The [first study](../performance_0165/README.md) completed 273 fixed-budget fits on the 0.1.65 wheel. Moving from 200 rounds with patience 25 (A) to 1,000 with patience 50 (D) lowered median development RMSE by 0.90% at 2.44× the median paired fit cost. Of the 39 CTBoost seed and task pairs, 31 retained more trees with splits and 31 achieved lower stopping loss. That warranted the planned test of learning rate 0.025 alongside the current 0.05.

The next screen used the same 13 regression tasks, three seeds (0, 17, 43), stopping roles and development rows. The old and new builds are CPU Release builds of `v0.1.65` and the 0.1.67 candidate on Windows 11 with MSVC 19.44. The compiler, Python 3.12.11, NumPy 2.5.5, pandas 3.1.2, CatBoost 1.2.10 and input payloads were held constant. All arms used a deadline callback. The first study used native early stopping without callbacks. Compare accuracy changes within each study.

| Condition | Budget stops / 39 | Median completed | Median retained | Median seconds |
|---|---:|---:|---:|---:|
| CTBoost 0.1.65 A | 24 | 105 | 105 | 2.198 |
| CTBoost 0.1.67 A | 6 | 200 | 184 | 1.356 |
| CTBoost 0.1.65 D | 33 | 107 | 106 | 2.216 |
| CTBoost 0.1.67 D | 20 | 260 | 238 | 2.067 |
| CTBoost 0.1.67 E, D with learning rate 0.025 | 28 | 252 | 249 | 2.271 |
| CatBoost A | 23 | 54 | 54 | 1.380 |
| CatBoost D, rate fixed at A | 34 | 61 | 57 | 2.320 |
| CatBoost D, rate recalculated | 39 | 70 | 69 | 2.331 |

Every comparison below uses mean RMSE over three seeds within a task. The reported reduction is the median of 100 × (1 − trial / reference) over the 13 tasks. Positive values favor the trial. Intervals use 10,000 paired dataset bootstrap samples with seed 167. Full-precision absolute RMSEs are in [summary.json](summary.json).

| Reference → trial | Median RMSE reduction [95% interval] | Better / tied / worse |
|---|---:|---:|
| CTBoost 0.1.65 A → 0.1.67 A | 0.36% [0.00, 2.17] | 8 / 5 / 0 |
| CTBoost 0.1.65 D → 0.1.67 D | 0.64% [0.19, 2.50] | 11 / 2 / 0 |
| CTBoost 0.1.67 A → D | 0.44% [0.00, 0.83] | 9 / 2 / 2 |
| CTBoost 0.1.67 D → E | −0.94% [−2.50, −0.26] | 3 / 0 / 10 |
| CatBoost A → D, fixed rate | 0.57% [0.00, 1.08] | 9 / 1 / 3 |
| CatBoost A → D, automatic rate | −10.67% [−18.68, −1.12] | 1 / 0 / 12 |
| CatBoost D, fixed rate → CTBoost 0.1.67 D | −3.97% [−9.53, −0.91] | 3 / 0 / 10 |
| CatBoost D, automatic rate → CTBoost 0.1.67 D | 3.14% [−6.19, 12.70] | 7 / 0 / 6 |

**Interpretation.** More rounds can be useful under a real deadline. When the old and new builds selected the same round, all 25 of those 78 paired predictions matched byte for byte. CatBoost's automatic learning rate depends on the iteration cap and every automatic long run was cut short. The change of sign against the fixed-rate control illustrates why this panel cannot establish a library ranking. These are exploratory development measurements on one busy machine. They are neither an independent holdout nor an official TabArena result.

### Protocol and limitations

- [budget.py](budget.py) verified the previous role hashes. For each task, two 25-round training-only runs of the original build set the deadline to 16 times the shorter elapsed time, rounded to milliseconds and clipped to 0.75–3 seconds. Limits were saved and hashed before the new timed comparisons. The earlier development scores were already known.
- Four workers used separate pinned logical CPUs 0, 2, 4 and 6. Each task and seed ran its eight conditions serially on one CPU in shuffled order. The wall-clock limit covers estimator and feature preparation, training, stopping, pruning and development prediction. Data verification, disk loading and metric calculation are outside it. There was no cross-validation or refit. Process CPU time was recorded separately. Jobs and other applications shared the machine.
- The callback stopped when elapsed time plus two average rounds reached 80% of the limit. The reserve allowed finalization and prediction. A common allowance permits different actual runtimes. All **312 fits** completed, none exceeded its limit. The highest elapsed-to-limit ratio was 92.34%. CatBoost budget stops are inferred from the cap, best iteration and patience. CTBoost records callback decisions directly.
- CatBoost D uses the task and seed's recorded 200-round rate. A second long arm leaves CatBoost free to recalculate the rate. Both use the same category mapping and stopping protocol. CTBoost keeps depth 6, alpha 0.05, Bernoulli 0.8, ordered categorical statistics and L2 of 1 in every arm.
- Advancing E required at least 1% median improvement over D, a positive lower bound and at most 20% of tasks worsening by more than 2%. Four tasks worsened by more than 2% and the median went in the wrong direction. The plan stops here. No confirmation or official test rows were scored.

### Why root-only trees remain

Of the 10,243 net extra retained trees in the original A-to-D study, 7,752 were root-only. [Two diagnostic replays](roots.json) used the released wheel and seed 17 on the tasks with the highest root-only shares for that seed. Development predictions, leaf counts and validation histories matched the archived hashes. All 1,036 retained root-only trees in these fits had stopping p-values above 0.05 and nonzero constant contributions before rounding into the running score.

| Data | Root-only / retained | Longest uninterrupted run | Runs followed by another split | Splitting trees after round 200 |
|---|---:|---:|---:|---:|
| Protein | 501 / 663 | 56 | 59 | 36 |
| Wine quality | 535 / 712 | 35 | 68 | 49 |

These selected cases show why stopping after a sequence of root-only trees can discard later splits. They do not measure how frequently this happens in other data.

## Phase 3. Release decision

| Change | Evidence and scope | Decision |
|---|---|---|
| [1A, training reuse](../performance_0165/README.md) | 2.42× [2.19, 2.64] across nine eligible fits. All equal-round checks matched. Ordinary controls were near parity on repeat. | Keep the local CPU guards and replay on mutation. |
| [1B, staged prediction](../performance_0166/README.md) | 7.16× [7.10, 7.23] for all 40 stages on raw data and 33.05× [32.76, 33.35] for all 200 on a prepared pool. | Keep incremental scoring. First and final calls had no consistent regression on repeat. |
| [1C, histogram ownership](../performance_0166/README.md) | 15.25% less time in isolation. Across four ordinary fits the combined build used 16.71% less time than the original tag. | Keep both ownership changes. Neither alone showed the same benefit across tasks. |
| Lower learning rate | E worsened RMSE on 10 of 13 tasks at matched allowances. | Keep existing defaults. |

The performance studies found no repeatable slowdown above the planned 3% threshold on the ordinary controls and no median process peak growth above 10%. Some p95 intervals remain wide enough to allow a slowdown exceeding 3%. The estimates apply to the measured Windows CPU cases. There is no claim of a GPU improvement. The release includes the existing conservative fallbacks, model compatibility and unchanged conditional-inference logic. The [release notes](../../../docs/release-0.1.67.md) explain eligibility.

### Checks on the release builds

The same two CPU binaries used for the deadlines passed a fresh [training replay](verify.jsonl) and a [model and stage comparison](parity.jsonl). In six process pairs, all 144 fixed-round fits matched on predictions, training loss, validation history, best round and retained round. Twelve additional wall-clock stops were excluded from the equality check because elapsed time determines their round count. Model state and every stage agreed for all eight mixed cases, including sparse data, constraints, categorical features and both multiclass strategies. The staged checks included a JSON round trip.

The deadline records also reproduce the learning rates for all 273 fits with a corresponding policy in the earlier study, including CatBoost's automatic and fixed-rate controls. In the 104 of those fits that selected the same round as before, the recorded prediction hash and RMSE both matched.

### Latency follow-up

The original staged study measured too few long sequences per process to use their p95s. This [follow-up](tails.jsonl) used 1,000 calls for **each** request in each of six process pairs, comparing the original tag with all three changes. A Linux build and test suite overlapped the first part of the run. The [control repeat](repeat.jsonl) took 4,096 calls per process after those jobs finished. Other applications continued to share the host.

| Request | p95 before → after, ms | Paired p95 speedup [95% interval] | Repeat speedup [95% interval] |
|---|---:|---:|---:|
| Raw, first of 40 | 0.0912 → 0.0911 | 1.08× [0.93, 1.29] | 1.20× [1.13, 1.28] |
| Raw, first 10 | 0.379 → 0.195 | 2.24× [1.57, 3.37] | — |
| Raw, all 40 | 6.93 → 0.621 | 7.33× [4.72, 10.71] | — |
| Raw, final only | 0.237 → 0.214 | 1.24× [0.93, 1.79] | 1.01× [0.97, 1.07] |
| Prepared, first of 200 | 0.0191 → 0.0200 | 1.01× [0.85, 1.25] | 0.90× [0.78, 1.03] |
| Prepared, first 10 | 0.323 → 0.116 | 2.83× [2.46, 3.33] | — |
| Prepared, all 200 | 86.85 → 4.51 | 17.84× [13.64, 22.00] | — |
| Prepared, final only | 0.582 → 2.494 | 0.57× [0.26, 1.42] | 0.99× [0.88, 1.10] |

Absolute values are medians of process p95s. Speedups are geometric means of paired ratios with the [same bootstrap](../performance_0166/summarize.py) as the original study. The large final-only p95 difference on prepared rows did not recur. In the repeat, first-stage p95 on those rows was slower. Both final-only median ratios also favored the old build in both runs, with wide intervals spanning parity. These results prompted a further check for load imbalance.

The [interleaved diagnostic](interleaved.jsonl) used 12 groups of three fresh processes on CPU 6. A second copy of the old build served as a negative control. For each request, each process timed 24 batches of 64 calls. Each order of the three processes occurred four times, shuffled with seed 167. The table compares each process with the first old build, using the same paired bootstrap across groups. The [driver](interleaved.py) also measured thread cycles per call across each batch, including loop overhead. Cycle counts provide a second check on CPU work and can vary with CPU frequency.

| Request | Median speedup | p95 speedup [95% interval] | Old versus duplicate old, p95 | Thread cycle ratio, old/new |
|---|---:|---:|---:|---:|
| Raw, first of 40 | 0.999× | 0.994× [0.961, 1.029] | 0.987× | 1.038× |
| Raw, final only | 1.014× | 0.968× [0.919, 1.003] | 0.977× | 1.018× |
| Prepared, first of 200 | 1.031× | 1.029× [1.006, 1.053] | 0.948× | 1.052× |
| Prepared, final only | 0.981× | 1.090× [0.730, 1.600] | 0.693× | 1.008× |

With the batches interleaved, the largest estimated median slowdown fell to 1.95%. Raw final-only p95 was 3.3% slower in this check, after favoring the new build in both earlier runs. The large swings on prepared final-only calls also occurred between identical builds. There was no consistent p95 regression for the same request across runs, and the measurements cannot guarantee a 3% latency bound. Recheck tail latency on a dedicated host for latency-sensitive deployments.

## Reproduction

Run `python -B benchmarks/results/performance_0167/summarize.py` from the checkout with Python 3.12 and NumPy, keeping assertions enabled. It verifies the calibration and script hashes, all task and seed combinations, same-round parity and thresholds. The raw comparison requires the [verified roles and Python dependencies](../performance_0165/README.md). Build the two revisions in separate directories using the CPU build procedure in that report. Name their package roots `old` and `new` and pass their parent as `--root`. Use an empty working directory and a system with the indicated CPUs.

```powershell
python -B "$study/budget.py" --root $builds --data $roles --limits limits.json --pilot
python -B "$study/budget.py" --root $builds --data $roles --limits limits.json --out budget.jsonl
python -B "$study/summarize.py" --directory .
```

Here `$study` is this study directory, `$builds` is the parent of the two installs, and `$roles` is the role cache. Run the separate [root diagnostic](roots.py) from a copy of the script with the original Windows CPython 3.12 wheel using `python -I -B roots.py --cache $roles --cpu 8`. Repeated time budgets will vary with machine load.

Run `python -B benchmarks/results/performance_0167/check_release.py` to validate the recorded builds, outputs and sample counts and calculate the paired timing estimates. To repeat the measurements, use copies of `old` and `new` named `tag` and `staged` in a fresh directory. From that directory, reuse the earlier scripts with two edits to a temporary copy of the timing harness. The first selects the original tag as baseline. The second runs 125 requests in each of eight timing blocks for every case. The separate control repeat retains 512 requests per block.

```powershell
python -B "$study/../performance_0165/compare.py" --baseline tag --candidate staged --out verify.jsonl
python -B "$study/../performance_0166/parity.py" --root . --out parity.jsonl
$code = Get-Content "$study/../performance_0166/stages.py" -Raw -Encoding UTF8
$code = $code.Replace('"both" if tag', '"tag" if tag')
$code = $code -replace 'repeats = 125 if .*', 'repeats = 125'
Set-Content -LiteralPath tails.py -Value $code -Encoding UTF8
python -B tails.py --root . --out tails.jsonl
python -B tails.py --root . --out repeat.jsonl --controls
python -B "$study/interleaved.py" --root . --out interleaved.jsonl
```
