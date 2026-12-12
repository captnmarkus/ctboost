# CTBoost 0.1.67

This release reduces repeated work in CPU training and staged prediction.
The three changes apply automatically. Conditional feature testing, the
significance threshold and the subsequent search for a split point are
unchanged.

## What changes in practice

- **Ordinary CPU fits.** During tree construction, CTBoost transfers the
  computed histogram to the local reduction step and lets child nodes read
  histograms already held by their parent. This avoids copying gradient,
  Hessian and weight arrays. Peak memory can still be similar.
- **Training with Python callbacks.** Eligible fits reuse training bins
  and scores from round three. This also helps schedules and multiple
  metrics that use the Python loop. Validation still scores all trees
  through the current round. See [eligibility and memory limits](https://captnmarkus.github.io/ctboost/guides/training/#cpu-training-with-callbacks).
- **Predictions after successive rounds.** Use a single
  [`staged_predict` iterator](https://captnmarkus.github.io/ctboost/guides/deployment/#staged-prediction) to
  inspect a learning curve. Eligible CPU models can add just the new
  trees after the second result. For the final score alone, call `predict`.

## Local CPU measurements

These are paired development builds on one Windows 11 machine with a
Ryzen 7 5800X3D, Python 3.12 and MSVC. Each measurement used one logical CPU
and one histogram thread. The table shows geometric means of paired speed
ratios with 95% bootstrap intervals. The comparisons use different baselines
and cannot be multiplied together.

| Workload | Comparison | Speedup (95% interval) |
|---|---|---:|
| Nine eligible Python-controlled training cases | 0.1.65 source versus training reuse alone | 2.42× (2.19–2.64) |
| Four ordinary RMSE fits without callbacks | 0.1.65 source versus all three changes | 1.20× (1.16–1.24) |
| All 40 stages on 128 raw rows, fresh RMSE model | Incremental prediction alone | 7.16× (7.10–7.23) |
| All 200 stages on 128 prepared rows, JSON-reloaded RMSE model | Incremental prediction alone | 33.05× (32.76–33.35) |

The [training study](https://github.com/captnmarkus/ctboost/blob/v0.1.67/benchmarks/results/performance_0165/README.md)
compared six process pairs per case. For 1,000 RMSE rounds with a callback
on 512 rows and 12 features, median fit time fell from 2.90 s to 0.95 s.
The ordinary native controls in that study were noisy. A separate
[histogram and prediction study](https://github.com/captnmarkus/ctboost/blob/v0.1.67/benchmarks/results/performance_0166/README.md)
measured the combined changes on eight more process pairs per ordinary fit.
Individual speedups ranged from 1.05× to 1.37×. Fit timings exclude pool
construction.

Median time to consume all 40 stages fell from 1.32 ms to 0.18 ms. For the
200-stage workload it fell from 23.94 ms to 0.73 ms. The two workloads differ
in input preparation and model length. Each stage matched a separate prediction
at the same round, byte for byte, on both fresh and reloaded models.

Final-only prediction time stayed close to parity. Other work was running
on the host, and repeated measurements could not rule out a slowdown above
3% at the 95th percentile for some controls. Check your own batch sizes,
number of stages consumed and latency distribution. The studies do not
establish GPU speedups or gains in predictive quality.

The [deadline study](https://github.com/captnmarkus/ctboost/blob/v0.1.67/benchmarks/results/performance_0167/README.md)
tested the effect of spending saved time on more rounds. On 13 previously
examined regression tasks, halving the learning rate under the same time
allowances worsened RMSE on 10 tasks. Training defaults remain unchanged.

## Upgrading

Upgrade CTBoost to use the new native code. Existing saved models work
without retraining. Applications linked to the C++ library should rebuild.
If a callback stops at a wall-clock deadline, the faster fit can reach a
different round and produce a different model. See
[compatibility](https://captnmarkus.github.io/ctboost/reference/compatibility/) for upgrade guidance.
