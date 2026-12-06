# Can a multi-fidelity Gaussian process beat successive halving?

The decision is which engine, AD mode and instance to deploy at 100,000 Monte Carlo paths. A 1,000-path benchmark is cheap evidence about that decision. Its winner can change as startup overhead gives way to per-path work. On the recorded t2d price-only workload, C++ took 4.89 ms and Rust 6.01 ms at 1,000 paths. At 100,000 paths the same pair took 475.23 ms and 445.10 ms.

## Reproduce the pilot

From the repository root, use the project's Python environment with NumPy installed.

```sh
python experiments/run_mfgp_vs_sha.py --output results/mfgp_vs_sha/pilot.json
python -m pytest -q tests/test_mfgp_vs_sha.py
```

The default input is the [committed GCP grid](../results/guarded_sha_local_vol_gcp/20260611_152107/combined_clean/20260611_153812/candidate_observations.csv). To replay a fresh grid, pass `--observations path/to/candidate_observations.csv --budgets 1000 5000 25000 100000`. Each file represents one workload and replicate. The driver checks for a row for each candidate at each requested budget, including recorded failures. The JSON contains the actual query IDs by path count, full-scale forecasts made **before** each GP batch, final recommendations, and the three objective regrets. Open a task's `full_budget_forecasts_before_query` and `queries` side by side to follow a decision.

## What the comparison measures

Both existing SHA implementations run with their normal promotion rules and union of speed-sensitive, balanced and cost-sensitive objectives. Each matched GP gets the same number of slots at every fidelity for each task. Only these counts pass from SHA to the GP. The GP begins with the same first probe, then chooses its own candidates using the measurements it has acquired. It may reconsider a candidate skipped at an earlier rung. A failed correctness, capacity or validity check removes that candidate from subsequent GP batches. Insufficient eligible candidates can leave slots unused, and the report counts actual attempts.

The **lean** schedule is independent of SHA. With four fidelities it queries all candidates, half, a quarter (rounding up), and one finalist per task. The latest-probe control ranks the preceding batch by its observed performance and uses the same objective rotation and lean quotas. The **final-median** GP uses the lean GP's probe choices and removes its uncertainty bonus for the final choice. This variant was added after inspecting the first pilot.

Each policy recommends only from valid full runs it purchased, using the repository's normalised weighted runtime and cost score. After that choice, the evaluator scores its candidate and the exhaustive winner against the same complete full-scale grid. Regret is `100 × (selected score / oracle score − 1)`. Zero means the policy found an observed optimum. A missing recommendation is recorded as null. Price-only results follow the archive's validity flags, including its Rust entries. See the [project's numerical validation notes](../README.md#research-report-and-limitations).

| Policy | Full runs | Total paths | Sum of recorded runtimes (s) | Balanced regret, pricing | Balanced regret, AD |
|---|---:|---:|---:|---:|---:|
| Plain SHA | 7 | 1,030,000 | 8.65 | 0% | 0% |
| GP matched to plain SHA | 7 | 1,030,000 | 13.58 | 17.53% | 99.52% |
| Guarded SHA | 17 | 2,315,000 | 21.76 | 0% | 0% |
| GP matched to guarded SHA | 17 | 2,315,000 | 21.72 | 0% | 0% |
| Lean GP | 2 | 505,000 | 6.08 | 37.77% | 99.52% |
| Lean GP, final median (exploratory) | 2 | 505,000 | 4.74 | 0% | 0% |
| Latest probe, same lean schedule | 2 | 505,000 | 4.73 | 0% | 0% |

Counts combine both tasks. Summed paths charge one nominal evaluation per cell. Runtime and cost sum the recorded per-run means of all queried cells. Actual collection included an exhaustive grid, warmups and repeats. Prospective wall time and billing also include startup, fitting, orchestration and parallel execution. The small timing difference between the two successful lean policies is below what this single grid can resolve.

## Learn the model through one decision

1. **Define the unknown.** Write `f(c, M)` for the latent log runtime in milliseconds of configuration `c` at path count `M`. A timing is a noisy observation of that function. A GP assigns a joint Gaussian distribution to the function values at any finite set of inputs. Draw two possible runtime curves through the C++ probe above. Can both fit that probe while predicting different full-scale winners? [Rasmussen and Williams, chapter 2](https://gaussianprocess.org/gpml/chapters/RW2.pdf)
2. **Choose what transfers.** Define `z = log(M / 1000)` for this grid. The prior mean is the task's median first-rung log runtime plus `z`. The covariance is `s(c,d) × [1 + 0.16zw + 0.25 exp(−(z−w)²/2)]`, where `w` is the other input's log path ratio. The constant gives related curves shared levels, the product allows shared deviations in slope, and the last term allows local curvature. The configuration similarity starts at 0.15 and adds 0.35 for a shared engine, 0.15 for shared AD mode, 0.15 for shared instance type and 0.20 for identical configuration. These weights and log-noise SD of 0.10 are pilot assumptions. Which pair of observations would you expect to tell you more about a Rust endpoint, and which term in this kernel encodes your reasoning?
3. **Condition on evidence.** For one probe with observed log runtime `y`, prior mean `m_p`, variance `v_p`, noise variance `n²`, and covariance `k` with the target, the target mean shifts by `k(y−m_p)/(v_p+n²)`. Its variance drops by `k²/(v_p+n²)`. Hold the model parameters fixed. If the probe lands exactly at its prior mean, which of the two quantities can still change? The implementation uses Cholesky factorisation for the same update with many observations. [GP regression equations](https://gaussianprocess.org/gpml/chapters/RW2.pdf)
4. **Turn a prediction into a query.** The GP predicts latent endpoint log runtime with mean µ and SD σ. Its median runtime is exp(µ). Its optimistic estimate is exp(µ−σ). Cost follows from the candidate's observed cost per millisecond. Each objective normalises these optimistic estimates by the fastest and cheapest predicted medians, and objectives take turns filling a batch, starting with balanced. The measurement budget moves through fixed fidelities. More general multi-fidelity optimisation can also decide which fidelity to buy. [Kandasamy et al., ICML 2017](https://proceedings.mlr.press/v70/kandasamy17a.html)
5. **Explain an actual miss.** Just before the lean GP's final AD decision on t2d, its medians were 2,366 ms for forward AD and 1,202 ms for reverse AD. Their log-runtime SDs were 1.539 and 0.694. The optimistic estimates were about 508 ms and 601 ms. The forward configuration won the last slot because of its greater uncertainty. What value does exploration have when there is exactly one query left and the recommendation must be one of the measured finalists? Change only the terminal uncertainty bonus and compare the two lean GP traces.

## Confirmatory experiment

Freeze the kernel, noise, acquisition rules, budgets, controls and metrics before opening fresh full-scale results. Use this historical grid for development. Collect independent complete grids across predeclared workload settings (for example, different local-volatility surfaces and time-step counts), with fresh VM sessions, randomised candidate order and identical warmup, repetition and validity checks. Use the existing guarded-SHA collector for each workload. Retain individual timings for checking noise and for measuring end-to-end overhead in a subsequent live run. Replay all policies on each identical grid. Independent sessions supply replication; rerunning the deterministic replay gives the same decisions.

Use balanced regret as the primary quality metric and report both tasks separately. At matched rung counts, test for lower paired regret. For an efficiency win, use a proposed non-inferiority margin of **one percentage point** of balanced regret and require lower measured profiling cost. Estimate paired differences across independent grids, with a 95% interval resampled by workload/session block, keeping all methods, tasks and objectives of a block together. Predeclare the replicate count after estimating paired variance from independent development sessions. Require the upper bounds of the regret difference and cost difference to clear their respective thresholds for a win. Count missing recommendations as failures and require no increase in failures. Report speed- and cost-sensitive regret, worst misses, coverage of predictive intervals on unrevealed endpoints and actual elapsed time as secondary outcomes.

Compare against both SHA policies and the lean latest-probe control. A gain over SHA alone can come from the budget schedule. A gain over the same-schedule control is the evidence needed to attribute value to the GP.
