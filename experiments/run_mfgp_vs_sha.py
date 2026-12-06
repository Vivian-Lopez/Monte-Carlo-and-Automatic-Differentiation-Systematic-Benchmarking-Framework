"""Compare profilers by replaying one complete candidate-by-budget grid."""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarking.profiling.guarded_sha.analysis import group_by_task
from benchmarking.profiling.guarded_sha.config import CandidateConfig, LocalVolProfilerConfig
from benchmarking.profiling.guarded_sha.objective import best_observation, score_observations, valid_observations
from benchmarking.profiling.guarded_sha.profiler import GuardedSHAProfiler
from benchmarking.profiling.guarded_sha.reporting import read_observations
from benchmarking.profiling.multi_fidelity_gp import Prediction, choose_batch, predict_full_runtime

DEFAULT_POOL = (ROOT / "results/guarded_sha_local_vol_gcp/20260611_152107/combined_clean"
                / "20260611_153812/candidate_observations.csv")


def task_grid(rows, budgets):
    grid = {}
    by_id = {}
    for row in rows:
        key = (row.candidate_id, row.budget_M)
        if key in grid:
            raise ValueError(f"Duplicate cell {key}. Replay each independent grid separately.")
        grid[key] = row
        parts = row.candidate_id.split("|")
        if len(parts) != 5:
            raise ValueError(f"Malformed candidate ID {row.candidate_id}")
        candidate = CandidateConfig(parts[1], row.task, row.engine, row.ad_mode, row.instance_type, None)
        if candidate.candidate_id != row.candidate_id:
            raise ValueError(f"Inconsistent metadata for {row.candidate_id}")
        by_id[row.candidate_id] = candidate
    expected = {(key, budget) for key in by_id for budget in budgets}
    if grid.keys() != expected:
        raise ValueError(f"Expected a complete grid. Missing {sorted(expected - grid.keys())}, "
                         f"unexpected {sorted(grid.keys() - expected)}")
    if len({c.workload_type for c in by_id.values()}) != 1:
        raise ValueError("Replay each workload separately")
    return list(by_id.values()), grid


def sha_queries(config, candidates, rows, guarded):
    profiler = GuardedSHAProfiler(config, candidates)
    simulate = profiler.simulate_guarded_sha if guarded else profiler.simulate_plain_sha
    _, decisions = simulate(rows)
    queries = defaultdict(list)
    for decision in decisions:
        queries[decision.budget_M].append(decision.candidate_id)
        if decision.budget_M == config.probe_budgets[-1] and decision.promoted:
            queries[config.full_budget].append(decision.candidate_id)
    return queries


def model_queries(candidates, budgets, quotas, objectives, reveal, use_gp=True, terminal_optimism=1.0):
    """reveal(id, M) is the policy's only access to measurements."""
    history = []
    queries = {}
    forecasts = {}
    for i, budget in enumerate(budgets):
        if i == 0:
            selected = [candidate.candidate_id for candidate in candidates]
        else:
            if use_gp:
                predictions = predict_full_runtime(candidates, history, budgets[0], budgets[-1])
                forecasts[budget] = {
                    key: dict(full_runtime_median_ms=math.exp(p.log_runtime_mean),
                              full_log_runtime_sd=p.log_runtime_sd)
                    for key, p in predictions.items()
                }
            else:
                latest = valid_observations(row for row in history if row.budget_M == budgets[i - 1])
                predictions = {row.candidate_id: Prediction(math.log(row.runtime_ms), 0,
                                                             row.cost_per_run / row.runtime_ms)
                               for row in latest}
            optimism = terminal_optimism if budget == budgets[-1] else 1.0
            selected = choose_batch(predictions, objectives, quotas[i], optimism)
        queries[budget] = selected
        history.extend(reveal(key, budget) for key in selected)
    return queries, forecasts


def evaluate(queries, grid, config):
    full = config.full_budget
    attempts = [grid[key, budget] for budget, keys in queries.items() for key in keys]
    finalists = [row for row in attempts if row.budget_M == full]
    reference = [row for row in grid.values() if row.budget_M == full]
    results = {}
    for objective in config.objectives:
        winner = best_observation(finalists, objective)
        scores = score_observations(reference, objective)
        selected = winner[0].candidate_id if winner else None
        regret = 100 * (scores[selected] / min(scores.values()) - 1) if winner else None
        results[objective.name] = dict(candidate=selected, regret_pct=regret)

    def total(field):
        values = [getattr(row, field) for row in attempts]
        return sum(values) if all(v is not None and math.isfinite(v) and v >= 0 for v in values) else None

    return dict(queries=queries, path_count=sum(row.budget_M for row in attempts),
                full_runs=len(finalists), replay_runtime_ms=total("runtime_ms"),
                replay_cost=total("cost_per_run"), objectives=results)


def compare(rows, budgets):
    if not rows or len(budgets) < 2 or list(budgets) != sorted(set(budgets)) or budgets[0] < 1:
        raise ValueError("Supply a nonempty pool and increasing positive probe and full budgets")
    config = LocalVolProfilerConfig(probe_budgets=list(budgets[:-1]), full_budget=budgets[-1])
    report = {}
    for task, task_rows in group_by_task(rows).items():
        candidates, grid = task_grid(task_rows, budgets)

        def reveal(key, budget):
            return grid[key, budget]

        methods = {}
        for baseline in ("plain_sha", "guarded_sha"):
            queries = sha_queries(config, candidates, task_rows, guarded=baseline == "guarded_sha")
            methods[baseline] = queries, {}
            quota = [len(queries[b]) for b in budgets]
            methods["gp_matched_" + baseline] = model_queries(candidates, budgets, quota,
                                                              config.objectives, reveal)
        # A standalone, outcome-independent schedule. Confirm one configuration per task.
        lean = [math.ceil(len(candidates) / 2 ** i) for i in range(len(budgets) - 1)] + [1]
        for name, use_gp in (("gp_lean", True), ("latest_probe_lean", False)):
            methods[name] = model_queries(candidates, budgets, lean, config.objectives, reveal, use_gp)
        methods["gp_lean_final_median"] = model_queries(
            candidates, budgets, lean, config.objectives, reveal, terminal_optimism=0.0)
        report[task] = {}
        for name, (queries, forecasts) in methods.items():
            metrics = evaluate(queries, grid, config)
            if forecasts:
                metrics["full_budget_forecasts_before_query"] = forecasts
            report[task][name] = metrics
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", type=Path, default=DEFAULT_POOL)
    parser.add_argument("--budgets", nargs="+", type=int, default=[1000, 5000, 25000, 100000],
                        help="Increasing path counts, ending with the oracle fidelity")
    parser.add_argument("--output", type=Path, help="Write per-task metrics, queries and selected IDs as JSON")
    args = parser.parse_args()
    report = compare(read_observations([args.observations]), args.budgets)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        source = args.observations.relative_to(ROOT) if args.observations.is_relative_to(ROOT) else args.observations
        args.output.write_text(json.dumps(dict(observations=str(source), budgets=args.budgets,
                                               tasks=report), indent=2, allow_nan=False) + "\n")
    print("Task          Policy                  Full runs       Paths   Balanced regret")
    for task, policies in report.items():
        for name, result in policies.items():
            regret = result["objectives"]["balanced"]["regret_pct"]
            label = "no recommendation" if regret is None else f"{regret:.2f}%"
            print(f"{task:13} {name:23} {result['full_runs']:9} {result['path_count']:11,}   {label}")


if __name__ == "__main__":
    main()
