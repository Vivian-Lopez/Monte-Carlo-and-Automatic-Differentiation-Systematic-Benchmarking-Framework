import math
from dataclasses import replace

import numpy as np
import pytest

from benchmarking.profiling.guarded_sha.config import CandidateConfig, Observation
from benchmarking.profiling.guarded_sha.reporting import read_observations
from benchmarking.profiling.multi_fidelity_gp import predict_full_runtime
from experiments.run_mfgp_vs_sha import DEFAULT_POOL, compare


def test_two_fidelity_posterior_and_failed_observation():
    candidate = CandidateConfig("lv", "price_only", "rust", "none", "e2", None)
    row = Observation(candidate.candidate_id, "price_only", "rust", "none", "e2",
                      1000, "probe", True, runtime_ms=10, cost_per_run=0.1)
    p = predict_full_runtime([candidate], [row], 1000, 5000)[candidate.candidate_id]
    z = math.log(5)
    prior_var = 1 + 0.16 * z*z + 0.25
    cross_cov = 1 + 0.25 * math.exp(-0.5 * z*z)
    assert p.log_runtime_sd ** 2 == pytest.approx(prior_var - cross_cov**2 / (1.25 + 0.01 + 1e-9))
    assert math.exp(p.log_runtime_mean) == pytest.approx(50)
    second = replace(row, budget_M=3000, runtime_ms=15)
    updated = predict_full_runtime([candidate], [row, second], 1000, 5000)[candidate.candidate_id]
    assert updated.log_runtime_mean < p.log_runtime_mean
    assert updated.log_runtime_sd < p.log_runtime_sd
    assert not predict_full_runtime([candidate], [row, replace(second, valid=False)], 1000, 5000)


def test_replay_matches_sha_budget_and_hides_endpoint():
    rows = read_observations([DEFAULT_POOL])
    budgets = [1000, 5000, 25000, 100000]
    before = compare(rows, budgets)
    # Reversing endpoint rankings must never change the cells a policy acquires.
    changed = [replace(r, runtime_ms=1/r.runtime_ms, cost_per_run=1/r.cost_per_run)
               if r.budget_M == budgets[-1] else r for r in rows]
    after = compare(changed, budgets)
    for task, methods in before.items():
        for name, result in methods.items():
            assert result["queries"] == after[task][name]["queries"]
            assert result.get("full_budget_forecasts_before_query") == after[task][name].get(
                "full_budget_forecasts_before_query")
        for name in ("plain_sha", "guarded_sha"):
            assert [len(methods[name]["queries"][b]) for b in budgets] == [
                len(methods["gp_matched_" + name]["queries"][b]) for b in budgets]
            assert all(np.isclose(metric["regret_pct"], 0) for metric in methods[name]["objectives"].values())
        for budget in budgets[:-1]:
            assert methods["gp_lean"]["queries"][budget] == methods["gp_lean_final_median"]["queries"][budget]
        assert methods["gp_lean"]["full_budget_forecasts_before_query"] == (
            methods["gp_lean_final_median"]["full_budget_forecasts_before_query"])


def test_incomplete_grid_and_invalid_finalists():
    rows = read_observations([DEFAULT_POOL])
    budgets = [1000, 5000, 25000, 100000]
    with pytest.raises(ValueError, match="Missing"):
        compare(rows[1:], budgets)
    with pytest.raises(ValueError, match="Duplicate"):
        compare(rows + [rows[0]], budgets)
    report = compare([replace(row, correctness_passed=False, runtime_ms=None)
                      if row.budget_M == budgets[-1] else row for row in rows], budgets)
    for methods in report.values():
        for result in methods.values():
            assert result["full_runs"] > 0
            assert result["replay_runtime_ms"] is None
            assert result["objectives"]["balanced"] == dict(candidate=None, regret_pct=None)
