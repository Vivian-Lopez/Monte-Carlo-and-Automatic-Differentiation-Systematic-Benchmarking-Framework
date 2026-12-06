"""Batch candidate selection from runtimes observed at multiple path counts."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from benchmarking.profiling.guarded_sha.config import CandidateConfig, ObjectiveWeights, Observation
from benchmarking.profiling.guarded_sha.objective import valid_observations


@dataclass(frozen=True)
class Prediction:
    log_runtime_mean: float
    log_runtime_sd: float
    cost_per_ms: float


def _kernel(left, right, first_budget):
    """Covariance on (configuration, log path count), in squared log-ms."""
    z = np.log([budget / first_budget for _, budget in left])[:, None]
    w = np.log([budget / first_budget for _, budget in right])[None, :]
    # Shared levels and slopes for related configurations, plus individual variation.
    similarity = np.full((len(left), len(right)), 0.15)
    for field, weight in (("engine", 0.35), ("ad_mode", 0.15),
                          ("instance_type", 0.15), ("candidate_id", 0.20)):
        lhs = [getattr(candidate, field) for candidate, _ in left]
        rhs = [getattr(candidate, field) for candidate, _ in right]
        similarity += weight * np.equal.outer(lhs, rhs)
    return similarity * (1.0 + 0.16 * z * w + 0.25 * np.exp(-0.5 * (z - w) ** 2))


def predict_full_runtime(candidates: list[CandidateConfig], history: list[Observation],
                         first_budget: int, full_budget: int) -> dict[str, Prediction]:
    """Condition one task's GP using only revealed observations."""
    rows = valid_observations(history)
    by_id = {c.candidate_id: c for c in candidates}
    blocked = {row.candidate_id for row in history if not valid_observations([row])}
    rates = {row.candidate_id: row.cost_per_run / row.runtime_ms for row in rows}
    eligible = [c for c in candidates if c.candidate_id in rates and c.candidate_id not in blocked]
    if not eligible:
        return {}

    train = [(by_id[row.candidate_id], row.budget_M) for row in rows]
    target = [(candidate, full_budget) for candidate in eligible]
    # Prior median runtime grows proportionally to M. Fit its intercept at the first rung.
    intercept = np.median([math.log(row.runtime_ms) for row in rows if row.budget_M == first_budget])
    offsets = intercept + np.log([row.budget_M / first_budget for row in rows])
    residuals = np.log([row.runtime_ms for row in rows]) - offsets
    covariance = _kernel(train, train, first_budget)
    covariance += (0.10 ** 2 + 1e-9) * np.eye(len(rows))
    chol = np.linalg.cholesky(covariance)
    projected = np.linalg.solve(chol, _kernel(train, target, first_budget))
    means = intercept + math.log(full_budget / first_budget) + projected.T @ np.linalg.solve(chol, residuals)
    variances = np.diag(_kernel(target, target, first_budget)) - np.sum(projected ** 2, axis=0)
    return {
        candidate.candidate_id: Prediction(float(mean), math.sqrt(max(0.0, variance)), rates[candidate.candidate_id])
        for candidate, mean, variance in zip(eligible, means, variances)
    }


def choose_batch(predictions: dict[str, Prediction], objectives: list[ObjectiveWeights],
                 quota: int, optimism: float = 1.0) -> list[str]:
    """Take turns filling the quota for the balanced, speed and cost objectives."""
    if not predictions or not objectives or quota <= 0:
        return []
    # Normalise with medians so the uncertainty bonus cannot shift the objective weights.
    medians = {key: math.exp(p.log_runtime_mean) for key, p in predictions.items()}
    fastest = max(1e-15, min(medians.values()))
    cheapest = max(1e-15, min(t * predictions[key].cost_per_ms for key, t in medians.items()))
    rankings = []
    for objective in sorted(objectives, key=lambda obj: obj.name != "balanced"):
        scores = {}
        for key, p in predictions.items():
            lower = math.exp(p.log_runtime_mean - optimism * p.log_runtime_sd)
            scores[key] = lower * (objective.runtime_weight / fastest
                                   + objective.cost_weight * p.cost_per_ms / cheapest)
        rankings.append(sorted(scores, key=lambda key: (scores[key], key)))

    target_size = min(quota, len(predictions))
    chosen = {}
    while len(chosen) < target_size:
        for ranking in rankings:
            key = next(key for key in ranking if key not in chosen)
            chosen[key] = None
            if len(chosen) == target_size:
                break
    return list(chosen)
