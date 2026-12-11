from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class PlantConfig:
    steps: int = 288
    dt_hours: float = 0.25
    retention: float = 0.94
    stage_gain: float = 1.15
    max_stage: int = 3
    low_bound: float = 2.0
    high_bound: float = 8.0
    drift_rate: float = 0.008
    missing_prob: float = 0.08


def electricity_price(step: int) -> float:
    hour = (step * 0.25) % 24.0
    if 16.0 <= hour < 21.0:
        return 0.24
    if 7.0 <= hour < 16.0:
        return 0.13
    return 0.07


def disturbance(step: int) -> float:
    hour = (step * 0.25) % 24.0
    wave = 0.95 + 0.55 * math.sin((hour - 8.0) * math.pi / 12.0)
    spike = 0.7 if 11.0 <= hour < 13.0 else 0.0
    return wave + spike


def choose_stage_naive(observed: float, price: float, cfg: PlantConfig) -> int:
    if price >= 0.20:
        return 0
    if observed < cfg.low_bound + 0.8:
        return cfg.max_stage
    if observed < 5.0:
        return 1
    return 0


def choose_stage_constrained(
    observed: float,
    predicted_disturbance: float,
    price: float,
    prev_stage: int,
    cfg: PlantConfig,
) -> int:
    best_stage = prev_stage
    best_score = float("inf")
    for stage in range(cfg.max_stage + 1):
        next_level = (
            cfg.retention * observed
            + cfg.stage_gain * stage
            - predicted_disturbance
        )
        penalty = 0.0
        if next_level < cfg.low_bound:
            penalty += 120.0 * (cfg.low_bound - next_level)
        if next_level > cfg.high_bound:
            penalty += 120.0 * (next_level - cfg.high_bound)
        cost = price * stage * 10.0 * cfg.dt_hours
        switch_cost = 0.15 * abs(stage - prev_stage)
        score = penalty + cost + switch_cost
        if score < best_score:
            best_score = score
            best_stage = stage
    return best_stage


def generate_disturbance_series(cfg: PlantConfig, seed: int) -> list[float]:
    rng = random.Random(seed)
    return [max(0.1, disturbance(t) + rng.gauss(0.0, 0.12)) for t in range(cfg.steps)]


def fit_time_split_ar1(series: list[float], split_ratio: float = 0.6) -> tuple[float, float, float]:
    split = int(len(series) * split_ratio)
    train = series[:split]
    test = series[split:]

    xs = train[:-1]
    ys = train[1:]
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    denom = sum((x - mean_x) ** 2 for x in xs)
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / denom
    intercept = mean_y - slope * mean_x

    sq_errors = []
    for prev_val, actual in zip(test[:-1], test[1:]):
        pred = intercept + slope * prev_val
        sq_errors.append((actual - pred) ** 2)
    rmse = math.sqrt(sum(sq_errors) / len(sq_errors))
    return intercept, slope, rmse


def simulate(
    cfg: PlantConfig,
    disturbances: list[float],
    intercept: float,
    slope: float,
    policy: str,
    with_drift: bool,
    seed: int,
) -> dict[str, float]:
    rng = random.Random(seed)
    true_level = 5.0
    last_seen = true_level
    stage = 1
    total_cost = 0.0
    switches = 0
    violations = 0
    missing_count = 0

    for t in range(cfg.steps):
        drift = cfg.drift_rate * t if with_drift else 0.0
        raw_reading = true_level + drift + rng.gauss(0.0, 0.08)

        if rng.random() < cfg.missing_prob:
            missing_count += 1
            observed = last_seen
        else:
            observed = raw_reading
            last_seen = raw_reading

        price = electricity_price(t)
        prev_dist = disturbances[t - 1] if t > 0 else disturbances[0]
        pred_dist = max(0.1, intercept + slope * prev_dist)

        if policy == "naive":
            next_stage = choose_stage_naive(observed, price, cfg)
        else:
            next_stage = choose_stage_constrained(observed, pred_dist, price, stage, cfg)

        if next_stage != stage:
            switches += 1
        stage = next_stage

        true_level = (
            cfg.retention * true_level
            + cfg.stage_gain * stage
            - disturbances[t]
        )
        total_cost += price * stage * 10.0 * cfg.dt_hours
        if true_level < cfg.low_bound or true_level > cfg.high_bound:
            violations += 1

    return {
        "cost": total_cost,
        "switches": float(switches),
        "violations": float(violations),
        "missing": float(missing_count),
    }


def main() -> None:
    cfg = PlantConfig()
    disturbances = generate_disturbance_series(cfg, seed=7)
    intercept, slope, rmse = fit_time_split_ar1(disturbances)

    runs = [
        ("naive_clean", "naive", False),
        ("constrained_clean", "constrained", False),
        ("constrained_drift", "constrained", True),
    ]

    print(f"Time-split AR(1) disturbance RMSE: {rmse:.3f}")
    print(f"{'scenario':<20} {'cost($)':>8} {'switches':>10} {'violations':>12} {'missing':>9}")
    for name, policy, with_drift in runs:
        out = simulate(cfg, disturbances, intercept, slope, policy, with_drift, seed=19)
        print(
            f"{name:<20} {out['cost']:>8.2f} {int(out['switches']):>10d} "
            f"{int(out['violations']):>12d} {int(out['missing']):>9d}"
        )


if __name__ == "__main__":
    main()
