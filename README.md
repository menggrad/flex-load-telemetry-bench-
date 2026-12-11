# flex-load-telemetry-bench

Synthetic benchmark for a flexible thermal or storage load with discrete staging, lag, missing samples, and slow positive sensor drift.

All data is synthetic. No plant or employer records are used.

## Run

```bash
python3 benchmark.py
```

Requires Python 3.10+ (standard library only).

## What it tests

- 72 hours at 15-minute intervals (`288` steps) with bounds `[2.0, 8.0]`.
- Time-split AR(1) disturbance baseline (first 60% train, last 40% test).
- Forward-fill handling for dropped samples.
- Naive price-driven staging vs. one-step constrained staging.
- Same constrained policy under `+0.008`/step sensor drift.

## Failure mode

Positive drift makes storage look fuller than it is. The constrained policy backs off staging, keeps energy cost low, and violates the true lower bound anyway.

## Limits

- Scalar state, not coupled thermal zones or hydraulics.
- One-step lookahead, not multi-step MPC.
- Forward-fill only; no drift estimator or operator override model yet.
