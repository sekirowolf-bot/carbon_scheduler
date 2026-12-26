"""
Stress-Test Matrix & Spatial-Weight Ablation Runner.

1. Stress-Test Matrix:
   - Workload sizes: 100, 500, 1000 jobs (arriving over 100h)
   - Deadline tightness: loose (1.75x), medium (1.00x), tight (0.50x)
   - Strategies: Deadline-Aware Combined, Spatial Shifting (plus Baseline for reduction %)
   - Seeds: 3 paired seeds [42, 123, 2026]

2. Spatial-Weight Ablation:
   - Carbon-heavy:  (0.8, 0.1, 0.1)
   - Existing:      (0.6, 0.2, 0.2)
   - More balanced: (0.4, 0.3, 0.3)
   - Evaluated on 200 jobs, medium deadlines, same 3 paired seeds [42, 123, 2026]
"""

import json
import os
import sys
from typing import Dict, List, Tuple

import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from experiments.sim_engine import (
    BASE_INTENSITIES,
    FORECAST_HORIZON,
    SEQ_LENGTH,
    generate_carbon_trace,
    generate_workload,
    simulate_strategy,
    train_and_freeze_lstm_forecasts,
)

SEEDS = [42, 123, 2026]
WORKLOAD_SIZES = [100, 500, 1000]
TIGHTNESS_LEVELS = ["loose", "medium", "tight"]
STRATEGIES = ["Carbon-Unaware Baseline", "Spatial Shifting", "Deadline-Aware Combined", "Joint Spatio-Temporal"]

WEIGHT_SETTINGS: Dict[str, Tuple[float, float, float]] = {
    "Carbon-heavy (0.8/0.1/0.1)": (0.8, 0.1, 0.1),
    "Existing (0.6/0.2/0.2)": (0.6, 0.2, 0.2),
    "Balanced (0.4/0.3/0.3)": (0.4, 0.3, 0.3),
}


def main():
    results_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(results_dir, exist_ok=True)

    # Pre-generate traces & LSTM forecasts per seed (use max sim_hours=600 so 1000 jobs fit cleanly)
    sim_hours = 600
    total_trace_hours = sim_hours + SEQ_LENGTH + FORECAST_HORIZON

    traces_by_seed = {}
    forecasts_by_seed = {}
    for seed in SEEDS:
        print(f"Preparing traces & frozen LSTM forecasts for seed={seed}...")
        rng = np.random.default_rng(seed)
        traces = {r: generate_carbon_trace(r, b, total_trace_hours, rng) for r, b in BASE_INTENSITIES.items()}
        forecasts = train_and_freeze_lstm_forecasts(traces, sim_hours, seed=seed, epochs=12)
        traces_by_seed[seed] = traces
        forecasts_by_seed[seed] = forecasts

    # 1. Stress-Test Matrix
    print("\n=== Running Stress-Test Matrix (100/500/1000 jobs x loose/medium/tight x 3 seeds) ===")
    stress_raw = []
    for n_jobs in WORKLOAD_SIZES:
        for tightness in TIGHTNESS_LEVELS:
            for seed in SEEDS:
                jobs = generate_workload(
                    num_jobs=n_jobs,
                    arrival_span_hours=100,
                    seed=seed,
                    deadline_tightness=tightness,
                )
                for strat in STRATEGIES:
                    res = simulate_strategy(
                        strat,
                        jobs,
                        traces_by_seed[seed],
                        forecasts_by_seed[seed],
                        sim_hours=sim_hours,
                    )
                    stress_raw.append({
                        "num_jobs": n_jobs,
                        "deadline_tightness": tightness,
                        "seed": seed,
                        **res,
                    })
            print(f"  Completed n_jobs={n_jobs}, tightness={tightness}")

    # Aggregate stress test
    stress_summary = []
    for n_jobs in WORKLOAD_SIZES:
        for tightness in TIGHTNESS_LEVELS:
            base_rows = {
                r["seed"]: r
                for r in stress_raw
                if r["num_jobs"] == n_jobs and r["deadline_tightness"] == tightness and r["strategy"] == "Carbon-Unaware Baseline"
            }
            for strat in ["Spatial Shifting", "Deadline-Aware Combined", "Joint Spatio-Temporal"]:
                rows = [
                    r for r in stress_raw
                    if r["num_jobs"] == n_jobs and r["deadline_tightness"] == tightness and r["strategy"] == strat
                ]
                reds = [(1.0 - r["total_carbon_kg"] / base_rows[r["seed"]]["total_carbon_kg"]) * 100.0 for r in rows]
                stress_summary.append({
                    "num_jobs": n_jobs,
                    "deadline_tightness": tightness,
                    "strategy": strat,
                    "carbon_kg_mean": round(float(np.mean([r["total_carbon_kg"] for r in rows])), 3),
                    "carbon_reduction_pct_mean": round(float(np.mean(reds)), 2),
                    "violation_rate_pct_mean": round(float(np.mean([r["violation_rate_pct"] for r in rows])), 2),
                    "violation_rate_pct_std": round(float(np.std([r["violation_rate_pct"] for r in rows], ddof=1)), 2),
                    "throughput_mean": round(float(np.mean([r["throughput_jobs_per_hr"] for r in rows])), 3),
                    "cost_usd_mean": round(float(np.mean([r["simulated_compute_cost_usd"] for r in rows])), 2),
                })

    with open(os.path.join(results_dir, "stress_test.json"), "w") as f:
        json.dump({"raw": stress_raw, "summary": stress_summary}, f, indent=2)

    # 2. Spatial-Weight Ablation
    print("\n=== Running Spatial-Weight Ablation (200 jobs, medium deadlines, 3 seeds) ===")
    ablation_raw = []
    ablation_summary = []
    for label, weights in WEIGHT_SETTINGS.items():
        for seed in SEEDS:
            jobs = generate_workload(num_jobs=200, arrival_span_hours=100, seed=seed, deadline_tightness="medium")
            for strat in ["Spatial Shifting", "Deadline-Aware Combined", "Joint Spatio-Temporal"]:
                res = simulate_strategy(
                    strat,
                    jobs,
                    traces_by_seed[seed],
                    forecasts_by_seed[seed],
                    sim_hours=sim_hours,
                    spatial_weights=weights,
                )
                ablation_raw.append({"weight_setting": label, "weights": list(weights), "seed": seed, **res})

        for strat in ["Spatial Shifting", "Deadline-Aware Combined"]:
            rows = [r for r in ablation_raw if r["weight_setting"] == label and r["strategy"] == strat]
            ablation_summary.append({
                "weight_setting": label,
                "strategy": strat,
                "carbon_kg_mean": round(float(np.mean([r["total_carbon_kg"] for r in rows])), 3),
                "carbon_kg_std": round(float(np.std([r["total_carbon_kg"] for r in rows], ddof=1)), 3),
                "violation_rate_pct_mean": round(float(np.mean([r["violation_rate_pct"] for r in rows])), 2),
                "cost_usd_mean": round(float(np.mean([r["simulated_compute_cost_usd"] for r in rows])), 2),
                "throughput_mean": round(float(np.mean([r["throughput_jobs_per_hr"] for r in rows])), 3),
            })

    with open(os.path.join(results_dir, "ablation_weights.json"), "w") as f:
        json.dump({"raw": ablation_raw, "summary": ablation_summary}, f, indent=2)

    # 3. Carbon-Weight Pareto Sweep (w_carbon from 0.0 to 1.0 in 0.2 steps)
    print("\n=== Running Carbon-Weight Pareto Sweep (w_carbon = 0.0..1.0, 3 seeds) ===")
    pareto_summary = []
    for wc in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        rem = round((1.0 - wc) / 2.0, 3)
        weights = (wc, rem, rem)
        for strat in ["Spatial Shifting", "Joint Spatio-Temporal"]:
            rows = []
            for seed in SEEDS:
                jobs = generate_workload(num_jobs=200, arrival_span_hours=100, seed=seed, deadline_tightness="medium")
                rows.append(simulate_strategy(strat, jobs, traces_by_seed[seed], forecasts_by_seed[seed], sim_hours=sim_hours, spatial_weights=weights))
            pareto_summary.append({
                "w_carbon": wc,
                "weights": list(weights),
                "strategy": strat,
                "carbon_kg_mean": round(float(np.mean([r["total_carbon_kg"] for r in rows])), 3),
                "violation_rate_pct_mean": round(float(np.mean([r["violation_rate_pct"] for r in rows])), 2),
                "cost_usd_mean": round(float(np.mean([r["simulated_compute_cost_usd"] for r in rows])), 2),
            })
    with open(os.path.join(results_dir, "pareto_sweep.json"), "w") as f:
        json.dump(pareto_summary, f, indent=2)

    print("Saved stress_test.json, ablation_weights.json, and pareto_sweep.json!")


if __name__ == "__main__":
    main()
