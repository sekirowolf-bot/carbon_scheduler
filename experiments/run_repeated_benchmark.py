"""
Repeated Paired-Seed Benchmark Runner.

Runs all 7 strategies (6 existing + Deadline-Aware Combined) across multiple
paired random seeds on identical workload realizations and carbon traces.
Saves per-seed raw outputs to experiments/results/repeated/seed_<seed>.json
and aggregated statistics + paired comparisons to experiments/results/summary.json.
"""

import argparse
import json
import os
import sys
import traceback
from typing import Dict, List

import numpy as np
from scipy import stats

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
    train_ppo_agent,
)

DEFAULT_SEEDS = [42, 123, 2026, 7, 99]

STRATEGIES = [
    "Carbon-Unaware Baseline",
    "Spatial Shifting",
    "Temporal Shifting",
    "Combined Heuristic",
    "Deadline-Aware Combined",
    "Joint Spatio-Temporal",
    "Joint + Local Preemption",
    "PPO RL Agent",
    "Combined + Migration",
]


def run_for_seed(seed: int, num_jobs: int = 200, sim_hours: int = 240, ppo_timesteps: int = 40000) -> Dict:
    total_trace_hours = sim_hours + SEQ_LENGTH + FORECAST_HORIZON
    rng = np.random.default_rng(seed)
    traces = {r: generate_carbon_trace(r, b, total_trace_hours, rng) for r, b in BASE_INTENSITIES.items()}

    forecasts = train_and_freeze_lstm_forecasts(traces, sim_hours, seed=seed, epochs=12)
    ppo_model = train_ppo_agent(traces, forecasts, seed=seed, total_timesteps=ppo_timesteps)
    jobs = generate_workload(num_jobs=num_jobs, arrival_span_hours=100, seed=seed, deadline_tightness="medium")

    results = []
    for strategy in STRATEGIES:
        try:
            res = simulate_strategy(strategy, jobs, traces, forecasts, ppo_model=ppo_model, sim_hours=sim_hours)
            res["status"] = "ok"
            results.append(res)
        except Exception as exc:
            results.append({
                "strategy": strategy,
                "status": "failed",
                "error": str(exc),
                "traceback": traceback.format_exc(),
            })

    return {
        "seed": seed,
        "config": {
            "num_jobs": num_jobs,
            "arrival_span_hours": 100,
            "sim_hours": sim_hours,
            "deadline_tightness": "medium",
            "ppo_timesteps": ppo_timesteps,
        },
        "results": results,
    }


def compute_summary(seed_runs: List[Dict]) -> Dict:
    by_strategy: Dict[str, List[Dict]] = {s: [] for s in STRATEGIES}
    for run in seed_runs:
        for r in run["results"]:
            if r.get("status") == "ok":
                by_strategy[r["strategy"]].append({"seed": run["seed"], **r})

    baseline_by_seed = {r["seed"]: r for r in by_strategy["Carbon-Unaware Baseline"]}

    summary_rows = []
    for strategy in STRATEGIES:
        rows = by_strategy[strategy]
        if not rows:
            continue

        carbons = np.array([r["total_carbon_kg"] for r in rows], dtype=float)
        pue_carbons = np.array([r.get("pue_adjusted_carbon_kg", r["total_carbon_kg"]) for r in rows], dtype=float)
        violations = np.array([r["violation_rate_pct"] for r in rows], dtype=float)
        throughputs = np.array([r["throughput_jobs_per_hr"] for r in rows], dtype=float)
        comp_mean = np.array([r["avg_completion_time_hr"] for r in rows], dtype=float)
        comp_p95 = np.array([r["p95_completion_time_hr"] for r in rows], dtype=float)
        costs = np.array([r["simulated_compute_cost_usd"] for r in rows], dtype=float)
        overheads = np.array([r["avg_sched_overhead_ms"] for r in rows], dtype=float)

        paired_reductions = []
        paired_diffs_kg = []
        for r in rows:
            b = baseline_by_seed.get(r["seed"])
            if b:
                red_pct = (1.0 - r["total_carbon_kg"] / b["total_carbon_kg"]) * 100.0
                paired_reductions.append(red_pct)
                paired_diffs_kg.append(b["total_carbon_kg"] - r["total_carbon_kg"])

        paired_stat = {}
        if strategy != "Carbon-Unaware Baseline" and len(paired_diffs_kg) >= 2:
            diffs = np.array(paired_diffs_kg, dtype=float)
            t_stat, p_val = stats.ttest_rel(
                [baseline_by_seed[r["seed"]]["total_carbon_kg"] for r in rows if r["seed"] in baseline_by_seed],
                carbons[: len(diffs)],
            )
            sd_diff = float(np.std(diffs, ddof=1))
            cohens_d = float(np.mean(diffs) / sd_diff) if sd_diff > 1e-9 else 0.0
            paired_stat = {
                "mean_paired_diff_kg": round(float(np.mean(diffs)), 3),
                "t_statistic": round(float(t_stat), 4),
                "p_value": round(float(p_val), 6),
                "cohens_d": round(cohens_d, 3),
            }

        summary_rows.append({
            "strategy": strategy,
            "n_seeds": len(rows),
            "carbon_kg_mean": round(float(np.mean(carbons)), 3),
            "carbon_kg_std": round(float(np.std(carbons, ddof=1)) if len(carbons) > 1 else 0.0, 3),
            "pue_carbon_kg_mean": round(float(np.mean(pue_carbons)), 3),
            "pue_carbon_kg_std": round(float(np.std(pue_carbons, ddof=1)) if len(pue_carbons) > 1 else 0.0, 3),
            "paired_carbon_reduction_pct_mean": round(float(np.mean(paired_reductions)) if paired_reductions else 0.0, 2),
            "paired_carbon_reduction_pct_std": round(float(np.std(paired_reductions, ddof=1)) if len(paired_reductions) > 1 else 0.0, 2),
            "violation_rate_pct_mean": round(float(np.mean(violations)), 2),
            "violation_rate_pct_std": round(float(np.std(violations, ddof=1)) if len(violations) > 1 else 0.0, 2),
            "throughput_mean": round(float(np.mean(throughputs)), 3),
            "throughput_std": round(float(np.std(throughputs, ddof=1)) if len(throughputs) > 1 else 0.0, 3),
            "completion_time_mean_hr": round(float(np.mean(comp_mean)), 3),
            "completion_time_p95_hr": round(float(np.mean(comp_p95)), 3),
            "simulated_compute_cost_usd_mean": round(float(np.mean(costs)), 2),
            "simulated_compute_cost_usd_std": round(float(np.std(costs, ddof=1)) if len(costs) > 1 else 0.0, 2),
            "sched_overhead_ms_mean": round(float(np.mean(overheads)), 3),
            "paired_vs_baseline": paired_stat,
        })

    return {
        "seeds": [r["seed"] for r in seed_runs],
        "strategies": summary_rows,
    }


def main():
    parser = argparse.ArgumentParser(description="Run repeated paired-seed carbon-scheduler benchmark.")
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--jobs", type=int, default=200)
    parser.add_argument("--ppo-timesteps", type=int, default=40000)
    args = parser.parse_args()

    results_dir = os.path.join(os.path.dirname(__file__), "results")
    repeated_dir = os.path.join(results_dir, "repeated")
    os.makedirs(repeated_dir, exist_ok=True)

    seed_runs = []
    for idx, seed in enumerate(args.seeds, 1):
        print(f"[{idx}/{len(args.seeds)}] Running paired benchmark for seed={seed}...")
        run_data = run_for_seed(seed=seed, num_jobs=args.jobs, ppo_timesteps=args.ppo_timesteps)
        seed_path = os.path.join(repeated_dir, f"seed_{seed}.json")
        with open(seed_path, "w") as f:
            json.dump(run_data, f, indent=2)
        seed_runs.append(run_data)
        for r in run_data["results"]:
            if r.get("status") == "ok":
                print(
                    f"    {r['strategy']:24s} | Carbon: {r['total_carbon_kg']:6.3f} kg | "
                    f"Viol: {r['violation_rate_pct']:5.1f}% | Cost: ${r['simulated_compute_cost_usd']:6.2f}"
                )
            else:
                print(f"    {r['strategy']:24s} | FAILED: {r.get('error')}")

    summary = compute_summary(seed_runs)
    summary_path = os.path.join(results_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved aggregated summary to {summary_path}")


if __name__ == "__main__":
    main()
