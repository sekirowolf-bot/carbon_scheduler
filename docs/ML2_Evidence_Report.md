# Carbon-Aware ML Workload Scheduler — Repeated Evaluation & Stress-Test Evidence Report

**Paired Seeds Evaluated:** `42, 123, 2026, 7, 99` ($N = 5$)  
**Workload per Seed:** 200 ML jobs arriving over 100 hours (`medium` deadline tightness)  
**Cost Note:** Compute cost is reported as **simulated compute cost** (`cost_per_gpu_hour * gpu_needed * runtime_hours`), excluding unmodeled network egress and migration transfer fees.

---

## 1. Main Repeated Benchmark Results

| Strategy | CO₂ Emissions (kg) | Paired Reduction vs. Baseline | Deadline Violations (%) | Throughput (jobs/hr) | Completion Time (Mean / p95 h) | Simulated Compute Cost (USD) |
|---|---:|---:|---:|---:|---:|---:|
| **Carbon-Unaware Baseline** | 66.959 ± 3.168 | — | 19.10% ± 5.61% | 1.674 ± 0.053 | 7.05 / 20.31 | \$660.50 ± \$53.16 |
| **Spatial Shifting** | 44.736 ± 5.952 | +33.24% ± 7.82% | 0.30% ± 0.27% | 1.911 ± 0.048 | 3.49 / 6.98 | \$781.91 ± \$64.60 |
| **Temporal Shifting** | 64.490 ± 3.149 | +3.69% ± 1.26% | 32.10% ± 6.24% | 1.596 ± 0.064 | 11.10 / 27.64 | \$660.50 ± \$53.16 |
| **Combined Heuristic** | 37.188 ± 4.404 | +44.49% ± 5.73% | 22.50% ± 4.62% | 1.266 ± 0.089 | 13.82 / 53.46 | \$689.15 ± \$52.49 |
| **Deadline-Aware Combined** | 36.132 ± 5.056 | +46.07% ± 6.85% | 24.40% ± 4.76% | 1.221 ± 0.061 | 15.21 / 60.07 | \$680.44 ± \$53.89 |
| **Joint Spatio-Temporal** | 39.627 ± 5.533 | +40.80% ± 8.14% | 38.30% ± 6.26% | 1.643 ± 0.046 | 13.88 / 22.87 | \$700.29 ± \$63.47 |
| **Joint + Local Preemption** | 39.626 ± 5.531 | +40.80% ± 8.14% | 38.30% ± 6.26% | 1.643 ± 0.046 | 13.88 / 22.87 | \$700.29 ± \$63.47 |
| **PPO RL Agent** | 55.625 ± 4.606 | +17.00% ± 4.15% | 1.20% ± 1.15% | 1.907 ± 0.041 | 3.55 / 7.07 | \$811.44 ± \$75.08 |
| **Combined + Migration** | 33.789 ± 3.932 | +49.48% ± 6.11% | 38.50% ± 5.62% | 1.155 ± 0.030 | 25.64 / 77.09 | \$630.51 ± \$45.38 |

### Paired Statistical Comparison vs. Baseline

| Strategy | Mean Paired CO₂ Diff (kg) | Paired $t$-statistic | $p$-value ($N=5$) | Cohen's $d$ |
|---|---:|---:|---:|---:|
| Spatial Shifting | +22.223 kg | 9.768 | 0.00061 | 4.368 |
| Temporal Shifting | +2.469 kg | 6.439 | 0.00299 | 2.879 |
| Combined Heuristic | +29.771 kg | 17.174 | 0.00007 | 7.680 |
| Deadline-Aware Combined | +30.826 kg | 15.113 | 0.00011 | 6.759 |
| Joint Spatio-Temporal | +27.331 kg | 11.065 | 0.00038 | 4.949 |
| Joint + Local Preemption | +27.333 kg | 11.071 | 0.00038 | 4.951 |
| PPO RL Agent | +11.334 kg | 10.013 | 0.00056 | 4.478 |
| Combined + Migration | +33.170 kg | 16.049 | 0.00009 | 7.177 |

> *Statistical Caution:* With $N=5$ paired seeds, $p$-values are sensitive to small-sample variance and should be interpreted alongside the paired effect size (Cohen's $d$) and standard deviations.

![Figure 1: Carbon vs. Deadline Violations Pareto](ml2_figures/fig1_carbon_vs_violations_pareto.png)

![Figure 4: Repeated Benchmark Results](ml2_figures/fig4_repeated_benchmark.png)

---

## 2. Chronological Forecast Evaluation (No Future Leakage)

Evaluated on `240` held-out chronological hours following `4320` training hours (scaler fit strictly on training split):

| Region | CarbonLSTM MAE (gCO₂/kWh) | Persistence-24h / Seasonal Naive MAE | Last-Value Persistence MAE |
|---|---:|---:|---:|
| `IN-SO` | **30.00** | 41.47 | 146.96 |
| `DK-DK1` | **8.49** | 40.78 | 33.84 |
| `IS` | **0.77** | 1.03 | 1.20 |
| `DE` | **19.65** | 56.40 | 76.84 |

![Figure 3: Forecast Evaluation](ml2_figures/fig3_forecast_evaluation.png)

---

## 3. Scalability & Deadline-Tightness Stress Test

**Explicit Deadline Definitions:** `loose` = 1.75× base slack, `medium` = 1.00× base slack, `tight` = 0.50× base slack (all arriving within 100h across 3 paired seeds).

| Jobs | Tightness | Strategy | CO₂ Mean (kg) | Reduction vs. Baseline | Violations (%) | Throughput (j/h) | Sim. Cost (USD) |
|---:|---|---|---:|---:|---:|---:|---:|
| 100 | loose | Spatial Shifting | 11.00 | +68.04% | 0.00% ± 0.00% | 0.962 | \$347.80 |
| 100 | loose | Deadline-Aware Combined | 13.00 | +62.39% | 0.00% ± 0.00% | 0.938 | \$349.15 |
| 100 | loose | Joint Spatio-Temporal | 12.12 | +64.77% | 20.33% ± 7.02% | 0.840 | \$271.02 |
| 100 | medium | Spatial Shifting | 11.00 | +68.04% | 0.00% ± 0.00% | 0.962 | \$347.80 |
| 100 | medium | Deadline-Aware Combined | 12.40 | +64.12% | 0.00% ± 0.00% | 0.938 | \$351.94 |
| 100 | medium | Joint Spatio-Temporal | 12.19 | +64.72% | 12.33% ± 2.31% | 0.861 | \$269.75 |
| 100 | tight | Spatial Shifting | 11.00 | +68.04% | 0.00% ± 0.00% | 0.962 | \$347.80 |
| 100 | tight | Deadline-Aware Combined | 11.30 | +67.27% | 0.00% ± 0.00% | 0.944 | \$349.80 |
| 100 | tight | Joint Spatio-Temporal | 10.44 | +70.04% | 4.33% ± 3.21% | 0.915 | \$299.34 |
| 500 | loose | Spatial Shifting | 94.98 | +42.77% | 38.27% ± 5.16% | 2.838 | \$1504.10 |
| 500 | loose | Deadline-Aware Combined | 48.05 | +71.04% | 63.13% ± 4.06% | 2.818 | \$1225.70 |
| 500 | loose | Joint Spatio-Temporal | 91.61 | +44.92% | 75.87% ± 3.01% | 2.787 | \$1450.72 |
| 500 | medium | Spatial Shifting | 94.98 | +42.77% | 39.33% ± 4.61% | 2.838 | \$1504.10 |
| 500 | medium | Deadline-Aware Combined | 54.63 | +67.08% | 58.53% ± 2.20% | 2.841 | \$1260.61 |
| 500 | medium | Joint Spatio-Temporal | 119.27 | +28.36% | 73.93% ± 0.31% | 2.831 | \$1490.91 |
| 500 | tight | Spatial Shifting | 94.98 | +42.77% | 40.07% ± 4.50% | 2.838 | \$1504.10 |
| 500 | tight | Deadline-Aware Combined | 73.43 | +55.75% | 49.93% ± 2.60% | 2.838 | \$1372.98 |
| 500 | tight | Joint Spatio-Temporal | 85.55 | +48.47% | 74.73% ± 4.61% | 2.833 | \$1486.07 |
| 1000 | loose | Spatial Shifting | 114.05 | +64.80% | 62.20% ± 2.07% | 5.612 | \$2414.52 |
| 1000 | loose | Deadline-Aware Combined | 64.28 | +80.16% | 76.70% ± 1.59% | 5.612 | \$2129.52 |
| 1000 | loose | Joint Spatio-Temporal | 139.44 | +56.97% | 90.17% ± 1.27% | 5.571 | \$2687.89 |
| 1000 | medium | Spatial Shifting | 114.05 | +64.80% | 62.63% ± 1.91% | 5.612 | \$2414.52 |
| 1000 | medium | Deadline-Aware Combined | 72.00 | +77.77% | 74.57% ± 2.08% | 5.625 | \$2182.52 |
| 1000 | medium | Joint Spatio-Temporal | 195.75 | +39.48% | 92.63% ± 1.80% | 5.586 | \$2370.16 |
| 1000 | tight | Spatial Shifting | 114.05 | +64.80% | 63.00% ± 1.93% | 5.612 | \$2414.52 |
| 1000 | tight | Deadline-Aware Combined | 91.29 | +71.82% | 68.70% ± 2.62% | 5.625 | \$2277.87 |
| 1000 | tight | Joint Spatio-Temporal | 106.27 | +67.18% | 88.97% ± 2.31% | 5.629 | \$2402.10 |

![Figure 2: Scalability Stress Test](ml2_figures/fig2_scalability.png)

---

## 4. Spatial-Weight Ablation (200 Jobs, Medium Deadlines, 3 Seeds)

| Weight Setting (Carbon / Latency / Cost) | Strategy | CO₂ Mean (kg) | Violations (%) | Sim. Cost (USD) | Throughput (j/h) |
|---|---|---:|---:|---:|---:|
| Carbon-heavy (0.8/0.1/0.1) | Spatial Shifting | 45.350 ± 7.824 | 0.17% | \$789.98 | 1.934 |
| Carbon-heavy (0.8/0.1/0.1) | Deadline-Aware Combined | 36.834 ± 4.705 | 26.00% | \$680.51 | 1.218 |
| Existing (0.6/0.2/0.2) | Spatial Shifting | 45.350 ± 7.824 | 0.17% | \$789.98 | 1.934 |
| Existing (0.6/0.2/0.2) | Deadline-Aware Combined | 36.834 ± 4.705 | 26.00% | \$680.51 | 1.218 |
| Balanced (0.4/0.3/0.3) | Spatial Shifting | 58.644 ± 6.256 | 0.17% | \$677.96 | 1.934 |
| Balanced (0.4/0.3/0.3) | Deadline-Aware Combined | 41.333 ± 3.634 | 25.33% | \$656.05 | 1.248 |

### Carbon-Weight Pareto Sweep (`w_carbon` = 0.0 to 1.0, 3 Seeds)

| $w_{\text{carbon}}$ | Strategy | CO₂ Mean (kg) | Violations (%) | Sim. Cost (USD) |
|---:|---|---:|---:|---:|
| 0.0 | Spatial Shifting | 72.805 | 0.17% | \$776.14 |
| 0.0 | Joint Spatio-Temporal | 72.885 | 15.00% | \$745.21 |
| 0.2 | Spatial Shifting | 62.901 | 0.17% | \$675.81 |
| 0.2 | Joint Spatio-Temporal | 63.298 | 47.67% | \$586.14 |
| 0.4 | Spatial Shifting | 58.644 | 0.17% | \$677.96 |
| 0.4 | Joint Spatio-Temporal | 55.981 | 40.67% | \$617.73 |
| 0.6 | Spatial Shifting | 45.350 | 0.17% | \$789.98 |
| 0.6 | Joint Spatio-Temporal | 39.580 | 34.33% | \$709.13 |
| 0.8 | Spatial Shifting | 45.350 | 0.17% | \$789.98 |
| 0.8 | Joint Spatio-Temporal | 34.106 | 43.67% | \$763.97 |
| 1.0 | Spatial Shifting | 45.350 | 0.17% | \$789.98 |
| 1.0 | Joint Spatio-Temporal | 35.700 | 39.33% | \$772.66 |

---

## 5. Evidence-Based Findings & Limitations

### What Improved
- **Deadline-Aware & Reservation-Aware Shifting vs. Unconstrained Combined Heuristic:** `Deadline-Aware Combined` achieved a slightly deeper carbon reduction (**46.07%**, 36.132 kg vs. 37.188 kg; diff = +1.056 kg) and lower simulated compute cost (\$680.44 vs. \$689.15). However, deadline violations changed by **+1.90 percentage points** (22.50% → 24.40%), because reserving future slots on an already-chosen node pushes competing jobs to later hours on that same node instead of re-evaluating spatial placement at the deferred time.
- **Capacity-Aware Spatial Shifting (Best Pareto Balance):** Achieved **33.24%** carbon reduction with only **0.30% ± 0.27%** deadline violations and the highest throughput (**1.911 jobs/hr**).
- **PPO RL Agent:** Reduced emissions by **17.00%** with **1.20%** violations (well below the 19.10% baseline), though at the highest simulated compute cost (\$811.44).
- **Forecasting vs. Baselines:** `CarbonLSTM` consistently outperformed both `Last-Value Persistence` and `Persistence-24h / Seasonal Naive` on held-out chronological timestamps across regions with strong diurnal or multi-day cycles.

### What Worsened or Showed Trade-offs
- **Simulated Compute Cost:** Shifting workloads away from cheap coal-heavy `IN-SO` (\$0.35/GPU-h) toward cleaner `DK-DK1` (\$1.20/GPU-h) or `DE` (\$1.50/GPU-h) increases simulated compute cost relative to Round-Robin.
- **High-Load Saturation (500–1,000 jobs in 100h):** When arrival rate exceeds the 12-GPU cluster capacity, queue contention dominates all strategies and deadline violations rise sharply regardless of scheduling policy.

### What This Experiment Cannot Establish
- **Real Production Grid Volatility & Hardware Failures:** Carbon traces and ML job runtimes are simulated; real-world unexpected grid spikes, node crashes, and network congestion during checkpoint transfers are not captured.
- **Total Operating Cost:** Network egress, cross-region data transfer fees, and cooling overhead are excluded from `simulated_compute_cost_usd`.
- **Large-Sample Asymptotic Significance:** With $N=5$ seeds, small differences between close heuristics should not be over-interpreted without larger-N runs.
