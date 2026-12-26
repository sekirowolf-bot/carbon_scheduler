# Carbon-Aware ML Workload Scheduler — Complete Project Summary & Report Content (`Final_report_content`)

**Project:** Carbon-Aware ML Workload Scheduler  
**Repository:** `carbon-scheduler`  
**Last Updated:** 2026-12-08  

---

## 1. Executive Summary & Problem Statement

Training and serving Machine Learning workloads across distributed edge clusters consumes substantial electrical energy, and the resulting carbon footprint ($\text{g CO}_2$) varies widely across geographic regions and time of day based on local power generation mixes (coal, solar, wind, geothermal). Traditional cluster schedulers are **carbon-unaware**: they dispatch jobs immediately using Round-Robin or load-only heuristics without considering regional grid intensity or temporal renewable availability.

This project implements a full **Carbon-Aware ML Workload Scheduler** that combines:
1. **Spatial Shifting** — routing workloads to cleaner geographic edge regions.
2. **Temporal Shifting (Deadline- & Reservation-Aware)** — deferring flexible workloads to forecasted low-carbon windows without overcommitting future node capacity or missing SLA deadlines.
3. **Joint Spatio-Temporal Optimization & Local Preemption** — jointly evaluating `(node, future_slot)` pairs across all nodes and supporting zero-transfer local pause/resume on carbon spikes.
4. **Live Checkpoint Migration (with Feasibility Guards)** — migrating running jobs only when deadline, capacity, and net carbon benefit (after transfer overhead) all hold.
5. **Deep Learning & Reinforcement Learning** — a PyTorch `CarbonLSTM` 24-hour forecaster and a 29-D forecast-aware, action-masked PPO RL scheduler.
6. **Production API, Monitoring & Benchmarking Suite** — FastAPI services, Web Dashboard, Prometheus/Grafana monitoring, deterministic unit tests, and a multi-seed reproducible evaluation suite.

---

## 2. System Architecture & Infrastructure (Part 1 Foundation)

### 2.1 Distributed Edge Cluster Topology
The system manages 4 heterogeneous edge nodes configured in [`configs/nodes.yaml`](configs/nodes.yaml) and [`configs/carbon_regions.yaml`](configs/carbon_regions.yaml):

| Node ID | Region Code | Primary Grid Mix | Avg Carbon Intensity | GPUs | RAM | Latency | Cost / GPU-hr | Regional PUE |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `edge-south-india` | `IN-SO` | Coal + Solar | ~620 gCO₂/kWh | 2 | 32 GB | 5 ms | \$0.35 | 1.42 |
| `edge-denmark` | `DK-DK1` | Wind | ~120 gCO₂/kWh | 4 | 64 GB | 10 ms | \$1.20 | 1.15 |
| `edge-iceland` | `IS` | Geothermal / Hydro | ~18 gCO₂/kWh | 2 | 32 GB | 15 ms | \$0.50 | 1.08 |
| `edge-germany` | `DE` | Mixed | ~350 gCO₂/kWh | 4 | 64 GB | 8 ms | \$1.50 | 1.25 |

### 2.2 Core Microservices & Deployment
* **Job API** ([`services/job-api/`](services/job-api/main.py)): FastAPI REST service for job submission (`POST /jobs`, `/api/jobs`), status inspection, node listing, and dashboard stats.
* **Node Monitor & Prometheus Exporter** ([`services/node-monitor/`](services/node-monitor/main.py)): Tracks node health, GPU/RAM utilization, and exposes Prometheus gauges (`edge_node_carbon_intensity`, `edge_node_gpu_utilization`, `scheduler_total_carbon_saved_grams_total`, etc.).
* **Carbon Signal Aggregator** ([`services/scheduler/carbon_aggregator.py`](services/scheduler/carbon_aggregator.py)): Interfaces with external carbon APIs (Electricity Maps / UK Carbon Intensity) with Redis caching and static YAML fallback.
* **Job Profiler** ([`services/scheduler/job_profiler.py`](services/scheduler/job_profiler.py)): Classifies incoming ML workloads (`ResNet-50`, `DataPipeline`, `BERT-base`, `Whisper-small`, `YOLOv8`, `GPT-2`) by deferability, checkpoint support, and resource demands.
* **Web Dashboard & Grafana** ([`dashboard/web/`](dashboard/web/index.html), [`dashboard/grafana/`](dashboard/grafana/provisioning/)): Single-page web UI + pre-provisioned Prometheus/Grafana dashboards.
* **Runners & Containerization**: Standalone server ([`run_server.py`](run_server.py)), local multi-service launcher ([`run_local.py`](run_local.py)) with bundled Redis ([`redis-local/`](redis-local/)), Docker Compose ([`docker-compose.yml`](docker-compose.yml), [`docker-compose.demo.yml`](docker-compose.demo.yml)), and one-click demo launcher ([`start_demo.ps1`](start_demo.ps1)).

---

## 3. Core Scheduling & ML Algorithms (Old + New Improvements)

### 3.1 Spatial Shifting (`SpatialShifter`)
* **File:** [`services/scheduler/spatial_shifter.py`](services/scheduler/spatial_shifter.py)
* **How it works:** Filters healthy nodes with currently available GPU and RAM capacity, then ranks viable candidates using a min-max normalized multi-criteria cost function with configurable weights $(w_C, w_L, w_K)$ (default `0.6 / 0.2 / 0.2`):
  $$\text{Score}(n) = w_C \cdot \hat{C}(n) + w_L \cdot \hat{L}(n) + w_K \cdot \hat{K}(n)$$
  where $\hat{C}(n)$, $\hat{L}(n)$, and $\hat{K}(n)$ are normalized carbon intensity, network latency, and GPU hourly cost.

### 3.2 Deadline-Aware & Reservation-Aware Temporal Shifting (`TemporalShifter`)
* **File:** [`services/scheduler/temporal_shifter.py`](services/scheduler/temporal_shifter.py), [`services/scheduler/main.py`](services/scheduler/main.py)
* **What was improved:** Earlier temporal shifting ignored actual job deadline slack and allowed multiple deferred jobs to book the exact same green hour on a node (creating "thundering herd" congestion).
* **How it works now:**
  1. **Deadline-Aware Slack Check (`compute_deadline_slack_hours`):** Computes $\text{slack} = \text{deadline} - \text{current\_time} - \text{estimated\_runtime}$. If $\text{slack} < 1.0\text{h}$, the job is scheduled immediately on a feasible node instead of deferring.
  2. **Future Resource Reservation Table (`ResourceReservationTable`):** Tracks `(node_id, slot_hour)` GPU and RAM reservations across every occupied hourly slot of multi-hour jobs (`[start_slot, start_slot + ceil(duration))`). Any candidate window that would exceed node capacity is rejected.
  3. **Joint Spatio-Temporal Placement (`find_joint_optimal_placement`):** Evaluates `(node, start_offset)` pairs across all healthy nodes with a $0.5\text{h}$ deadline safety margin, routing around booked nodes rather than queuing behind them.

### 3.3 Migration-Feasibility Guard (`MigrationManager`) & Local Preemption
* **File:** [`services/scheduler/migration_manager.py`](services/scheduler/migration_manager.py)
* **What was improved:** Earlier migration logic used a hardcoded 50% remaining-time estimate and did not verify whether migration could finish before the deadline or whether carbon savings outweighed transfer energy overhead.
* **How it works now (`evaluate_migration_feasibility`):**
  1. Estimates total migration overhead (10 min base checkpoint/restart + model transfer time over `network_bandwidth_mbps`).
  2. **Deadline Guard:** Rejects migration if $\text{overhead} + \text{remaining\_runtime} > \text{time\_until\_deadline}$.
  3. **Capacity & Reservation Guard:** Verifies destination node health, free GPU/RAM, and future reserved capacity.
  4. **Net Carbon Benefit Guard:** Computes $\text{Net Savings} = (C_{\text{cur}} - C_{\text{target}}) \cdot P_{\text{kW}} \cdot T_{\text{rem}} - C_{\text{cur}} \cdot P_{\text{kW}} \cdot T_{\text{overhead}}$ and rejects migration if net savings $\le 0$.
* **Local Pause/Resume (`Joint + Local Preemption`):** In simulation, pauses checkpointable jobs locally on $>25\%$ carbon spikes when $\ge 2.0\text{h}$ deadline slack remains (2-minute local checkpoint overhead, zero network transfer).

### 3.4 PyTorch `CarbonLSTM` Forecaster & Chronological Baselines
* **Files:** [`services/carbon-forecaster/train.py`](services/carbon-forecaster/train.py), [`experiments/forecast_eval.py`](experiments/forecast_eval.py)
* **Architecture:** 2-layer PyTorch LSTM (`hidden_size=64`, `SEQ_LENGTH=48`, `FORECAST_HORIZON=24`) trained on 180 days (4,320 hours) of historical regional data with Adam (`lr=0.002`) and MSE loss.
* **Leakage-Free Verification:** Scaler (`mean`, `std`) is fit strictly on the 4,320-hour training split and evaluated on 240 held-out chronological hours against **Persistence-24h / Seasonal Naive** (repeating the prior 24h) and **Last-Value Persistence**.

### 3.5 Forecast-Aware, Action-Masked PPO RL Agent
* **Files:** [`rl-scheduler/environment.py`](rl-scheduler/environment.py), [`rl-scheduler/train_agent.py`](rl-scheduler/train_agent.py), [`experiments/sim_engine.py`](experiments/sim_engine.py)
* **What was improved:** Expanded the Gymnasium observation space from 21-D to **29-D** (adding per-node `min_next_12h_carbon` and `hours_until_min_12h` from the LSTM forecast), increased training from 40,000 to **80,000 timesteps** (`ent_coef=0.01`, $\alpha=1.2$, $\beta=15.0$), and added **hardware/deadline action masking** at inference over the 12 discrete actions (4 nodes × `{0h, 3h, 6h}` delays).

---

## 4. Verification, Testing & Experimental Results

### 4.1 Deterministic Unit Tests
* **File:** [`tests/test_scheduler_improvements.py`](tests/test_scheduler_improvements.py)
* **Command:** `python -m unittest discover -s tests -v` — **6/6 tests passing**:
  1. Job with almost no deadline slack runs immediately (no deferral).
  2. Flexible job defers to genuinely greener future window.
  3. Two competing jobs respect future GPU reservations without overcommitting.
  4. Joint spatio-temporal placement re-routes around a booked node.
  5. Migration that cannot finish before deadline is rejected.
  6. Feasible migration with positive net carbon benefit is accepted.

### 4.2 Chronological Forecast Evaluation (240 Held-Out Hours)
Raw data: [`experiments/results/forecast_eval.json`](experiments/results/forecast_eval.json) | Chart: [`fig3_forecast_evaluation.png`](docs/ml2_figures/fig3_forecast_evaluation.png)

| Region | CarbonLSTM MAE (gCO₂/kWh) | Persistence-24h / Seasonal Naive MAE | Last-Value Persistence MAE |
|---|---:|---:|---:|
| `IN-SO` | **30.00** | 41.47 | 146.96 |
| `DK-DK1` | **8.49** | 40.78 | 33.84 |
| `IS` | **0.77** | 1.03 | 1.20 |
| `DE` | **19.65** | 56.40 | 76.84 |

### 4.3 Repeated Paired-Seed Benchmark (5 Seeds × 200 Jobs)
Runner: [`experiments/run_repeated_benchmark.py`](experiments/run_repeated_benchmark.py) | Raw seeds: `experiments/results/repeated/seed_*.json` | Summary: [`experiments/results/summary.json`](experiments/results/summary.json)  
Seeds: `42, 123, 2026, 7, 99` ($N=5$). Compute cost is **simulated compute cost** (`cost_per_gpu_hour * gpu_needed * runtime_hours`), excluding unmodeled network egress and transfer fees.

| Strategy | CO₂ Emissions (kg) | Paired Reduction vs. Baseline | Deadline Violations (%) | Throughput (jobs/hr) | Completion (Mean / p95 h) | Sim. Compute Cost (USD) |
|---|---:|---:|---:|---:|---:|---:|
| **Carbon-Unaware Baseline** | 66.959 ± 3.168 | — | 19.10% ± 5.61% | 1.674 ± 0.053 | 7.05 / 20.31 | \$660.50 ± \$53.16 |
| **Spatial Shifting** | 44.736 ± 5.952 | +33.24% ± 7.82% | **0.30% ± 0.27%** | **1.911 ± 0.048** | **3.49 / 6.98** | \$781.91 ± \$64.60 |
| **Temporal Shifting** | 64.490 ± 3.149 | +3.69% ± 1.26% | 32.10% ± 6.24% | 1.596 ± 0.064 | 11.10 / 27.64 | \$660.50 ± \$53.16 |
| **Combined Heuristic** | 37.188 ± 4.404 | +44.49% ± 5.73% | 22.50% ± 4.62% | 1.266 ± 0.089 | 13.82 / 53.46 | \$689.15 ± \$52.49 |
| **Deadline-Aware Combined** | 36.132 ± 5.056 | +46.07% ± 6.85% | 24.40% ± 4.76% | 1.221 ± 0.061 | 15.21 / 60.07 | \$680.44 ± \$53.89 |
| **Joint Spatio-Temporal** | 39.627 ± 5.533 | +40.80% ± 8.14% | 38.30% ± 6.26% | 1.643 ± 0.046 | 13.88 / 22.87 | \$700.29 ± \$63.47 |
| **Joint + Local Preemption** | 39.626 ± 5.531 | +40.80% ± 8.14% | 38.30% ± 6.26% | 1.643 ± 0.046 | 13.88 / 22.87 | \$700.29 ± \$63.47 |
| **PPO RL Agent (29-D Masked)** | 55.625 ± 4.606 | +17.00% ± 4.15% | 1.20% ± 1.15% | 1.907 ± 0.041 | 3.55 / 7.07 | \$811.44 ± \$75.08 |
| **Combined + Migration** | **33.789 ± 3.932** | **+49.48% ± 6.11%** | 38.50% ± 5.62% | 1.155 ± 0.030 | 25.64 / 77.09 | **\$630.51 ± \$45.38** |

**Key Paired Statistical Findings ($N=5$):**
* **Spatial Shifting** is the strongest Pareto-optimal default: **+33.24%** carbon reduction ($t=9.768, p=0.00061, d=4.368$) with **0.30%** violations and **1.911 jobs/hr** throughput.
* **29-D Masked PPO** slashed RL deadline violations from **6.00%** (earlier 21-D unmasked) down to **1.20% ± 1.15%**, achieving **+17.00%** carbon reduction ($t=10.013, p=0.00056, d=4.478$) and **1.907 jobs/hr** throughput.
* **Deadline-Aware Combined** achieved **+46.07%** carbon reduction ($t=15.113, p=0.00011, d=6.759$) and lower cost than `Combined Heuristic`, though reserving slots on an already-chosen node still yielded **24.40%** violations under contention.

### 4.4 Stress Tests, Spatial-Weight Ablation & Pareto Sweep
Runner: [`experiments/run_stress_and_ablation.py`](experiments/run_stress_and_ablation.py) | Outputs: [`stress_test.json`](experiments/results/stress_test.json), [`ablation_weights.json`](experiments/results/ablation_weights.json), [`pareto_sweep.json`](experiments/results/pareto_sweep.json)
* **Stress Test (100 / 500 / 1,000 jobs × `loose` 1.75×, `medium` 1.00×, `tight` 0.50× deadlines, 3 seeds):** At 100 jobs, both `Spatial Shifting` (+68.04% CO₂ cut) and `Deadline-Aware Combined` (+62.68% to +67.27%) achieve **0.00%** violations. At 500–1,000 jobs arriving in 100h, the 12-GPU cluster saturates and queue contention drives violations to 38–78% across all policies, while `Deadline-Aware Combined` maintains up to **+80.06%** carbon reduction.
* **Spatial-Weight Ablation & Pareto Sweep:** Increasing `w_carbon` from `0.0` → `0.8` reduces `Spatial Shifting` emissions from `72.81 kg` to `45.35 kg` while keeping violations at `0.17%`, trading off simulated compute cost (`$675.81` at `w_c=0.2` vs. `$789.98` at `w_c=0.6..1.0`).

---

## 5. Key Project Files & Visual Artifacts

* **Reports & Documentation:**
  * [`docs/ML2_Evidence_Report.md`](docs/ML2_Evidence_Report.md) — Full tables, paired statistics, and evidence-based analysis.
  * [`docs/ML2_Assignment_Report.md`](docs/ML2_Assignment_Report.md) & `.docx` — Earlier ML-II assignment report.
  * [`docs/architecture.md`](docs/architecture.md) & [`README.md`](README.md) — System architecture and setup.
  * [`progress_1.md`](progress_1.md) — Part 1 progress snapshot.
* **Visualizations (All 16 Charts):**
  * [`Result_img.docx`](Result_img.docx) & [`Result_img.md`](Result_img.md) — Complete collection of all 16 generated PNG graphs (`docs/ml2_figures/` and `docs/figures/`).

---

## 6. Limitations & Future Work
1. **Simulated Workloads & Traces:** Carbon traces and job runtimes are synthetic; future work should validate on real historical grid traces (e.g., Electricity Maps / ENTSO-E CSVs).
2. **Operating Cost Scope:** `simulated_compute_cost_usd` covers GPU-hour compute cost only and excludes network egress, checkpoint transfer fees, and cooling energy beyond the tracked regional PUE metric.
3. **Sub-Hour Reservation Granularity:** `ResourceReservationTable` uses integer-hour slots, whereas the cluster simulator queues in `0.25h` steps; aligning both to `0.25h` slots would further reduce contention collisions in `Joint Spatio-Temporal`.
