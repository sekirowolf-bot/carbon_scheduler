# Carbon-Aware ML Workload Scheduler — Project Progress (`progress_1`)

**Last Updated:** 2026-12-07  
**Repository:** `carbon-scheduler`

---

## 1. Project Overview

Built a distributed, carbon-aware Machine Learning workload scheduler that routes and schedules ML jobs across 4 geographically distributed edge nodes (`IN-SO`, `DK-DK1`, `IS`, `DE`) using real-time/forecasted grid carbon intensity, heuristic shifting strategies, and a PPO Reinforcement Learning agent.

---

## 2. Summary of Everything Done Till Now

### A. Configuration & Edge Node Definitions
- [x] **Regional carbon profiles** defined in [`configs/carbon_regions.yaml`](configs/carbon_regions.yaml) for 4 regions:
  - `IN-SO` (South India — Coal + Solar, ~620 gCO₂/kWh)
  - `DK-DK1` (Denmark West — Wind, ~120 gCO₂/kWh)
  - `IS` (Iceland — Geothermal, ~18 gCO₂/kWh)
  - `DE` (Germany — Mixed, ~350 gCO₂/kWh)
- [x] **Heterogeneous edge node specs** defined in [`configs/nodes.yaml`](configs/nodes.yaml) (GPU count, RAM, network latency, and hourly GPU cost).
- [x] **Edge node agent & sample ML workloads** implemented in [`edge-nodes/node_agent.py`](edge-nodes/node_agent.py) and [`edge-nodes/sample_ml_jobs/jobs.py`](edge-nodes/sample_ml_jobs/jobs.py) (`ResNet-50`, `DataPipeline`, `BERT-base`, `Whisper-small`, `YOLOv8`, `GPT-2`).

### B. Core Microservices (`services/`)
- [x] **Job API** ([`services/job-api/main.py`](services/job-api/main.py), [`models.py`](services/job-api/models.py), [`routes.py`](services/job-api/routes.py)): FastAPI REST service for submitting jobs, checking job status, and querying nodes/carbon stats.
- [x] **Scheduler Engine** (`services/scheduler/`):
  - [`main.py`](services/scheduler/main.py) — Core orchestration combining spatial and temporal shifting.
  - [`job_profiler.py`](services/scheduler/job_profiler.py) — Profiles job resource requirements, urgency, and slack.
  - [`carbon_aggregator.py`](services/scheduler/carbon_aggregator.py) — Aggregates carbon intensity data and forecasts.
  - [`spatial_shifter.py`](services/scheduler/spatial_shifter.py) — Filters healthy nodes with free GPU/RAM and ranks them by normalized carbon intensity (0.6), latency (0.2), and cost (0.2).
  - [`temporal_shifter.py`](services/scheduler/temporal_shifter.py) — Sliding-window search over 24-hour forecasts to defer flexible jobs when a ≥ 20% greener window exists before the deadline.
  - [`migration_manager.py`](services/scheduler/migration_manager.py) — Live checkpoint migration when current node carbon intensity exceeds an alternative node by > 40%.
  - [`models.py`](services/scheduler/models.py) — Shared scheduler data models.
- [x] **Node Monitor & Metrics** ([`services/node-monitor/main.py`](services/node-monitor/main.py), [`prometheus_exporter.py`](services/node-monitor/prometheus_exporter.py)): Tracks edge node health/utilization and exports Prometheus metrics.

### C. Machine Learning & Forecasting (`services/carbon-forecaster/` & `rl-scheduler/`)
- [x] **LSTM Carbon Forecaster** ([`services/carbon-forecaster/train.py`](services/carbon-forecaster/train.py), [`predict.py`](services/carbon-forecaster/predict.py)):
  - 2-layer PyTorch `CarbonLSTM` (`hidden_size=64`, 48h input sequence, 24h forecast horizon) trained on 180 days (4,320 hours) of regional data.
  - Measured 24h forecast MAE ([`experiments/results/lstm_mae.json`](experiments/results/lstm_mae.json)): `IN-SO`: 29.11, `DE`: 19.85, `DK-DK1`: 8.07, `IS`: 0.72 gCO₂/kWh.
- [x] **PPO Reinforcement Learning Scheduler** ([`rl-scheduler/environment.py`](rl-scheduler/environment.py), [`rl-scheduler/train_agent.py`](rl-scheduler/train_agent.py)):
  - Custom Gymnasium environment (`FairCarbonSchedulerEnv`) with a 21-D state space and 12 discrete actions (4 nodes × 3 delays: 0h, 3h, 6h).
  - Trained with `stable_baselines3` PPO for 40,000 timesteps; saved model at [`experiments/results/ppo_fair_scheduler.zip`](experiments/results/ppo_fair_scheduler.zip).

### D. Dashboard, Monitoring & Deployment
- [x] **Web Dashboard** ([`dashboard/web/index.html`](dashboard/web/index.html), [`app.js`](dashboard/web/app.js), [`style.css`](dashboard/web/style.css)): Single-page UI for job submission, node status, and carbon intensity monitoring.
- [x] **Prometheus & Grafana** ([`prometheus.yml`](prometheus.yml), [`prometheus-demo.yml`](prometheus-demo.yml), [`dashboard/grafana/provisioning/`](dashboard/grafana/provisioning/)): Pre-provisioned Prometheus datasource and Grafana dashboard (`carbon_scheduler.json`).
- [x] **Docker & Local Runners**:
  - [`Dockerfile`](Dockerfile), [`edge-nodes/Dockerfile`](edge-nodes/Dockerfile), [`docker-compose.yml`](docker-compose.yml), and [`docker-compose.demo.yml`](docker-compose.demo.yml).
  - Local execution scripts: [`run_local.py`](run_local.py), [`run_server.py`](run_server.py), [`start_demo.ps1`](start_demo.ps1), and bundled [`redis-local/`](redis-local/).

### E. Benchmarking & Experimental Evaluation (`experiments/`)
- [x] **Controlled 200-Job Benchmark** ([`experiments/benchmark_ml2.py`](experiments/benchmark_ml2.py)): Evaluated 6 strategies under identical 240-hour carbon traces and finite GPU/RAM contention (`SEED = 42`). Raw results saved in [`experiments/results/benchmark_results.json`](experiments/results/benchmark_results.json):

| Strategy | Carbon Emissions (kg CO₂) | Carbon Saved vs. Baseline | Deadline Violations | Throughput (jobs/hr) | Avg Completion (h) |
|---|---:|---:|---:|---:|---:|
| **Carbon-Unaware Baseline** | 68.247 | — | 43 (21.5%) | 1.670 | 8.354 |
| **Spatial Shifting** | 50.989 | -25.3% | **1 (0.5%)** | **1.956** | **3.608** |
| **Temporal Shifting** | 65.057 | -4.7% | 72 (36.0%) | 1.664 | 12.572 |
| **Combined Heuristic** | 44.895 | -34.2% | 46 (23.0%) | 1.307 | 12.732 |
| **PPO RL Agent** | 55.984 | -18.0% | 34 (17.0%) | 1.886 | 5.524 |
| **Combined + Migration** | **34.233** | **-49.8%** | 85 (42.5%) | 1.161 | 29.072 |

- [x] **Visualization & Chart Generation**:
  - [`docs/generate_evaluation_graphs.py`](docs/generate_evaluation_graphs.py) → 5 charts in `docs/figures/`.
  - [`experiments/generate_extra_charts.py`](experiments/generate_extra_charts.py) → 7 charts in `docs/ml2_figures/`.

### F. Documentation & Reports (`docs/`)
- [x] [`README.md`](README.md) — Project overview, architecture diagram, tech stack, and quick-start guide.
- [x] [`docs/architecture.md`](docs/architecture.md) — Component breakdown, data flow, and API reference.
- [x] [`docs/ML2_Assignment_Report.md`](docs/ML2_Assignment_Report.md) & [`docs/ML2_Assignment_Report.docx`](docs/ML2_Assignment_Report.docx) (generated via [`experiments/generate_ml2_docx.py`](experiments/generate_ml2_docx.py)) — Full ML-II experimental evaluation report.
- [x] [`docs/Project_Implementation.docx`](docs/Project_Implementation.docx) & [`docs/Project_Implementation_Report_with_Graphs.docx`](docs/Project_Implementation_Report_with_Graphs.docx) (via [`docs/create_doc.py`](docs/create_doc.py)).

---

## 3. Pending / Housekeeping Items
- [ ] **Git History**: Repository is initialized (`master` branch) but has no commits yet.
- [ ] **Legacy Results Template**: [`docs/results.md`](docs/results.md) still contains `TBD` placeholders (actual results are recorded in `docs/ML2_Assignment_Report.md` and `experiments/results/benchmark_results.json`).
- [ ] **Future Improvements Noted in Report**: Congestion-aware temporal windows (accounting for already-deferred jobs) and extended PPO training (> 200k timesteps).
