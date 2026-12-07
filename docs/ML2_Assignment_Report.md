# Performance Evaluation of Machine Learning and Optimization Algorithms for Carbon-Aware Workload Scheduling in Distributed Edge Computing

**Course:** Practical-Based Learning — ML-II  
**Project:** Carbon-Aware ML Workload Scheduler  
**Repository:** `carbon-scheduler`  

---

## 1. Problem Statement

Training and serving machine learning workloads across distributed edge clusters consumes substantial electrical energy, and the resulting carbon footprint ($\text{g CO}_2$) varies significantly across geographic regions and time of day depending on the local power grid mix (e.g., coal-heavy grids vs. wind, solar, or geothermal grids). Traditional cluster schedulers are **carbon-unaware**: they route jobs using round-robin or load-only heuristics, ignoring both regional carbon intensity differences and temporal fluctuations in renewable energy availability.

At the same time, aggressive carbon optimization cannot come at the expense of Service Level Agreements (SLAs). Delaying workloads too long or overloading a single low-carbon region with limited GPU capacity can cause severe queuing delays and deadline violations. Therefore, the core problem addressed in this study is:

> **How do different optimization heuristics and reinforcement learning policies compare in balancing total carbon emissions, SLA deadline compliance, job throughput, completion time, and scheduling overhead under identical, resource-constrained distributed edge conditions?**

---

## 2. Algorithms and Models Evaluated

To isolate the impact of the scheduling decision logic, the **PyTorch `CarbonLSTM` forecaster** (`services/carbon-forecaster/train.py`) is kept **fixed** across all experiments, supplying identical 24-hour regional carbon intensity predictions. Six scheduling strategies are evaluated:

### 2.1 Carbon-Unaware Baseline (Round-Robin)
* **Mechanism:** Iterates cyclically across hardware-compatible edge nodes (`IN-SO`, `DK-DK1`, `IS`, `DE`) and dispatches every incoming job immediately ($t_{\text{defer}} = 0$) without inspecting grid carbon intensity or current queue depth.
* **Purpose:** Serves as the reference baseline representing standard carbon-blind cluster scheduling.

### 2.2 Spatial Shifting (`SpatialShifter`)
* **Source:** [`services/scheduler/spatial_shifter.py`](file:///C:/Users/samar/Desktop/MJRPRJCT/carbon-scheduler/services/scheduler/spatial_shifter.py)
* **Mechanism:** Filters nodes by health and currently available GPU/memory capacity, then ranks viable candidates using a min-max normalized multi-criteria cost function:
  $$\text{Score}(n) = 0.6 \cdot \hat{C}(n) + 0.2 \cdot \hat{L}(n) + 0.2 \cdot \hat{K}(n)$$
  where $\hat{C}(n)$, $\hat{L}(n)$, and $\hat{K}(n)$ are normalized carbon intensity, network latency, and GPU hourly cost, respectively. The job is dispatched immediately to the node with the lowest score.

### 2.3 Temporal Shifting (`TemporalShifter`)
* **Source:** [`services/scheduler/temporal_shifter.py`](file:///C:/Users/samar/Desktop/MJRPRJCT/carbon-scheduler/services/scheduler/temporal_shifter.py), [`services/scheduler/carbon_aggregator.py`](file:///C:/Users/samar/Desktop/MJRPRJCT/carbon-scheduler/services/scheduler/carbon_aggregator.py)
* **Mechanism:** Selects a node via Round-Robin (carbon-unaware placement) and applies a sliding-window search (`find_greenest_window`) over the fixed 24-hour `CarbonLSTM` forecast within the job's slack window $[0, T_{\text{deadline}} - T_{\text{duration}}]$. If the greenest future window reduces projected carbon intensity by $\ge 20\%$ compared to immediate execution, the job is deferred to that window.

### 2.4 Combined Spatial + Temporal Heuristic
* **Source:** [`services/scheduler/main.py`](file:///C:/Users/samar/Desktop/MJRPRJCT/carbon-scheduler/services/scheduler/main.py)
* **Mechanism:** Applies `SpatialShifter` first to select the cleanest available node, followed by `TemporalShifter` on that node's 24-hour `CarbonLSTM` forecast to defer execution if a $\ge 20\%$ greener window exists before the deadline.

### 2.5 PPO Reinforcement Learning Agent
* **Source:** [`rl-scheduler/train_agent.py`](file:///C:/Users/samar/Desktop/MJRPRJCT/carbon-scheduler/rl-scheduler/train_agent.py), [`rl-scheduler/environment.py`](file:///C:/Users/samar/Desktop/MJRPRJCT/carbon-scheduler/rl-scheduler/environment.py)
* **Mechanism:** A Proximal Policy Optimization (PPO) agent (`stable_baselines3`, `MlpPolicy`) trained in a custom Gymnasium environment (`FairCarbonSchedulerEnv`) for 40,000 timesteps ($\text{lr}=3\times 10^{-4}$, `n_steps=2048`, `batch_size=64`, `n_epochs=10`, $\gamma=0.99$).
  * **State Space (21-D):** 4 nodes $\times$ [normalized carbon intensity, GPU availability, CPU availability, memory availability] (16-D) + job features [deferability, normalized duration, normalized deadline, GPU needed] (4-D) + time of day (1-D).
  * **Action Space (Discrete 12):** 4 target nodes $\times$ 3 dispatch delays $\{0\text{h}, 3\text{h}, 6\text{h}\}$.
  * **Reward Function:**
    $$R = \gamma_{\text{tp}} \cdot 1.0 - \alpha \cdot \frac{\text{CarbonEmitted}}{1500} - \beta \cdot \mathbb{I}_{\text{DeadlineViolated}} - \delta \cdot (\text{Defer} + \text{QueueWait})$$
    with $\alpha = 1.0, \beta = 10.0, \gamma_{\text{tp}} = 0.5, \delta = 0.05$.

### 2.6 Combined + Live Migration (Optional Experiment)
* **Source:** [`services/scheduler/migration_manager.py`](file:///C:/Users/samar/Desktop/MJRPRJCT/carbon-scheduler/services/scheduler/migration_manager.py)
* **Mechanism:** Extends the Combined Heuristic with mid-execution checkpoint migration. If a running checkpoint-capable job encounters a node whose current carbon intensity is $>40\%$ higher than an available alternative node, it pauses, transfers its checkpoint (incurring a base 10-minute + bandwidth-dependent transfer overhead), and resumes on the greener node.

---

## 3. Experimental Methodology & Fairness Controls

All experiments were executed in a controlled, reproducible discrete-time cluster simulator ([`experiments/benchmark_ml2.py`](file:///C:/Users/samar/Desktop/MJRPRJCT/carbon-scheduler/experiments/benchmark_ml2.py)) with fixed random seed (`SEED = 42`):

| Control Variable | Controlled Specification |
|---|---|
| **Edge Nodes** | 4 heterogeneous nodes from `configs/nodes.yaml`:<br>• `edge-south-india` (`IN-SO`): 2 GPUs, 32 GB RAM, 5 ms latency, \$0.35/GPU-h, base ~620 gCO2/kWh<br>• `edge-denmark` (`DK-DK1`): 4 GPUs, 64 GB RAM, 10 ms latency, \$1.20/GPU-h, base ~120 gCO2/kWh<br>• `edge-iceland` (`IS`): 2 GPUs, 32 GB RAM, 15 ms latency, \$0.50/GPU-h, base ~18 gCO2/kWh<br>• `edge-germany` (`DE`): 4 GPUs, 64 GB RAM, 8 ms latency, \$1.50/GPU-h, base ~350 gCO2/kWh |
| **Workload Trace** | 200 ML jobs arriving over 100 hours, sampled from `edge-nodes/sample_ml_jobs/jobs.py` (`ResNet-50` inference, `DataPipeline` preprocessing, `BERT-base`, `Whisper-small`, `YOLOv8` training, `GPT-2` fine-tuning). |
| **Carbon Traces** | Identical 240-hour regional carbon intensity traces capturing solar midday dips (`IN-SO`, `DE`), multi-day wind waves (`DK-DK1`), and stable geothermal (`IS`). |
| **Fixed Forecaster** | 2-layer PyTorch `CarbonLSTM` (`hidden_size=64`, `SEQ_LENGTH=48`, `FORECAST_HORIZON=24`) trained once per region and frozen. |
| **Contention Model** | Finite GPU and RAM capacity per node; jobs assigned to a full node wait in FIFO queue until resources are freed, directly impacting completion time and SLA deadlines. |

---

## 4. Implementation Details

1. **Fixed `CarbonLSTM` Training:** Trained on 180 days (4,320 hours) of historical regional data for 12 epochs using Adam (`lr=0.002`) and MSE loss. Measured 24-hour forecast Mean Absolute Error (MAE) on the 240-hour evaluation trace:
   * `IN-SO`: **29.11 gCO2/kWh**
   * `DE`: **19.85 gCO2/kWh**
   * `DK-DK1`: **8.07 gCO2/kWh**
   * `IS`: **0.72 gCO2/kWh**
2. **PPO Training:** Trained for 40,000 timesteps on `FairCarbonSchedulerEnv` and evaluated deterministically (`deterministic=True`) on the 200-job benchmark trace.
3. **Metrics Collected:**
   * **Total Carbon Emissions ($\text{kg CO}_2$):** Integrated hourly emissions $\sum \text{intensity}(\tau) \times P_{\text{kW}} \times \Delta \tau$.
   * **Deadline Violations:** Count and percentage of jobs where $(\text{finish\_time} - \text{arrival\_time}) > \text{deadline\_hours}$.
   * **Throughput ($\text{jobs/hr}$):** $200 / \max(\text{finish\_time})$.
   * **Average Completion Time ($\text{hours}$):** Mean turnaround time (deferral + queue wait + execution).
   * **Scheduling Overhead ($\text{ms/job}$):** Mean wall-clock decision time per job.

---

## 5. Experimental Results

The controlled benchmark results across all 200 ML workloads are summarized below (raw outputs saved in [`experiments/results/benchmark_results.json`](file:///C:/Users/samar/Desktop/MJRPRJCT/carbon-scheduler/experiments/results/benchmark_results.json)):

| Scheduling Strategy | Carbon Emissions (kg CO₂) ↓ | Carbon Saved vs. Baseline | Deadline Violations ↓ | Throughput (jobs/hr) ↑ | Avg Completion Time (h) ↓ | Scheduling Overhead (ms) ↓ |
|---|---|---|---|---|---|---|
| **Carbon-Unaware Baseline** | 68.247 | — | 43 (21.5%) | 1.670 | 8.354 | **0.000** |
| **Spatial Shifting** | 50.989 | -25.3% | **1 (0.5%)** | **1.956** | **3.608** | 0.018 |
| **Temporal Shifting** | 65.057 | -4.7% | 72 (36.0%) | 1.664 | 12.572 | 0.042 |
| **Combined Heuristic** | 44.895 | -34.2% | 46 (23.0%) | 1.307 | 12.732 | 0.059 |
| **PPO RL Agent** | 55.984 | -18.0% | 34 (17.0%) | 1.886 | 5.524 | 0.227 |
| **Combined + Migration** *(Optional)* | **34.233** | **-49.8%** | 85 (42.5%) | 1.161 | 29.072 | 0.074 |

### Visual Comparison

![Total Carbon Emissions Across Scheduling Strategies](ml2_figures/fig1_carbon_emissions.png)

![SLA Deadline Violations and Average Completion Time](ml2_figures/fig2_sla_and_completion.png)

![System Throughput and Scheduling Overhead](ml2_figures/fig3_throughput_and_overhead.png)

![Carbon vs. SLA Pareto Trade-Off Across Scheduling Models](ml2_figures/fig4_carbon_vs_sla_pareto.png)

![Normalized Multi-Objective Performance Profile](ml2_figures/fig5_multi_metric_radar.png)

![Relative Performance Gains vs. Carbon-Unaware Baseline](ml2_figures/fig6_baseline_improvement_heatmap.png)

![Fixed PyTorch CarbonLSTM 24h Forecasting Error by Grid Region](ml2_figures/fig7_lstm_regional_mae.png)

---

## 6. Comparative Analysis & Trade-offs

1. **Spatial Shifting achieves the best overall SLA–Carbon balance:**
   Spatial Shifting reduces carbon emissions by **25.3%** (68.25 kg $\rightarrow$ 50.99 kg) while simultaneously slashing deadline violations from **21.5% down to 0.5%** (only 1 violation out of 200 jobs) and achieving the highest throughput (**1.956 jobs/hr**) and lowest completion time (**3.61 h**). Because `SpatialShifter` filters for nodes with *currently free GPU and memory* before ranking by carbon, latency, and cost, it naturally avoids congested nodes and balances load across clean regions (`IS` and `DK-DK1`).

2. **Why Temporal Shifting underperforms in isolation:**
   Temporal Shifting only reduces carbon by **4.7%** while increasing deadline violations to **36.0%** and average completion time to **12.57 h**. Two factors explain this:
   * It still uses carbon-unaware Round-Robin for node selection, meaning jobs placed on `IN-SO` or `DE` remain on high-carbon grids.
   * **Thundering Herd / Queue Congestion:** Multiple deferrable jobs independently target the same "greenest hour" (e.g., midday solar peak) on the same node, creating artificial queuing bottlenecks that push completion times past deadlines.

3. **Combined Heuristic trades SLA compliance for deeper carbon reduction:**
   Combining Spatial + Temporal shifting pushes carbon savings to **34.2%** (44.90 kg), outperforming Spatial Shifting alone by ~6 kg. However, deferring jobs without forecasting *future queue occupancy* reintroduces congestion bursts, raising deadline violations from **0.5% to 23.0%** and lowering throughput to **1.307 jobs/hr**.

4. **PPO RL Agent behavior and trade-offs:**
   The PPO agent achieves **18.0% carbon reduction** (55.98 kg), **17.0% deadline violations** (beating the Baseline, Temporal, and Combined heuristics), and the second-highest throughput (**1.886 jobs/hr**). Because the reward function applies a heavy deadline penalty ($\beta = 10.0$) alongside a deferral penalty ($\delta = 0.05$), PPO learns a conservative policy that avoids risky 3-hour or 6-hour deferrals unless slack is ample. Its decision latency (**0.227 ms**) is higher than the heuristics due to the MLP policy forward pass, though still negligible (<1 ms) relative to hour-scale ML jobs. Longer training (>200k timesteps) or continuous/fine-grained deferral actions could further improve its carbon efficiency.

5. **Live Migration maximizes carbon savings at high SLA cost:**
   Adding mid-execution migration achieves the lowest total emissions (**34.23 kg, -49.8%**), executing 30 migrations when grid intensity differences exceeded 40%. However, checkpoint/transfer overhead and re-queuing on already busy clean nodes (`IS`, `DK-DK1`) inflate average completion time to **29.07 h** and deadline violations to **42.5%**. Migration should therefore be restricted to low-urgency background batch jobs with large deadline slack.

---

## 7. Conclusion

In distributed, resource-constrained edge environments, **capacity-aware Spatial Shifting** is the most practical default policy: it delivers **25.3% carbon savings** with **near-zero SLA violations (0.5%)** and **0.018 ms** overhead. **Combined Spatial + Temporal Shifting** is ideal when deeper carbon cuts (**34.2%**) are prioritized for flexible batch workloads, whereas **PPO** offers a promising learned middle ground (**18.0% carbon reduction**, **17.0% violations**, **1.886 jobs/hr**) that explicitly internalizes queue contention and deadline penalties. Future work should incorporate *congestion-aware temporal windows* (accounting for already-deferred jobs in the queue) and curriculum-trained RL policies with larger training budgets.

---

## 8. References

1. Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). *Proximal Policy Optimization Algorithms*. arXiv:1707.06347.
2. Hochreiter, S., & Schmidhuber, J. (1997). *Long Short-Term Memory*. Neural Computation, 9(8), 1735–1780.
3. Radovanović, A., et al. (2022). *Carbon-Aware Computing for Datacenters*. IEEE Transactions on Power Systems.
4. Raffin, A., Hill, A., Gleave, A., Kanervisto, A., Ernestus, M., & Dormann, N. (2021). *Stable-Baselines3: Reliable Reinforcement Learning Implementations*. Journal of Machine Learning Research.
5. Electricity Maps API & Carbon Intensity Forecasting Documentation (`configs/carbon_regions.yaml`).
