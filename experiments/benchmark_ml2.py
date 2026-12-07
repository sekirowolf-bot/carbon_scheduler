"""
ML-II Practical-Based Learning Benchmark:
Performance Evaluation of Machine Learning and Optimization Algorithms
for Carbon-Aware Workload Scheduling in Distributed Edge Computing.

This script runs a controlled, fair comparison of:
1. Carbon-Unaware Baseline (Round-Robin)
2. Spatial Shifting (Multi-criteria weighted scoring)
3. Temporal Shifting (Sliding-window greenest window search using fixed LSTM forecasts)
4. Combined Spatial + Temporal Heuristic
5. PPO Reinforcement Learning Agent (Stable-Baselines3)
6. Combined + Live Migration (Optional spike-aware migration)

All strategies are evaluated on the exact same:
- Edge node capacities (from configs/nodes.yaml)
- 240-hour regional carbon intensity traces (with realistic diurnal/wind/geothermal patterns)
- Fixed PyTorch CarbonLSTM 24h forecasts
- 200 ML workload jobs (fixed random seed)
"""

import os
import sys
import time
import json
import math
import copy
import random
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
import matplotlib.pyplot as plt

# Ensure reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
FIGURES_DIR = os.path.join(os.path.dirname(__file__), "..", "docs", "ml2_figures")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Fixed PyTorch CarbonLSTM Forecaster (mirrors services/carbon-forecaster)
# ---------------------------------------------------------------------------
SEQ_LENGTH = 48
FORECAST_HORIZON = 24


class CarbonLSTM(nn.Module):
    def __init__(self, input_size: int = 1, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.2, output_size: int = 24):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size, device=x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size, device=x.device)
        out, _ = self.lstm(x, (h0, c0))
        return self.fc(out[:, -1, :])


def generate_carbon_trace(region: str, base: float, hours: int, rng: np.random.Generator) -> np.ndarray:
    """Generates realistic hourly carbon intensity trace for a region."""
    t = np.arange(hours, dtype=np.float64)
    if region == "IN-SO":
        # Coal base + strong solar dip around midday (11:00-15:00)
        daily = -np.cos((t - 13) * 2 * np.pi / 24) * 0.28 * base
        noise = rng.normal(0, 0.06 * base, hours)
    elif region == "DK-DK1":
        # Wind-dominant: multi-day wind waves + moderate daily cycle
        daily = np.sin((t + 4) * 2 * np.pi / 24) * 0.25 * base + np.sin(t * 2 * np.pi / 72) * 0.30 * base
        noise = rng.normal(0, 0.08 * base, hours)
    elif region == "IS":
        # Geothermal/Hydro: near constant very low carbon
        daily = np.sin(t * 2 * np.pi / 24) * 0.05 * base
        noise = rng.normal(0, 0.05 * base, hours)
    else:  # DE
        # Mixed industrial + midday solar dip
        daily = -np.cos((t - 13) * 2 * np.pi / 24) * 0.22 * base + np.sin(t * 2 * np.pi / 48) * 0.12 * base
        noise = rng.normal(0, 0.07 * base, hours)

    trace = base + daily + noise
    return np.clip(trace, 5.0, 1200.0)


def train_and_freeze_lstm_forecasts(traces: Dict[str, np.ndarray], sim_hours: int) -> Dict[str, np.ndarray]:
    """
    Trains one CarbonLSTM per region on historical synthetic data (first 365 days),
    then generates a fixed 24h forecast matrix [sim_hours, 24] for each region.
    Keeping forecasts fixed ensures fair comparison across scheduling algorithms.
    """
    print("[1/5] Training & freezing CarbonLSTM forecaster (fixed across all strategies)...")
    device = torch.device("cpu")
    base_intensities = {"IN-SO": 620.0, "DK-DK1": 120.0, "IS": 18.0, "DE": 350.0}
    rng = np.random.default_rng(SEED)

    forecasts_by_region: Dict[str, np.ndarray] = {}
    lstm_errors = {}

    for region, base in base_intensities.items():
        # Historical training series (180 days = 4320 hours for fast reproducible training)
        hist = generate_carbon_trace(region, base, 180 * 24, rng)
        mean, std = float(np.mean(hist)), float(np.std(hist) + 1e-6)
        scaled = (hist - mean) / std

        X, y = [], []
        for i in range(len(scaled) - SEQ_LENGTH - FORECAST_HORIZON + 1):
            X.append(scaled[i : i + SEQ_LENGTH])
            y.append(scaled[i + SEQ_LENGTH : i + SEQ_LENGTH + FORECAST_HORIZON])
        X_arr = np.array(X, dtype=np.float32)[..., np.newaxis]
        y_arr = np.array(y, dtype=np.float32)

        dataset = TensorDataset(torch.from_numpy(X_arr), torch.from_numpy(y_arr))
        loader = DataLoader(dataset, batch_size=64, shuffle=True)

        model = CarbonLSTM().to(device)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.002)

        model.train()
        for epoch in range(12):
            for bx, by in loader:
                optimizer.zero_grad()
                pred = model(bx)
                loss = criterion(pred, by)
                loss.backward()
                optimizer.step()

        model.eval()
        # Generate fixed 24h forecast at every simulation hour t using past 48h of trace
        trace = traces[region]
        region_fc = np.zeros((sim_hours, FORECAST_HORIZON), dtype=np.float64)
        maes = []
        with torch.no_grad():
            for t in range(sim_hours):
                hist_window = trace[t : t + SEQ_LENGTH]  # trace has SEQ_LENGTH prefix before t=0
                inp = torch.FloatTensor((hist_window - mean) / std).unsqueeze(0).unsqueeze(-1)
                out_scaled = model(inp).numpy()[0]
                pred_vals = np.clip(out_scaled * std + mean, 5.0, 1200.0)
                region_fc[t] = pred_vals
                actual_future = trace[t + SEQ_LENGTH : t + SEQ_LENGTH + FORECAST_HORIZON]
                if len(actual_future) == FORECAST_HORIZON:
                    maes.append(np.mean(np.abs(pred_vals - actual_future)))
        forecasts_by_region[region] = region_fc
        lstm_errors[region] = float(np.mean(maes))
        print(f"    LSTM {region:6s} | 24h Forecast MAE: {lstm_errors[region]:.2f} gCO2/kWh")

    with open(os.path.join(RESULTS_DIR, "lstm_mae.json"), "w") as f:
        json.dump(lstm_errors, f, indent=2)

    return forecasts_by_region


# ---------------------------------------------------------------------------
# 2. Cluster, Node, and Workload Definitions (from configs/nodes.yaml)
# ---------------------------------------------------------------------------
@dataclass
class NodeSpec:
    node_id: str
    region: str
    gpu_total: int
    mem_total_gb: float
    latency_ms: float
    cost_per_gpu_hour: float
    bandwidth_mbps: float


NODES: List[NodeSpec] = [
    NodeSpec("edge-south-india", "IN-SO", gpu_total=2, mem_total_gb=32.0, latency_ms=5.0, cost_per_gpu_hour=0.35, bandwidth_mbps=1000.0),
    NodeSpec("edge-denmark", "DK-DK1", gpu_total=4, mem_total_gb=64.0, latency_ms=10.0, cost_per_gpu_hour=1.20, bandwidth_mbps=10000.0),
    NodeSpec("edge-iceland", "IS", gpu_total=2, mem_total_gb=32.0, latency_ms=15.0, cost_per_gpu_hour=0.50, bandwidth_mbps=1000.0),
    NodeSpec("edge-germany", "DE", gpu_total=4, mem_total_gb=64.0, latency_ms=8.0, cost_per_gpu_hour=1.50, bandwidth_mbps=10000.0),
]


@dataclass
class JobSpec:
    job_id: int
    model_name: str
    job_type: str
    arrival_hour: int
    duration_hours: float
    deadline_hours: float
    gpu_needed: int
    mem_needed_gb: float
    model_size_gb: float
    supports_checkpoint: bool
    can_temporally_shift: bool
    max_defer_hours: int
    power_kw: float


def generate_workload(num_jobs: int = 200, arrival_span_hours: int = 100) -> List[JobSpec]:
    """Generates a fixed, reproducible workload of ML jobs."""
    rng = random.Random(SEED)
    templates = [
        # (model_name, job_type, dur_range, deadline_slack_range, gpu, mem, size_gb, ckpt, shiftable)
        ("ResNet-50", "inference", (0.5, 1.0), (0.5, 1.0), 1, 4.0, 0.1, False, False),
        ("DataPipeline", "preprocessing", (1.0, 2.0), (3.0, 6.0), 0, 16.0, 0.05, False, True),
        ("BERT-base", "training", (3.0, 5.0), (8.0, 18.0), 1, 8.0, 0.4, True, True),
        ("Whisper-small", "training", (4.0, 6.0), (10.0, 20.0), 1, 12.0, 0.9, True, True),
        ("YOLOv8", "training", (5.0, 8.0), (12.0, 24.0), 1, 8.0, 0.2, True, True),
        ("GPT-2", "fine-tuning", (4.0, 6.0), (8.0, 16.0), 2, 32.0, 1.5, True, True),
    ]
    weights = [0.25, 0.15, 0.20, 0.15, 0.15, 0.10]

    jobs: List[JobSpec] = []
    for i in range(num_jobs):
        tpl = rng.choices(templates, weights=weights, k=1)[0]
        name, jtype, dur_r, slack_r, gpu, mem, size_gb, ckpt, shiftable = tpl
        arrival = int(i * arrival_span_hours / num_jobs)
        dur = round(rng.uniform(*dur_r), 2)
        slack = round(rng.uniform(*slack_r), 2) if shiftable else round(rng.uniform(0.5, 1.0), 2)
        deadline = round(dur + slack, 2)
        max_defer = int(math.floor(slack)) if shiftable else 0
        power_kw = 0.3 * max(1, gpu)
        jobs.append(
            JobSpec(
                job_id=i,
                model_name=name,
                job_type=jtype,
                arrival_hour=arrival,
                duration_hours=dur,
                deadline_hours=deadline,
                gpu_needed=gpu,
                mem_needed_gb=mem,
                model_size_gb=size_gb,
                supports_checkpoint=ckpt,
                can_temporally_shift=shiftable,
                max_defer_hours=max_defer,
                power_kw=power_kw,
            )
        )
    return jobs


# ---------------------------------------------------------------------------
# 3. Capacity-Constrained Gymnasium Environment for PPO Training
# ---------------------------------------------------------------------------
class FairCarbonSchedulerEnv(gym.Env):
    """
    Capacity-aware Gymnasium environment matching the exact 4-node cluster,
    fixed carbon traces/forecasts, and job distribution used in the benchmark.
    """

    def __init__(self, traces: Dict[str, np.ndarray], forecasts: Dict[str, np.ndarray], sim_hours: int = 240):
        super().__init__()
        self.traces = traces
        self.forecasts = forecasts
        self.sim_hours = sim_hours
        self.regions = [n.region for n in NODES]

        # 21-dim observation space (identical structure to rl-scheduler/environment.py)
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(21,), dtype=np.float32)
        # 12 discrete actions: 4 nodes * 3 defer options (0h, 3h, 6h)
        self.action_space = spaces.Discrete(len(NODES) * 3)

        self.alpha = 1.0   # Carbon penalty
        self.beta = 10.0   # Deadline violation penalty
        self.gamma = 0.5   # Throughput reward
        self.delta = 0.05  # Defer penalty

        self.max_steps = 100
        self.rng = np.random.default_rng(SEED + 1)
        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.current_hour = 0
        # Track active jobs per node: list of (end_time, gpu_used, mem_used)
        self.active = {n.node_id: [] for n in NODES}
        self._sample_job()
        return self._get_obs(), {}

    def _free_resources(self, node_idx: int, at_time: float) -> Tuple[int, float]:
        node = NODES[node_idx]
        used_gpu = sum(g for end_t, g, _ in self.active[node.node_id] if end_t > at_time)
        used_mem = sum(m for end_t, _, m in self.active[node.node_id] if end_t > at_time)
        return max(0, node.gpu_total - used_gpu), max(0.0, node.mem_total_gb - used_mem)

    def _sample_job(self):
        dur = float(self.rng.uniform(0.5, 8.0))
        slack = float(self.rng.uniform(0.5, 24.0))
        gpu = int(self.rng.choice([0, 1, 1, 2], p=[0.15, 0.55, 0.20, 0.10]))
        mem = float(16.0 if gpu == 0 else (32.0 if gpu == 2 else 8.0))
        self.job = {
            "duration": dur,
            "deadline": dur + slack,
            "gpu_needed": gpu,
            "mem_needed": mem,
            "deferability": min(1.0, slack / 24.0),
        }

    def _get_obs(self) -> np.ndarray:
        obs = []
        t_idx = min(self.current_hour, self.sim_hours - 1)
        for idx, node in enumerate(NODES):
            c_norm = min(1.0, self.traces[node.region][SEQ_LENGTH + t_idx] / 1000.0)
            fg, fm = self._free_resources(idx, float(self.current_hour))
            obs.extend([c_norm, fg / node.gpu_total, fg / node.gpu_total, fm / node.mem_total_gb])
        obs.extend([
            self.job["deferability"],
            min(1.0, self.job["duration"] / 8.0),
            min(1.0, self.job["deadline"] / 32.0),
            min(1.0, self.job["gpu_needed"] / 2.0),
            (self.current_hour % 24) / 24.0,
        ])
        return np.array(obs, dtype=np.float32)

    def step(self, action: int):
        node_idx = int(action) // 3
        defer_idx = int(action) % 3
        defer_hours = [0, 3, 6][defer_idx]
        node = NODES[node_idx]

        # Advance time by ~0.5h per job arrival
        target_start = float(self.current_hour + defer_hours)
        # Find earliest time >= target_start when node has capacity
        wait = 0.0
        while True:
            fg, fm = self._free_resources(node_idx, target_start + wait)
            if fg >= self.job["gpu_needed"] and fm >= self.job["mem_needed"]:
                break
            wait += 0.5
            if wait > 48.0:
                break

        actual_start = target_start + wait
        dur = self.job["duration"]
        end_time = actual_start + dur
        self.active[node.node_id].append((end_time, self.job["gpu_needed"], self.job["mem_needed"]))

        # Compute carbon emitted
        h_idx = min(int(actual_start), self.sim_hours - 1)
        intensity = self.traces[node.region][SEQ_LENGTH + h_idx]
        power_kw = 0.3 * max(1, self.job["gpu_needed"])
        carbon_emitted = intensity * dur * power_kw

        completion_time = (actual_start - self.current_hour) + dur
        violated = completion_time > self.job["deadline"]

        reward = self.gamma * 1.0 - self.alpha * (carbon_emitted / 1500.0) - self.delta * (defer_hours + wait)
        if violated:
            reward -= self.beta * 1.0

        self.current_step += 1
        if self.current_step % 2 == 0:
            self.current_hour = min(self.sim_hours - 1, self.current_hour + 1)
        self._sample_job()
        done = self.current_step >= self.max_steps
        return self._get_obs(), float(reward), done, False, {"carbon_emitted": carbon_emitted, "violated": violated}


def train_ppo_agent(traces: Dict[str, np.ndarray], forecasts: Dict[str, np.ndarray], total_timesteps: int = 40000) -> PPO:
    print(f"[2/5] Training PPO RL agent ({total_timesteps} timesteps)...")
    env = FairCarbonSchedulerEnv(traces, forecasts)
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        verbose=0,
        seed=SEED,
    )
    model.learn(total_timesteps=total_timesteps)
    save_path = os.path.join(RESULTS_DIR, "ppo_fair_scheduler")
    model.save(save_path)
    print(f"    Saved PPO policy to {save_path}.zip")
    return model


# ---------------------------------------------------------------------------
# 4. Controlled Discrete-Time Cluster Simulator for All Strategies
# ---------------------------------------------------------------------------
def find_greenest_window(forecast: np.ndarray, duration_hours: int, deadline_hours: int) -> int:
    if duration_hours > deadline_hours or duration_hours <= 0 or len(forecast) == 0:
        return 0
    best_start = 0
    min_avg = float("inf")
    max_start = min(deadline_hours - duration_hours + 1, len(forecast) - duration_hours + 1)
    for s in range(max(1, max_start)):
        w = forecast[s : s + duration_hours]
        if len(w) < duration_hours:
            break
        avg = float(np.mean(w))
        if avg < min_avg:
            min_avg = avg
            best_start = s
    return best_start


def select_node_spatial(job: JobSpec, at_time: float, active_jobs: Dict[str, list], traces: Dict[str, np.ndarray]) -> int:
    """Implements services/scheduler/spatial_shifter.py scoring."""
    t_idx = min(int(at_time), traces[NODES[0].region].shape[0] - SEQ_LENGTH - 1)

    def get_free(idx: int) -> Tuple[int, float]:
        n = NODES[idx]
        ug = sum(g for et, g, _ in active_jobs[n.node_id] if et > at_time)
        um = sum(m for et, _, m in active_jobs[n.node_id] if et > at_time)
        return n.gpu_total - ug, n.mem_total_gb - um

    viable = [i for i in range(len(NODES)) if get_free(i)[0] >= job.gpu_needed and get_free(i)[1] >= job.mem_needed_gb]
    if not viable:
        viable = [i for i in range(len(NODES)) if NODES[i].gpu_total >= job.gpu_needed and NODES[i].mem_total_gb >= job.mem_needed_gb]

    carbons = [traces[NODES[i].region][SEQ_LENGTH + t_idx] for i in viable]
    latencies = [NODES[i].latency_ms for i in viable]
    costs = [NODES[i].cost_per_gpu_hour for i in viable]

    c_min, c_max = min(carbons), max(carbons)
    l_min, l_max = min(latencies), max(latencies)
    k_min, k_max = min(costs), max(costs)
    eps = 1e-6

    best_idx = viable[0]
    best_score = float("inf")
    for idx, c, l, k in zip(viable, carbons, latencies, costs):
        nc = (c - c_min) / (c_max - c_min + eps)
        nl = (l - l_min) / (l_max - l_min + eps)
        nk = (k - k_min) / (k_max - k_min + eps)
        score = 0.6 * nc + 0.2 * nl + 0.2 * nk
        if score < best_score:
            best_score = score
            best_idx = idx
    return best_idx


def simulate_strategy(
    strategy: str,
    jobs: List[JobSpec],
    traces: Dict[str, np.ndarray],
    forecasts: Dict[str, np.ndarray],
    ppo_model: Optional[PPO] = None,
    sim_hours: int = 240,
) -> Dict[str, float]:
    """Runs all 200 jobs under a single scheduling strategy on the exact same cluster."""
    active_jobs: Dict[str, list] = {n.node_id: [] for n in NODES}
    rr_cursor = 0

    total_carbon_g = 0.0
    deadline_violations = 0
    completion_times: List[float] = []
    decision_latencies_ms: List[float] = []
    max_finish_time = 0.0
    migrations_count = 0

    for job in jobs:
        t_arr = float(job.arrival_hour)
        t_idx = min(job.arrival_hour, sim_hours - 1)
        defer_hours = 0

        t0 = time.perf_counter()

        if strategy == "Carbon-Unaware Baseline":
            # Round-Robin among hardware-capable nodes, immediate execution
            while True:
                cand = rr_cursor % len(NODES)
                rr_cursor += 1
                if NODES[cand].gpu_total >= job.gpu_needed and NODES[cand].mem_total_gb >= job.mem_needed_gb:
                    node_idx = cand
                    break

        elif strategy == "Spatial Shifting":
            node_idx = select_node_spatial(job, t_arr, active_jobs, traces)

        elif strategy == "Temporal Shifting":
            # Carbon-unaware Round-Robin node, then TemporalShifter using fixed LSTM forecast
            while True:
                cand = rr_cursor % len(NODES)
                rr_cursor += 1
                if NODES[cand].gpu_total >= job.gpu_needed and NODES[cand].mem_total_gb >= job.mem_needed_gb:
                    node_idx = cand
                    break
            if job.can_temporally_shift and job.max_defer_hours > 0:
                fc = forecasts[NODES[node_idx].region][t_idx]
                cur_c = traces[NODES[node_idx].region][SEQ_LENGTH + t_idx]
                dur_h = math.ceil(job.duration_hours)
                dl_h = math.floor(job.max_defer_hours + job.duration_hours)
                best_h = find_greenest_window(fc, dur_h, dl_h)
                if best_h > 0:
                    avg_w = float(np.mean(fc[best_h : best_h + dur_h]))
                    if avg_w <= cur_c * 0.8:
                        defer_hours = best_h

        elif strategy == "Combined Heuristic":
            node_idx = select_node_spatial(job, t_arr, active_jobs, traces)
            if job.can_temporally_shift and job.max_defer_hours > 0:
                fc = forecasts[NODES[node_idx].region][t_idx]
                cur_c = traces[NODES[node_idx].region][SEQ_LENGTH + t_idx]
                dur_h = math.ceil(job.duration_hours)
                dl_h = math.floor(job.max_defer_hours + job.duration_hours)
                best_h = find_greenest_window(fc, dur_h, dl_h)
                if best_h > 0:
                    avg_w = float(np.mean(fc[best_h : best_h + dur_h]))
                    if avg_w <= cur_c * 0.8:
                        defer_hours = best_h

        elif strategy == "Combined + Migration":
            node_idx = select_node_spatial(job, t_arr, active_jobs, traces)
            if job.can_temporally_shift and job.max_defer_hours > 0:
                fc = forecasts[NODES[node_idx].region][t_idx]
                cur_c = traces[NODES[node_idx].region][SEQ_LENGTH + t_idx]
                dur_h = math.ceil(job.duration_hours)
                dl_h = math.floor(job.max_defer_hours + job.duration_hours)
                best_h = find_greenest_window(fc, dur_h, dl_h)
                if best_h > 0:
                    avg_w = float(np.mean(fc[best_h : best_h + dur_h]))
                    if avg_w <= cur_c * 0.8:
                        defer_hours = best_h

        elif strategy == "PPO RL Agent":
            # Build 21-dim observation
            obs = []
            for idx, n in enumerate(NODES):
                c_norm = min(1.0, traces[n.region][SEQ_LENGTH + t_idx] / 1000.0)
                ug = sum(g for et, g, _ in active_jobs[n.node_id] if et > t_arr)
                um = sum(m for et, _, m in active_jobs[n.node_id] if et > t_arr)
                fg = max(0, n.gpu_total - ug)
                fm = max(0.0, n.mem_total_gb - um)
                obs.extend([c_norm, fg / n.gpu_total, fg / n.gpu_total, fm / n.mem_total_gb])
            slack = job.deadline_hours - job.duration_hours
            obs.extend([
                min(1.0, slack / 24.0),
                min(1.0, job.duration_hours / 8.0),
                min(1.0, job.deadline_hours / 32.0),
                min(1.0, job.gpu_needed / 2.0),
                (job.arrival_hour % 24) / 24.0,
            ])
            obs_arr = np.array(obs, dtype=np.float32)
            action, _ = ppo_model.predict(obs_arr, deterministic=True)
            node_idx = int(action) // 3
            defer_idx = int(action) % 3
            defer_hours = [0, 3, 6][defer_idx] if job.can_temporally_shift else 0
            # Hardware feasibility fallback if PPO picks a node with insufficient total RAM/GPU
            if NODES[node_idx].gpu_total < job.gpu_needed or NODES[node_idx].mem_total_gb < job.mem_needed_gb:
                node_idx = select_node_spatial(job, t_arr, active_jobs, traces)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        t1 = time.perf_counter()
        decision_latencies_ms.append((t1 - t0) * 1000.0)

        # Schedule on chosen node, respecting capacity queuing
        node = NODES[node_idx]
        desired_start = t_arr + defer_hours
        wait = 0.0
        while True:
            ug = sum(g for et, g, _ in active_jobs[node.node_id] if et > desired_start + wait)
            um = sum(m for et, _, m in active_jobs[node.node_id] if et > desired_start + wait)
            if (node.gpu_total - ug) >= job.gpu_needed and (node.mem_total_gb - um) >= job.mem_needed_gb:
                break
            wait += 0.25
            if wait > 72.0:
                break

        actual_start = desired_start + wait
        finish_time = actual_start + job.duration_hours
        active_jobs[node.node_id].append((finish_time, job.gpu_needed, job.mem_needed_gb))

        # Compute hourly integrated carbon emissions
        job_carbon = 0.0
        cur_node_idx = node_idx
        steps = max(1, int(math.ceil(job.duration_hours)))
        dt = job.duration_hours / steps
        migrated = False

        for s in range(steps):
            h_cur = min(int(actual_start + s * dt), traces[NODES[0].region].shape[0] - SEQ_LENGTH - 1)
            c_cur = traces[NODES[cur_node_idx].region][SEQ_LENGTH + h_cur]

            # Optional live migration check mid-execution
            if strategy == "Combined + Migration" and job.supports_checkpoint and not migrated and s == steps // 2:
                # Check if another available node is >40% cleaner
                best_alt = None
                best_c = c_cur
                for alt_i, alt_n in enumerate(NODES):
                    if alt_i == cur_node_idx:
                        continue
                    ug_a = sum(g for et, g, _ in active_jobs[alt_n.node_id] if et > actual_start + s * dt)
                    um_a = sum(m for et, _, m in active_jobs[alt_n.node_id] if et > actual_start + s * dt)
                    if (alt_n.gpu_total - ug_a) >= job.gpu_needed and (alt_n.mem_total_gb - um_a) >= job.mem_needed_gb:
                        alt_c = traces[alt_n.region][SEQ_LENGTH + h_cur]
                        if c_cur > alt_c * 1.4 and alt_c < best_c:
                            best_c = alt_c
                            best_alt = alt_i
                if best_alt is not None:
                    overhead_hrs = (10.0 + (job.model_size_gb * 1024 / NODES[best_alt].bandwidth_mbps) / 60.0) / 60.0
                    finish_time += overhead_hrs
                    cur_node_idx = best_alt
                    c_cur = best_c
                    migrated = True
                    migrations_count += 1
                    active_jobs[NODES[best_alt].node_id].append((finish_time, job.gpu_needed, job.mem_needed_gb))

            job_carbon += c_cur * job.power_kw * dt

        total_carbon_g += job_carbon
        comp_time = finish_time - t_arr
        completion_times.append(comp_time)
        if comp_time > job.deadline_hours:
            deadline_violations += 1
        if finish_time > max_finish_time:
            max_finish_time = finish_time

    return {
        "strategy": strategy,
        "total_carbon_kg": round(total_carbon_g / 1000.0, 3),
        "total_carbon_g": round(total_carbon_g, 1),
        "deadline_violations": deadline_violations,
        "violation_rate_pct": round(100.0 * deadline_violations / len(jobs), 2),
        "throughput_jobs_per_hr": round(len(jobs) / max_finish_time, 3),
        "avg_completion_time_hr": round(float(np.mean(completion_times)), 3),
        "avg_sched_overhead_ms": round(float(np.mean(decision_latencies_ms)), 3),
        "migrations": migrations_count,
    }


# ---------------------------------------------------------------------------
# 5. Visualization & Reporting
# ---------------------------------------------------------------------------
def generate_plots(results: List[Dict[str, float]]):
    print("[4/5] Generating comparison graphs...")
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    names = [r["strategy"].replace(" ", "\n") for r in results]
    carbons = [r["total_carbon_kg"] for r in results]
    violations = [r["violation_rate_pct"] for r in results]
    throughputs = [r["throughput_jobs_per_hr"] for r in results]
    comp_times = [r["avg_completion_time_hr"] for r in results]
    overheads = [r["avg_sched_overhead_ms"] for r in results]

    colors = ["#64748B", "#0EA5E9", "#F59E0B", "#10B981", "#6366F1", "#EC4899"][: len(results)]

    # Figure 1: Carbon Emissions & Savings
    fig, ax = plt.subplots(figsize=(10, 5.5))
    bars = ax.bar(names, carbons, color=colors, edgecolor="#1E293B", width=0.55)
    base_c = carbons[0]
    for bar, val in zip(bars, carbons):
        pct = (1.0 - val / base_c) * 100.0
        lbl = f"{val:.2f} kg\n({-pct:+.1f}%)" if val != base_c else f"{val:.2f} kg\n(Baseline)"
        ax.annotate(lbl, xy=(bar.get_x() + bar.get_width() / 2, val), xytext=(0, 5),
                    textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylabel("Total Carbon Emissions (kg CO2)", fontweight="bold")
    ax.set_title("Total Carbon Emissions Across Scheduling Strategies (200 ML Jobs)", fontweight="bold", pad=12)
    ax.set_ylim(0, max(carbons) * 1.18)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig1_carbon_emissions.png"), dpi=300)
    plt.close()

    # Figure 2: Deadline Violations vs. Avg Completion Time (Trade-off)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    b1 = ax1.bar(names, violations, color=colors, edgecolor="#1E293B", width=0.55)
    for bar, v in zip(b1, violations):
        ax1.annotate(f"{v:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, v), xytext=(0, 4),
                     textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax1.set_ylabel("Deadline Violation Rate (%)", fontweight="bold")
    ax1.set_title("SLA Deadline Violations (Lower is Better)", fontweight="bold")
    ax1.set_ylim(0, max(violations + [5]) * 1.2)

    b2 = ax2.bar(names, comp_times, color=colors, edgecolor="#1E293B", width=0.55)
    for bar, c in zip(b2, comp_times):
        ax2.annotate(f"{c:.2f}h", xy=(bar.get_x() + bar.get_width() / 2, c), xytext=(0, 4),
                     textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.set_ylabel("Average Completion Time (Hours)", fontweight="bold")
    ax2.set_title("Average Job Completion Time (Lower is Better)", fontweight="bold")
    ax2.set_ylim(0, max(comp_times) * 1.18)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig2_sla_and_completion.png"), dpi=300)
    plt.close()

    # Figure 3: Throughput & Scheduling Overhead
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    b1 = ax1.bar(names, throughputs, color=colors, edgecolor="#1E293B", width=0.55)
    for bar, th in zip(b1, throughputs):
        ax1.annotate(f"{th:.2f}", xy=(bar.get_x() + bar.get_width() / 2, th), xytext=(0, 4),
                     textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax1.set_ylabel("Throughput (Jobs / Hour)", fontweight="bold")
    ax1.set_title("System Throughput (Higher is Better)", fontweight="bold")
    ax1.set_ylim(0, max(throughputs) * 1.18)

    b2 = ax2.bar(names, overheads, color=colors, edgecolor="#1E293B", width=0.55)
    for bar, oh in zip(b2, overheads):
        ax2.annotate(f"{oh:.3f} ms", xy=(bar.get_x() + bar.get_width() / 2, oh), xytext=(0, 4),
                     textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.set_ylabel("Avg Decision Latency (ms / job)", fontweight="bold")
    ax2.set_title("Scheduling Overhead (Lower is Better)", fontweight="bold")
    ax2.set_ylim(0, max(overheads) * 1.2)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig3_throughput_and_overhead.png"), dpi=300)
    plt.close()


def main():
    sim_hours = 240
    total_trace_hours = sim_hours + SEQ_LENGTH + FORECAST_HORIZON
    rng = np.random.default_rng(SEED)

    base_intensities = {"IN-SO": 620.0, "DK-DK1": 120.0, "IS": 18.0, "DE": 350.0}
    traces = {r: generate_carbon_trace(r, b, total_trace_hours, rng) for r, b in base_intensities.items()}

    forecasts = train_and_freeze_lstm_forecasts(traces, sim_hours)
    ppo_model = train_ppo_agent(traces, forecasts, total_timesteps=40000)

    jobs = generate_workload(num_jobs=200, arrival_span_hours=100)
    strategies = [
        "Carbon-Unaware Baseline",
        "Spatial Shifting",
        "Temporal Shifting",
        "Combined Heuristic",
        "PPO RL Agent",
        "Combined + Migration",
    ]

    print("[3/5] Running controlled benchmark across 200 ML workloads...")
    results = []
    for s in strategies:
        res = simulate_strategy(s, jobs, traces, forecasts, ppo_model=ppo_model, sim_hours=sim_hours)
        results.append(res)
        print(
            f"    {res['strategy']:24s} | Carbon: {res['total_carbon_kg']:6.3f} kg | "
            f"Violations: {res['deadline_violations']:3d} ({res['violation_rate_pct']:5.1f}%) | "
            f"Throughput: {res['throughput_jobs_per_hr']:.3f} j/h | "
            f"CompTime: {res['avg_completion_time_hr']:.2f} h | "
            f"Overhead: {res['avg_sched_overhead_ms']:.3f} ms"
        )

    with open(os.path.join(RESULTS_DIR, "benchmark_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    generate_plots(results)
    print("[5/5] Done! Results saved to experiments/results/ and docs/ml2_figures/")


if __name__ == "__main__":
    main()
