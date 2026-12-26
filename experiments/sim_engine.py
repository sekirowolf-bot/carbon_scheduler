"""
Verified Discrete-Time Cluster Simulation Engine.

Provides:
- Reproducible carbon trace generation and chronological LSTM forecasting
- Capacity-constrained PPO RL environment & training
- Configurable workload generator (size, seed, explicit deadline tightness)
- All 6 existing strategies + new `Deadline-Aware Combined` strategy
- Configurable spatial scoring weights (w_carbon, w_latency, w_cost)
- Verified metrics including `simulated_compute_cost_usd` and `p95_completion_time_hr`
"""

import math
import os
import random
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from stable_baselines3 import PPO
from torch.utils.data import DataLoader, TensorDataset

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from services.scheduler.models import EdgeNodeState
from services.scheduler.temporal_shifter import ResourceReservationTable

SEQ_LENGTH = 48
FORECAST_HORIZON = 24
BASE_INTENSITIES = {"IN-SO": 620.0, "DK-DK1": 120.0, "IS": 18.0, "DE": 350.0}
REGION_PUE = {"IS": 1.08, "DK-DK1": 1.15, "DE": 1.25, "IN-SO": 1.42}

DEADLINE_TIGHTNESS_MULTIPLIERS = {
    "loose": 1.75,   # 1.75x base slack (ample temporal shifting opportunity)
    "medium": 1.00,  # 1.00x base slack (matches original benchmark_ml2.py)
    "tight": 0.50,   # 0.50x base slack (minimal slack; stresses SLA compliance)
}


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


def _to_edge_node_state(spec: NodeSpec) -> EdgeNodeState:
    return EdgeNodeState(
        node_id=spec.node_id,
        region=spec.region,
        carbon_intensity=BASE_INTENSITIES[spec.region],
        renewable_pct=50.0,
        cpu_available=16.0,
        gpu_available=spec.gpu_total,
        memory_available_gb=spec.mem_total_gb,
        network_bandwidth_mbps=spec.bandwidth_mbps,
        health_status="healthy",
        cost_per_gpu_hour=spec.cost_per_gpu_hour,
        endpoint="http://localhost:8000",
    )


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
    t = np.arange(hours, dtype=np.float64)
    if region == "IN-SO":
        daily = -np.cos((t - 13) * 2 * np.pi / 24) * 0.28 * base
        noise = rng.normal(0, 0.06 * base, hours)
    elif region == "DK-DK1":
        daily = np.sin((t + 4) * 2 * np.pi / 24) * 0.25 * base + np.sin(t * 2 * np.pi / 72) * 0.30 * base
        noise = rng.normal(0, 0.08 * base, hours)
    elif region == "IS":
        daily = np.sin(t * 2 * np.pi / 24) * 0.05 * base
        noise = rng.normal(0, 0.05 * base, hours)
    else:
        daily = -np.cos((t - 13) * 2 * np.pi / 24) * 0.22 * base + np.sin(t * 2 * np.pi / 48) * 0.12 * base
        noise = rng.normal(0, 0.07 * base, hours)
    return np.clip(base + daily + noise, 5.0, 1200.0)


def train_and_freeze_lstm_forecasts(
    traces: Dict[str, np.ndarray],
    sim_hours: int,
    seed: int = 42,
    epochs: int = 12,
) -> Dict[str, np.ndarray]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    forecasts_by_region: Dict[str, np.ndarray] = {}

    for region, base in BASE_INTENSITIES.items():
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
        loader = DataLoader(dataset, batch_size=128, shuffle=True)

        model = CarbonLSTM()
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.002)

        model.train()
        for _ in range(epochs):
            for bx, by in loader:
                optimizer.zero_grad()
                pred = model(bx)
                loss = criterion(pred, by)
                loss.backward()
                optimizer.step()

        model.eval()
        trace = traces[region]
        region_fc = np.zeros((sim_hours, FORECAST_HORIZON), dtype=np.float64)
        with torch.no_grad():
            for t in range(sim_hours):
                hist_window = trace[t : t + SEQ_LENGTH]
                inp = torch.FloatTensor((hist_window - mean) / std).unsqueeze(0).unsqueeze(-1)
                out_scaled = model(inp).numpy()[0]
                region_fc[t] = np.clip(out_scaled * std + mean, 5.0, 1200.0)
        forecasts_by_region[region] = region_fc

    return forecasts_by_region


def generate_workload(
    num_jobs: int = 200,
    arrival_span_hours: int = 100,
    seed: int = 42,
    deadline_tightness: str = "medium",
) -> List[JobSpec]:
    if deadline_tightness not in DEADLINE_TIGHTNESS_MULTIPLIERS:
        raise ValueError(f"Unknown deadline_tightness: {deadline_tightness}")
    mult = DEADLINE_TIGHTNESS_MULTIPLIERS[deadline_tightness]

    rng = random.Random(seed)
    templates = [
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
        base_slack = rng.uniform(*slack_r) if shiftable else rng.uniform(0.5, 1.0)
        slack = round(base_slack * mult, 2)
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


class FairCarbonSchedulerEnv(gym.Env):
    def __init__(self, traces: Dict[str, np.ndarray], forecasts: Dict[str, np.ndarray], sim_hours: int = 240, seed: int = 42):
        super().__init__()
        self.traces = traces
        self.forecasts = forecasts
        self.sim_hours = sim_hours
        # 29-dim observation: 4 nodes * (current_c, gpu_avail, cpu_proxy, mem_avail, min_12h_c, hrs_to_min_12h) + 5 job/time features
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(29,), dtype=np.float32)
        self.action_space = spaces.Discrete(len(NODES) * 3)
        self.alpha = 1.2
        self.beta = 15.0
        self.gamma = 0.5
        self.delta = 0.05
        self.max_steps = 100
        self.rng = np.random.default_rng(seed + 1)
        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.current_hour = 0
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
            fc12 = self.forecasts[node.region][t_idx][:12]
            min_fc = min(1.0, float(np.min(fc12)) / 1000.0)
            hrs_to_min = float(np.argmin(fc12)) / 12.0
            obs.extend([c_norm, fg / node.gpu_total, fg / node.gpu_total, fm / node.mem_total_gb, min_fc, hrs_to_min])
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

        target_start = float(self.current_hour + defer_hours)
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


def train_ppo_agent(traces: Dict[str, np.ndarray], forecasts: Dict[str, np.ndarray], seed: int = 42, total_timesteps: int = 80000) -> PPO:
    env = FairCarbonSchedulerEnv(traces, forecasts, seed=seed)
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        ent_coef=0.01,
        verbose=0,
        seed=seed,
    )
    model.learn(total_timesteps=total_timesteps)
    return model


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


def select_node_spatial(
    job: JobSpec,
    at_time: float,
    active_jobs: Dict[str, list],
    traces: Dict[str, np.ndarray],
    spatial_weights: Tuple[float, float, float] = (0.6, 0.2, 0.2),
) -> int:
    t_idx = min(int(at_time), traces[NODES[0].region].shape[0] - SEQ_LENGTH - 1)
    w_c, w_l, w_k = spatial_weights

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
        score = w_c * nc + w_l * nl + w_k * nk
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
    spatial_weights: Tuple[float, float, float] = (0.6, 0.2, 0.2),
) -> Dict[str, float]:
    """
    Runs all jobs under `strategy` on the controlled 4-node cluster and returns verified metrics.
    """
    active_jobs: Dict[str, list] = {n.node_id: [] for n in NODES}
    edge_node_states = [_to_edge_node_state(n) for n in NODES]
    reservation_table = ResourceReservationTable()
    rr_cursor = 0

    total_carbon_g = 0.0
    total_pue_carbon_g = 0.0
    total_compute_cost_usd = 0.0
    deadline_violations = 0
    unfinished_jobs = 0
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
            while True:
                cand = rr_cursor % len(NODES)
                rr_cursor += 1
                if NODES[cand].gpu_total >= job.gpu_needed and NODES[cand].mem_total_gb >= job.mem_needed_gb:
                    node_idx = cand
                    break

        elif strategy == "Spatial Shifting":
            node_idx = select_node_spatial(job, t_arr, active_jobs, traces, spatial_weights=spatial_weights)

        elif strategy == "Temporal Shifting":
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

        elif strategy in ("Combined Heuristic", "Combined + Migration"):
            node_idx = select_node_spatial(job, t_arr, active_jobs, traces, spatial_weights=spatial_weights)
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

        elif strategy == "Deadline-Aware Combined":
            node_idx = select_node_spatial(job, t_arr, active_jobs, traces, spatial_weights=spatial_weights)
            # Step 1: Explicit deadline slack check: slack = deadline - current_time - estimated_runtime
            slack = job.deadline_hours - job.duration_hours
            effective_slack = min(slack, float(job.max_defer_hours)) if job.max_defer_hours > 0 else slack

            if job.can_temporally_shift and effective_slack >= 1.0:
                fc = forecasts[NODES[node_idx].region][t_idx]
                cur_c = traces[NODES[node_idx].region][SEQ_LENGTH + t_idx]
                dur_h = max(1, math.ceil(job.duration_hours))
                max_offset = min(int(math.floor(effective_slack)), len(fc) - dur_h)

                best_offset = 0
                best_avg = float("inf")
                for offset in range(1, max_offset + 1):
                    # Step 2: Check future resource reservations across every occupied slot
                    if not reservation_table.can_reserve(
                        edge_node_states[node_idx],
                        start_slot=job.arrival_hour + offset,
                        duration_hours=job.duration_hours,
                        gpu_demand=job.gpu_needed,
                        ram_demand_gb=job.mem_needed_gb,
                    ):
                        continue
                    avg_w = float(np.mean(fc[offset : offset + dur_h]))
                    if avg_w < best_avg:
                        best_avg = avg_w
                        best_offset = offset

                if best_offset > 0 and best_avg <= cur_c * 0.8:
                    defer_hours = best_offset

        elif strategy in ("Joint Spatio-Temporal", "Joint + Local Preemption"):
            # Evaluate (node, offset) jointly across all 4 nodes with hard deadline guard
            slack = job.deadline_hours - job.duration_hours
            eff_slack = min(slack, float(job.max_defer_hours)) if job.max_defer_hours > 0 else slack
            max_defer = max(0, int(math.floor(eff_slack - 0.5))) if job.can_temporally_shift else 0
            dur_h = max(1, math.ceil(job.duration_hours))

            candidates = []
            for n_idx, n_spec in enumerate(NODES):
                if n_spec.gpu_total < job.gpu_needed or n_spec.mem_total_gb < job.mem_needed_gb:
                    continue
                fc = forecasts[n_spec.region][t_idx]
                cur_c = traces[n_spec.region][SEQ_LENGTH + t_idx]
                n_max_off = min(max_defer, max(0, len(fc) - dur_h))
                for offset in range(0, n_max_off + 1):
                    if not reservation_table.can_reserve(
                        edge_node_states[n_idx],
                        start_slot=job.arrival_hour + offset,
                        duration_hours=job.duration_hours,
                        gpu_demand=job.gpu_needed,
                        ram_demand_gb=job.mem_needed_gb,
                    ):
                        continue
                    exp_c = cur_c if offset == 0 else float(np.mean(fc[offset : offset + dur_h]))
                    candidates.append((n_idx, offset, exp_c))

            if candidates:
                w_c, w_l, w_k = spatial_weights
                c_vals = [c[2] for c in candidates]
                l_vals = [NODES[c[0]].latency_ms for c in candidates]
                k_vals = [NODES[c[0]].cost_per_gpu_hour for c in candidates]
                c_min, c_max = min(c_vals), max(c_vals)
                l_min, l_max = min(l_vals), max(l_vals)
                k_min, k_max = min(k_vals), max(k_vals)
                eps = 1e-6

                best_score = float("inf")
                node_idx = candidates[0][0]
                defer_hours = candidates[0][1]
                for n_idx, offset, exp_c in candidates:
                    nc = (exp_c - c_min) / (c_max - c_min + eps)
                    nl = (NODES[n_idx].latency_ms - l_min) / (l_max - l_min + eps)
                    nk = (NODES[n_idx].cost_per_gpu_hour - k_min) / (k_max - k_min + eps)
                    defer_pen = 0.02 * (offset / 24.0)
                    sc = w_c * nc + w_l * nl + w_k * nk + defer_pen
                    if sc < best_score:
                        best_score = sc
                        node_idx = n_idx
                        defer_hours = offset
            else:
                node_idx = select_node_spatial(job, t_arr, active_jobs, traces, spatial_weights=spatial_weights)
                defer_hours = 0

        elif strategy == "PPO RL Agent":
            obs = []
            for idx, n in enumerate(NODES):
                c_norm = min(1.0, traces[n.region][SEQ_LENGTH + t_idx] / 1000.0)
                ug = sum(g for et, g, _ in active_jobs[n.node_id] if et > t_arr)
                um = sum(m for et, _, m in active_jobs[n.node_id] if et > t_arr)
                fg = max(0, n.gpu_total - ug)
                fm = max(0.0, n.mem_total_gb - um)
                fc12 = forecasts[n.region][t_idx][:12]
                min_fc = min(1.0, float(np.min(fc12)) / 1000.0)
                hrs_to_min = float(np.argmin(fc12)) / 12.0
                obs.extend([c_norm, fg / n.gpu_total, fg / n.gpu_total, fm / n.mem_total_gb, min_fc, hrs_to_min])
            slack = job.deadline_hours - job.duration_hours
            obs.extend([
                min(1.0, slack / 24.0),
                min(1.0, job.duration_hours / 8.0),
                min(1.0, job.deadline_hours / 32.0),
                min(1.0, job.gpu_needed / 2.0),
                (job.arrival_hour % 24) / 24.0,
            ])
            obs_arr = np.array(obs, dtype=np.float32)

            # Action masking: filter invalid nodes/delays that violate hardware or deadline slack
            valid_mask = np.zeros(len(NODES) * 3, dtype=bool)
            for a_i in range(len(NODES) * 3):
                n_i = a_i // 3
                d_h = [0, 3, 6][a_i % 3]
                if NODES[n_i].gpu_total < job.gpu_needed or NODES[n_i].mem_total_gb < job.mem_needed_gb:
                    continue
                if d_h > 0 and (not job.can_temporally_shift or (d_h + job.duration_hours) > job.deadline_hours):
                    continue
                valid_mask[a_i] = True

            with torch.no_grad():
                obs_t = torch.as_tensor(obs_arr).unsqueeze(0)
                probs = ppo_model.policy.get_distribution(obs_t).distribution.probs.cpu().numpy()[0]
            if valid_mask.any():
                masked_probs = np.where(valid_mask, probs, -1.0)
                action = int(np.argmax(masked_probs))
            else:
                action, _ = ppo_model.predict(obs_arr, deterministic=True)

            node_idx = int(action) // 3
            defer_idx = int(action) % 3
            defer_hours = [0, 3, 6][defer_idx] if job.can_temporally_shift else 0
            if NODES[node_idx].gpu_total < job.gpu_needed or NODES[node_idx].mem_total_gb < job.mem_needed_gb:
                node_idx = select_node_spatial(job, t_arr, active_jobs, traces, spatial_weights=spatial_weights)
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
        src_entry = [finish_time, job.gpu_needed, job.mem_needed_gb]
        active_jobs[node.node_id].append(src_entry)

        if strategy in ("Deadline-Aware Combined", "Joint Spatio-Temporal", "Joint + Local Preemption"):
            reservation_table.reserve(
                job_id=str(job.job_id),
                node=edge_node_states[node_idx],
                start_slot=int(round(actual_start)),
                duration_hours=job.duration_hours,
                gpu_demand=job.gpu_needed,
                ram_demand_gb=job.mem_needed_gb,
            )

        # Compute hourly integrated carbon emissions & simulated compute cost
        job_carbon = 0.0
        job_pue_carbon = 0.0
        job_cost_usd = 0.0
        cur_node_idx = node_idx
        steps = max(1, int(math.ceil(job.duration_hours)))
        dt = job.duration_hours / steps
        migrated = False
        preempted_once = False
        local_pause_hrs = 0.0
        start_c = traces[NODES[cur_node_idx].region][SEQ_LENGTH + min(int(actual_start), traces[NODES[0].region].shape[0] - SEQ_LENGTH - 1)]

        for s in range(steps):
            h_cur = min(int(actual_start + local_pause_hrs + s * dt), traces[NODES[0].region].shape[0] - SEQ_LENGTH - 1)
            c_cur = traces[NODES[cur_node_idx].region][SEQ_LENGTH + h_cur]

            # Local Pause/Resume on carbon spike (zero network transfer)
            if (
                strategy == "Joint + Local Preemption"
                and job.supports_checkpoint
                and not preempted_once
                and s == steps // 2
                and c_cur > start_c * 1.25
            ):
                rem_exec = (steps - s) * dt
                rem_slack = (t_arr + job.deadline_hours) - (actual_start + local_pause_hrs + s * dt + rem_exec)
                if rem_slack >= 2.0:
                    fc_local = forecasts[NODES[cur_node_idx].region][min(h_cur, sim_hours - 1)]
                    max_p = min(int(math.floor(rem_slack - 0.5)), len(fc_local) - 1, 6)
                    best_p = 0
                    best_fc = c_cur
                    for p_off in range(1, max_p + 1):
                        if fc_local[p_off] < best_fc:
                            best_fc = fc_local[p_off]
                            best_p = p_off
                    if best_p > 0 and best_fc <= c_cur * 0.8:
                        pause_overhead_hrs = 2.0 / 60.0  # 2 min local checkpoint/resume
                        local_pause_hrs += best_p + pause_overhead_hrs
                        finish_time += best_p + pause_overhead_hrs
                        preempted_once = True
                        h_cur = min(int(actual_start + local_pause_hrs + s * dt), traces[NODES[0].region].shape[0] - SEQ_LENGTH - 1)
                        c_cur = traces[NODES[cur_node_idx].region][SEQ_LENGTH + h_cur]

            if strategy == "Combined + Migration" and job.supports_checkpoint and not migrated and s == steps // 2:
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
                    overhead_hrs = (10.0 + (job.model_size_gb * 1024.0 * 8.0 / NODES[best_alt].bandwidth_mbps) / 60.0) / 60.0
                    # Count carbon emitted during checkpoint/transfer overhead on source node
                    ov_c = c_cur * job.power_kw * overhead_hrs
                    job_carbon += ov_c
                    job_pue_carbon += ov_c * REGION_PUE[NODES[cur_node_idx].region]
                    # Free source node after migration handoff and reserve target node
                    src_entry[0] = actual_start + s * dt + overhead_hrs
                    finish_time += overhead_hrs
                    cur_node_idx = best_alt
                    c_cur = best_c
                    migrated = True
                    migrations_count += 1
                    active_jobs[NODES[best_alt].node_id].append([finish_time, job.gpu_needed, job.mem_needed_gb])

            step_c = c_cur * job.power_kw * dt
            job_carbon += step_c
            job_pue_carbon += step_c * REGION_PUE[NODES[cur_node_idx].region]
            job_cost_usd += NODES[cur_node_idx].cost_per_gpu_hour * job.gpu_needed * dt

        total_carbon_g += job_carbon
        total_pue_carbon_g += job_pue_carbon
        total_compute_cost_usd += job_cost_usd

        comp_time = finish_time - t_arr
        completion_times.append(comp_time)
        is_unfinished = finish_time > sim_hours
        if is_unfinished:
            unfinished_jobs += 1
        if comp_time > job.deadline_hours or is_unfinished:
            deadline_violations += 1
        if finish_time > max_finish_time:
            max_finish_time = finish_time

    return {
        "strategy": strategy,
        "total_carbon_kg": round(total_carbon_g / 1000.0, 3),
        "pue_adjusted_carbon_kg": round(total_pue_carbon_g / 1000.0, 3),
        "total_carbon_g": round(total_carbon_g, 1),
        "deadline_violations": deadline_violations,
        "violation_rate_pct": round(100.0 * deadline_violations / len(jobs), 2),
        "unfinished_jobs": unfinished_jobs,
        "throughput_jobs_per_hr": round(len(jobs) / max(1e-6, max_finish_time), 3),
        "makespan_hr": round(max_finish_time, 2),
        "avg_completion_time_hr": round(float(np.mean(completion_times)), 3),
        "p95_completion_time_hr": round(float(np.percentile(completion_times, 95)), 3),
        "simulated_compute_cost_usd": round(total_compute_cost_usd, 2),
        "avg_sched_overhead_ms": round(float(np.mean(decision_latencies_ms)), 3),
        "migrations": migrations_count,
    }
