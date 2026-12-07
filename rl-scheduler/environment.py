import gymnasium as gym
from gymnasium import spaces
import numpy as np
import logging
from typing import Dict, Any, Tuple

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class CarbonSchedulerEnv(gym.Env):
    """
    Custom Environment that follows gymnasium interface.
    Simulates edge network scheduling to minimize carbon emissions.
    """
    def __init__(self):
        super(CarbonSchedulerEnv, self).__init__()
        
        self.regions = ['IN-SO', 'DK-DK1', 'IS', 'DE']
        self.num_nodes = len(self.regions)
        self.base_intensities = {
            'IN-SO': 620.0,
            'DK-DK1': 120.0,
            'IS': 18.0,
            'DE': 350.0
        }
        
        # State space: 
        # 4 nodes * [carbon_intensity, gpu_avail, cpu_avail, mem_avail] = 16
        # pending job: [deferability, duration, deadline_rem, gpu_needed] = 4
        # current_hour = 1
        # Total = 21 dimensions
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(21,), dtype=np.float32)
        
        # Action space: 4 nodes * 3 time options (now=0, defer 3h=1, defer 6h=2)
        self.action_space = spaces.Discrete(self.num_nodes * 3)
        
        # Reward weights
        self.alpha = 1.0   # Carbon penalty
        self.beta = 10.0   # Deadline violation penalty
        self.gamma = 0.5   # Throughput reward
        self.delta = 0.1   # Defer penalty
        
        self.max_steps = 50
        self.power_kw = 0.3 # Average job power consumption
        
        self.reset()
        
    def reset(self, seed=None, options=None) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        
        self.current_step = 0
        self.current_hour = 0
        
        # Initialize node resources [0.0 to 1.0]
        self.node_resources = {
            region: {'gpu': 1.0, 'cpu': 1.0, 'mem': 1.0} for region in self.regions
        }
        
        self._refresh_carbon_forecasts()
        self._generate_random_job()
        
        return self._get_observation(), {}
        
    def _refresh_carbon_forecasts(self):
        self.carbon_forecasts = {}
        for region, base in self.base_intensities.items():
            forecast = []
            for i in range(24):
                h = (self.current_hour + i) % 24
                val = base - np.cos((h - 12) * 2 * np.pi / 24) * 0.3 * base
                val += self.np_random.normal(0, 0.05 * base)
                forecast.append(max(0.0, val))
            self.carbon_forecasts[region] = forecast
            
    def _update_carbon(self, hours_passed: int):
        self.current_hour = (self.current_hour + hours_passed) % 24
        self._refresh_carbon_forecasts()
        
    def _generate_random_job(self):
        # duration (0.5-8h) normalized to (0-1) where max is 8
        duration = self.np_random.uniform(0.5, 8.0)
        
        # deadline (2-48h) normalized to (0-1) where max is 48
        deadline = self.np_random.uniform(duration + 1.0, 48.0)
        
        deferability = min(1.0, (deadline - duration) / 48.0)
        
        self.current_job = {
            'duration': duration,
            'duration_norm': duration / 8.0,
            'deadline_remaining': deadline,
            'deadline_norm': deadline / 48.0,
            'deferability': deferability,
            'gpu_needed': self.np_random.choice([0.0, 1.0])
        }
        
    def _get_observation(self) -> np.ndarray:
        obs = []
        # Node states
        for region in self.regions:
            # Normalize carbon: assuming max ~1000
            carbon_norm = min(1.0, self.carbon_forecasts[region][0] / 1000.0)
            res = self.node_resources[region]
            obs.extend([carbon_norm, res['gpu'], res['cpu'], res['mem']])
            
        # Job state
        obs.extend([
            self.current_job['deferability'],
            self.current_job['duration_norm'],
            self.current_job['deadline_norm'],
            self.current_job['gpu_needed']
        ])
        
        # Time state
        obs.append(self.current_hour / 24.0)
        
        return np.array(obs, dtype=np.float32)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        # Decode action
        target_node_idx = action // 3
        defer_idx = action % 3
        
        target_region = self.regions[target_node_idx]
        defer_hours_map = {0: 0, 1: 3, 2: 6}
        defer_hours = defer_hours_map[defer_idx]
        
        if defer_hours > 0:
            self._update_carbon(defer_hours)
            
        # Calculate carbon emitted (using forecast for the first hour of execution)
        carbon_intensity = self.carbon_forecasts[target_region][0]
        duration = self.current_job['duration']
        carbon_emitted = carbon_intensity * duration * self.power_kw
        
        reward = 0.0
        info = {'deadline_violated': False, 'carbon_emitted': carbon_emitted}
        
        # Capacity check (Simplified: assume taking action means checking if GPU is available when needed)
        gpu_avail = self.node_resources[target_region]['gpu']
        gpu_needed = self.current_job['gpu_needed']
        
        if gpu_needed > 0 and gpu_avail < 0.5:
            # Capacity penalty
            reward -= 5.0
        else:
            # Job is scheduled
            reward += self.gamma * 1.0  # Throughput
            
            # Deadline check
            deadline_remaining = self.current_job['deadline_remaining'] - defer_hours
            if deadline_remaining < duration:
                reward -= self.beta * 1.0 # Deadline violation penalty
                info['deadline_violated'] = True
                
            # Carbon penalty
            # Normalize carbon emitted for reward calculation (~ max 3000g)
            reward -= self.alpha * (carbon_emitted / 3000.0)
            
            # Defer penalty
            if defer_hours > 0:
                reward -= self.delta * defer_hours
                
        self.current_step += 1
        done = self.current_step >= self.max_steps
        
        self._generate_random_job()
        
        return self._get_observation(), float(reward), done, False, info
