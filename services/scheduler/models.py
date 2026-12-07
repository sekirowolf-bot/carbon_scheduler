from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime

class CarbonData(BaseModel):
    region: str
    current_intensity: float
    forecast: List[float] = Field(default_factory=list)
    renewable_pct: float
    timestamp: datetime
    is_fallback: bool = False

class EdgeNodeState(BaseModel):
    node_id: str
    region: str
    carbon_intensity: float
    renewable_pct: float
    cpu_available: float
    gpu_available: int
    memory_available_gb: float
    network_bandwidth_mbps: float
    current_jobs: List[str] = Field(default_factory=list)
    health_status: str
    cost_per_gpu_hour: float
    endpoint: str

class MLJob(BaseModel):
    job_id: str
    job_type: str
    model_name: str
    model_size_gb: float
    urgency: str
    deadline: datetime
    estimated_duration_hours: float
    gpu_requirements: str
    gpu_count_needed: int
    memory_needed_gb: float
    supports_checkpoint: bool
    status: str = "pending"
    assigned_node: Optional[str] = None
    scheduled_start: Optional[datetime] = None
    submitted_at: datetime
    carbon_emitted_grams: float = 0.0
    carbon_saved_grams: float = 0.0

class JobProfile(BaseModel):
    can_spatially_shift: bool
    can_temporally_shift: bool
    deferability_score: float
    max_defer_hours: float
    preferred_hardware: str

class SchedulingDecision(BaseModel):
    job_id: str
    decision_type: str
    target_node: str
    scheduled_start: datetime
    carbon_intensity_at_decision: float
    estimated_carbon: float
    naive_carbon: float
    reason: str
