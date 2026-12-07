from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime

class JobSubmitRequest(BaseModel):
    job_type: str = Field(..., description="training/inference/fine-tuning/preprocessing")
    model_name: str
    model_size_gb: float
    urgency: str = Field(..., description="realtime/interactive/batch/background")
    deadline_hours: float = Field(..., description="hours from now")
    estimated_duration_hours: float
    gpu_requirements: str = Field(default="T4")
    gpu_count_needed: int = Field(default=1)
    memory_needed_gb: float = Field(default=8.0)
    supports_checkpoint: bool = Field(default=True)

class JobResponse(BaseModel):
    job_id: str
    status: str
    job_type: str
    model_name: str
    urgency: str
    deadline: str
    assigned_node: Optional[str] = None
    scheduled_start: Optional[str] = None
    submitted_at: str
    carbon_emitted_grams: float = 0.0
    carbon_saved_grams: float = 0.0

class JobListResponse(BaseModel):
    jobs: List[JobResponse]
    total_count: int

class NodeStatusResponse(BaseModel):
    node_id: str
    region: str
    location: Optional[str] = None
    carbon_intensity: Optional[float] = None
    renewable_pct: Optional[float] = None
    gpu_available: int
    cpu_available: int
    memory_available_gb: float
    current_jobs: List[str]
    health_status: str
    cost_per_gpu_hour: float

class CarbonResponse(BaseModel):
    region: str
    zone: str
    carbon_intensity: float
    renewable_pct: float
    forecast: List[float]
    timestamp: str

class DashboardStats(BaseModel):
    total_jobs: int
    running_jobs: int
    completed_jobs: int
    deferred_jobs: int
    total_carbon_saved_grams: float
    total_carbon_emitted_grams: float
    avg_carbon_reduction_pct: float
    greenest_node: Optional[str] = None
    dirtiest_node: Optional[str] = None
