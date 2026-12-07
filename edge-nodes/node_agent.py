import os
import asyncio
import logging
import uuid
import time
from datetime import datetime
from typing import Dict, Any, List

from fastapi import FastAPI, HTTPException, Request
from prometheus_client import Gauge, Counter, generate_latest, CONTENT_TYPE_LATEST
from fastapi.responses import Response
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Edge Node Agent")

# Environment configs
NODE_ID = os.environ.get("NODE_ID", "node-local")
REGION = os.environ.get("REGION", "local")
CARBON_ZONE = os.environ.get("CARBON_ZONE", "local")
GPU_COUNT = int(os.environ.get("GPU_COUNT", 4))
CPU_CORES = int(os.environ.get("CPU_CORES", 32))
MEMORY_GB = float(os.environ.get("MEMORY_GB", 128.0))

# State
state = {
    "gpu_available": GPU_COUNT,
    "cpu_available": CPU_CORES,
    "memory_available_gb": MEMORY_GB,
    "running_jobs": {},
    "start_time": time.time()
}

# Metrics
METRIC_GPU_UTIL = Gauge("edge_node_gpu_utilization", "GPU Utilization", ["node_id"])
METRIC_CPU_UTIL = Gauge("edge_node_cpu_utilization", "CPU Utilization", ["node_id"])
METRIC_MEM_UTIL = Gauge("edge_node_memory_usage", "Memory Usage", ["node_id"])
METRIC_JOBS_RUNNING = Gauge("edge_node_jobs_running", "Running Jobs", ["node_id"])
METRIC_JOBS_COMPLETED = Counter("edge_node_jobs_completed_total", "Completed Jobs", ["node_id"])

def update_metrics():
    gpu_util = (GPU_COUNT - state["gpu_available"]) / GPU_COUNT if GPU_COUNT > 0 else 0
    cpu_util = (CPU_CORES - state["cpu_available"]) / CPU_CORES if CPU_CORES > 0 else 0
    mem_util = (MEMORY_GB - state["memory_available_gb"]) / MEMORY_GB if MEMORY_GB > 0 else 0
    
    METRIC_GPU_UTIL.labels(node_id=NODE_ID).set(gpu_util)
    METRIC_CPU_UTIL.labels(node_id=NODE_ID).set(cpu_util)
    METRIC_MEM_UTIL.labels(node_id=NODE_ID).set(mem_util)
    METRIC_JOBS_RUNNING.labels(node_id=NODE_ID).set(len(state["running_jobs"]))

class JobRequest(BaseModel):
    job_id: str
    job_type: str
    estimated_duration_hours: float
    gpu_needed: int
    memory_needed: float

async def simulate_job_execution(job_id: str, duration_hours: float, gpu_needed: int, memory_needed: float):
    # Scale: 1 hour = 30 seconds
    sleep_seconds = duration_hours * 30.0
    logger.info(f"[{NODE_ID}] Starting job {job_id} for simulated {sleep_seconds}s")
    
    try:
        await asyncio.sleep(sleep_seconds)
        logger.info(f"[{NODE_ID}] Job {job_id} completed successfully.")
    except asyncio.CancelledError:
        logger.info(f"[{NODE_ID}] Job {job_id} was cancelled or checkpointed.")
    finally:
        if job_id in state["running_jobs"]:
            del state["running_jobs"][job_id]
            state["gpu_available"] += gpu_needed
            state["memory_available_gb"] += memory_needed
            state["cpu_available"] += 2 # Assume 2 CPUs per job for simulation
            METRIC_JOBS_COMPLETED.labels(node_id=NODE_ID).inc()
            update_metrics()

@app.get("/status")
def get_status():
    update_metrics()
    return {
        "node_id": NODE_ID,
        "region": REGION,
        "carbon_zone": CARBON_ZONE,
        "health_status": "healthy",
        "uptime_seconds": time.time() - state["start_time"],
        "gpu_available": state["gpu_available"],
        "cpu_available": state["cpu_available"],
        "memory_available_gb": state["memory_available_gb"],
        "current_jobs": list(state["running_jobs"].keys()),
        "cost_per_gpu_hour": 1.5
    }

@app.post("/execute")
async def execute_job(req: JobRequest):
    if req.gpu_needed > state["gpu_available"] or req.memory_needed > state["memory_available_gb"]:
        raise HTTPException(status_code=400, detail="Insufficient resources")
        
    state["gpu_available"] -= req.gpu_needed
    state["memory_available_gb"] -= req.memory_needed
    state["cpu_available"] -= 2
    
    task = asyncio.create_task(
        simulate_job_execution(req.job_id, req.estimated_duration_hours, req.gpu_needed, req.memory_needed)
    )
    
    state["running_jobs"][req.job_id] = {
        "request": req.dict(),
        "start_time": time.time(),
        "task": task
    }
    
    update_metrics()
    return {"status": "accepted", "job_id": req.job_id}

@app.post("/checkpoint/{job_id}")
async def checkpoint_job(job_id: str):
    if job_id not in state["running_jobs"]:
        raise HTTPException(status_code=404, detail="Job not found")
        
    job_info = state["running_jobs"][job_id]
    job_info["task"].cancel()
    
    checkpoint_path = f"s3://checkpoints/{NODE_ID}/{job_id}_{int(time.time())}.pt"
    await asyncio.sleep(0.5)
    
    return {"status": "checkpointed", "checkpoint_path": checkpoint_path}

class ResumeRequest(BaseModel):
    job_id: str
    job_type: str
    estimated_duration_hours: float
    gpu_needed: int
    memory_needed: float
    checkpoint_path: str

@app.post("/resume")
async def resume_job(req: ResumeRequest):
    if req.gpu_needed > state["gpu_available"] or req.memory_needed > state["memory_available_gb"]:
        raise HTTPException(status_code=400, detail="Insufficient resources")
        
    state["gpu_available"] -= req.gpu_needed
    state["memory_available_gb"] -= req.memory_needed
    state["cpu_available"] -= 2
    
    task = asyncio.create_task(
        simulate_job_execution(req.job_id, req.estimated_duration_hours, req.gpu_needed, req.memory_needed)
    )
    
    state["running_jobs"][req.job_id] = {
        "request": {
            "job_id": req.job_id,
            "job_type": req.job_type,
            "estimated_duration_hours": req.estimated_duration_hours,
            "gpu_needed": req.gpu_needed,
            "memory_needed": req.memory_needed
        },
        "start_time": time.time(),
        "task": task,
        "resumed_from": req.checkpoint_path
    }
    
    update_metrics()
    return {"status": "resumed", "job_id": req.job_id}

@app.get("/metrics")
def metrics():
    update_metrics()
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
