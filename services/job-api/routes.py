import uuid
import json
import logging
from datetime import datetime, timedelta
from typing import List, Dict, Any

from fastapi import APIRouter, HTTPException, Depends
from models import (
    JobSubmitRequest, JobResponse, JobListResponse,
    NodeStatusResponse, CarbonResponse, DashboardStats
)

import redis
import os

logger = logging.getLogger(__name__)

router = APIRouter()

def get_redis():
    try:
        redis_host = os.environ.get('REDIS_HOST', 'redis')
        client = redis.Redis(host=redis_host, port=6379, db=0, decode_responses=True, protocol=2)
        return client
    except Exception as e:
        logger.error(f"Redis connection error: {e}")
        return None

@router.post("/api/jobs", response_model=JobResponse)
def submit_job(request: JobSubmitRequest):
    r = get_redis()
    if not r:
        raise HTTPException(status_code=500, detail="Database unavailable")
    
    job_id = str(uuid.uuid4())
    submitted_at = datetime.utcnow()
    deadline = submitted_at + timedelta(hours=request.deadline_hours)
    
    job_data = {
        "job_id": job_id,
        "status": "pending",
        "job_type": request.job_type,
        "model_name": request.model_name,
        "urgency": request.urgency,
        "deadline": deadline.isoformat(),
        "assigned_node": None,
        "scheduled_start": None,
        "submitted_at": submitted_at.isoformat(),
        "carbon_emitted_grams": 0.0,
        "carbon_saved_grams": 0.0,
        "estimated_duration_hours": request.estimated_duration_hours,
        "gpu_requirements": request.gpu_requirements,
        "gpu_count_needed": request.gpu_count_needed,
        "memory_needed_gb": request.memory_needed_gb,
        "supports_checkpoint": request.supports_checkpoint
    }
    
    try:
        for k, v in job_data.items():
            r.hset(f"job:{job_id}", k, v)
        r.rpush("pending_jobs", job_id)
    except Exception as e:
        logger.error(f"Failed to save job: {e}")
        raise HTTPException(status_code=500, detail="Failed to save job")
        
    return JobResponse(**job_data)

@router.get("/api/jobs", response_model=JobListResponse)
def list_jobs():
    r = get_redis()
    if not r:
        raise HTTPException(status_code=500, detail="Database unavailable")
    
    job_keys = r.keys("job:*")
    jobs = []
    for key in job_keys:
        job_data = r.hgetall(key)
        if job_data:
            jobs.append(JobResponse(**job_data))
            
    return JobListResponse(jobs=jobs, total_count=len(jobs))

@router.get("/api/jobs/{job_id}", response_model=JobResponse)
def get_job(job_id: str):
    r = get_redis()
    if not r:
        raise HTTPException(status_code=500, detail="Database unavailable")
        
    job_data = r.hgetall(f"job:{job_id}")
    if not job_data:
        raise HTTPException(status_code=404, detail="Job not found")
        
    return JobResponse(**job_data)

@router.delete("/api/jobs/{job_id}")
def cancel_job(job_id: str):
    r = get_redis()
    if not r:
        raise HTTPException(status_code=500, detail="Database unavailable")
        
    job_data = r.hgetall(f"job:{job_id}")
    if not job_data:
        raise HTTPException(status_code=404, detail="Job not found")
        
    if job_data.get("status") not in ["pending", "deferred"]:
        raise HTTPException(status_code=400, detail=f"Cannot cancel job in status {job_data.get('status')}")
        
    r.hset(f"job:{job_id}", "status", "cancelled")
    return {"message": "Job cancelled successfully"}

@router.get("/api/nodes", response_model=List[NodeStatusResponse])
def get_nodes():
    r = get_redis()
    if not r:
        raise HTTPException(status_code=500, detail="Database unavailable")
        
    node_keys = r.keys("node:*")
    nodes = []
    for key in node_keys:
        node_data = r.hgetall(key)
        if node_data:
            if "current_jobs" in node_data and isinstance(node_data["current_jobs"], str):
                try:
                    node_data["current_jobs"] = json.loads(node_data["current_jobs"])
                except:
                    node_data["current_jobs"] = []
            elif "current_jobs" not in node_data:
                node_data["current_jobs"] = []
                
            node_data["node_id"] = key.split(":")[1]
            node_data["gpu_available"] = int(node_data.get("gpu_available", 0))
            node_data["cpu_available"] = int(node_data.get("cpu_available", 0))
            node_data["memory_available_gb"] = float(node_data.get("memory_available_gb", 0.0))
            node_data["cost_per_gpu_hour"] = float(node_data.get("cost_per_gpu_hour", 0.0))
            if "carbon_intensity" in node_data:
                node_data["carbon_intensity"] = float(node_data["carbon_intensity"])
            if "renewable_pct" in node_data:
                node_data["renewable_pct"] = float(node_data["renewable_pct"])
                
            nodes.append(NodeStatusResponse(**node_data))
            
    return nodes

@router.get("/api/carbon", response_model=List[CarbonResponse])
def get_carbon_all():
    r = get_redis()
    if not r:
        raise HTTPException(status_code=500, detail="Database unavailable")
        
    carbon_keys = r.keys("carbon:*")
    carbons = []
    for key in carbon_keys:
        carbon_data = r.hgetall(key)
        if carbon_data:
            if "forecast" in carbon_data:
                try:
                    carbon_data["forecast"] = json.loads(carbon_data["forecast"])
                except:
                    carbon_data["forecast"] = []
            else:
                carbon_data["forecast"] = []
            
            carbon_data["carbon_intensity"] = float(carbon_data.get("carbon_intensity", 0.0))
            carbon_data["renewable_pct"] = float(carbon_data.get("renewable_pct", 0.0))
            
            carbons.append(CarbonResponse(**carbon_data))
            
    return carbons

@router.get("/api/carbon/{region}", response_model=CarbonResponse)
def get_carbon_region(region: str):
    r = get_redis()
    if not r:
        raise HTTPException(status_code=500, detail="Database unavailable")
        
    carbon_data = r.hgetall(f"carbon:{region}")
    if not carbon_data:
        raise HTTPException(status_code=404, detail="Region carbon data not found")
        
    if "forecast" in carbon_data:
        try:
            carbon_data["forecast"] = json.loads(carbon_data["forecast"])
        except:
            carbon_data["forecast"] = []
    else:
        carbon_data["forecast"] = []
        
    carbon_data["carbon_intensity"] = float(carbon_data.get("carbon_intensity", 0.0))
    carbon_data["renewable_pct"] = float(carbon_data.get("renewable_pct", 0.0))
    
    return CarbonResponse(**carbon_data)

@router.get("/api/dashboard/stats", response_model=DashboardStats)
def get_dashboard_stats():
    r = get_redis()
    if not r:
        raise HTTPException(status_code=500, detail="Database unavailable")
        
    job_keys = r.keys("job:*")
    total_jobs = len(job_keys)
    running_jobs = 0
    completed_jobs = 0
    deferred_jobs = 0
    total_emitted = 0.0
    total_saved = 0.0
    
    for key in job_keys:
        status = r.hget(key, "status")
        if status == "running":
            running_jobs += 1
        elif status == "completed":
            completed_jobs += 1
        elif status == "deferred":
            deferred_jobs += 1
            
        emitted = float(r.hget(key, "carbon_emitted_grams") or 0.0)
        saved = float(r.hget(key, "carbon_saved_grams") or 0.0)
        total_emitted += emitted
        total_saved += saved
        
    avg_reduction = 0.0
    if total_emitted + total_saved > 0:
        avg_reduction = (total_saved / (total_emitted + total_saved)) * 100.0
        
    node_keys = r.keys("node:*")
    greenest_node = None
    dirtiest_node = None
    min_carbon = float('inf')
    max_carbon = -1.0
    
    for key in node_keys:
        intensity_str = r.hget(key, "carbon_intensity")
        if intensity_str:
            intensity = float(intensity_str)
            node_id = key.split(":")[1]
            if intensity < min_carbon:
                min_carbon = intensity
                greenest_node = node_id
            if intensity > max_carbon:
                max_carbon = intensity
                dirtiest_node = node_id
                
    return DashboardStats(
        total_jobs=total_jobs,
        running_jobs=running_jobs,
        completed_jobs=completed_jobs,
        deferred_jobs=deferred_jobs,
        total_carbon_saved_grams=total_saved,
        total_carbon_emitted_grams=total_emitted,
        avg_carbon_reduction_pct=avg_reduction,
        greenest_node=greenest_node,
        dirtiest_node=dirtiest_node
    )

@router.get("/api/health")
def health_check():
    r = get_redis()
    if not r:
        return {"status": "unhealthy", "database": "disconnected"}
    try:
        r.ping()
        return {"status": "healthy", "database": "connected"}
    except Exception as e:
        return {"status": "unhealthy", "database": f"error: {str(e)}"}
