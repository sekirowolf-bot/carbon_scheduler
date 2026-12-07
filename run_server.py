import os
import sys
import time
import uuid
import math
import asyncio
import logging
from datetime import datetime, timezone, timedelta
from typing import List, Dict, Any, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Request, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger("CarbonSchedulerServer")

# =====================================================================
# DATA MODELS
# =====================================================================
class JobSubmitRequest(BaseModel):
    type: str = Field(default="training", description="training/inference/fine-tuning/preprocessing")
    model: str = Field(default="BERT-base")
    size_gb: float = Field(default=0.4)
    urgency: str = Field(default="batch", description="realtime/interactive/batch/background")
    deadline_hours: float = Field(default=24.0)
    estimated_duration_hours: float = Field(default=4.0)
    gpu_requirements: str = Field(default="T4")
    supports_checkpoint: bool = Field(default=True)

# =====================================================================
# STATE & SIMULATED EDGE NODES
# =====================================================================
EDGE_NODES = {
    "IN-SO": {
        "id": "IN-SO",
        "name": "edge-south-india",
        "region": "South India (Chennai)",
        "base_carbon": 620.0,
        "current_carbon": 620.0,
        "renewable_pct": 22.0,
        "gpu_total": 2,
        "gpu_used": 0,
        "cpu_total": 8,
        "cpu_used": 0,
        "ram_gb_total": 32.0,
        "ram_gb_used": 0.0,
        "active_jobs": [],
        "status": "online",
        "cost_per_gpu_hr": 0.35
    },
    "DK-DK1": {
        "id": "DK-DK1",
        "name": "edge-denmark",
        "region": "Denmark (West)",
        "base_carbon": 120.0,
        "current_carbon": 120.0,
        "renewable_pct": 78.0,
        "gpu_total": 4,
        "gpu_used": 0,
        "cpu_total": 16,
        "cpu_used": 0,
        "ram_gb_total": 64.0,
        "ram_gb_used": 0.0,
        "active_jobs": [],
        "status": "online",
        "cost_per_gpu_hr": 1.20
    },
    "IS": {
        "id": "IS",
        "name": "edge-iceland",
        "region": "Iceland (Reykjavik)",
        "base_carbon": 18.0,
        "current_carbon": 18.0,
        "renewable_pct": 99.9,
        "gpu_total": 2,
        "gpu_used": 0,
        "cpu_total": 8,
        "cpu_used": 0,
        "ram_gb_total": 32.0,
        "ram_gb_used": 0.0,
        "active_jobs": [],
        "status": "online",
        "cost_per_gpu_hr": 0.50
    },
    "DE": {
        "id": "DE",
        "name": "edge-germany",
        "region": "Germany (Frankfurt)",
        "base_carbon": 350.0,
        "current_carbon": 350.0,
        "renewable_pct": 48.0,
        "gpu_total": 4,
        "gpu_used": 0,
        "cpu_total": 16,
        "cpu_used": 0,
        "ram_gb_total": 64.0,
        "ram_gb_used": 0.0,
        "active_jobs": [],
        "status": "online",
        "cost_per_gpu_hr": 1.50
    }
}

JOBS_DB: Dict[str, Dict[str, Any]] = {
    "job-bert-01": {
        "id": "job-bert-01",
        "type": "training",
        "model": "BERT-base",
        "size_gb": 0.4,
        "urgency": "batch",
        "deadline_hours": 24.0,
        "estimated_duration_hours": 4.0,
        "gpu_requirements": "T4",
        "status": "completed",
        "assigned_node_id": "IS",
        "node": "IS",
        "submitted_at": (datetime.now(timezone.utc) - timedelta(minutes=15)).isoformat(),
        "carbon_emitted": 21.6,
        "carbon_saved": 674.4,
        "scheduling_reason": "Spatially shifted to Iceland (18 gCO2/kWh)"
    },
    "job-resnet-02": {
        "id": "job-resnet-02",
        "type": "inference",
        "model": "ResNet-50",
        "size_gb": 0.1,
        "urgency": "realtime",
        "deadline_hours": 1.0,
        "estimated_duration_hours": 0.5,
        "gpu_requirements": "T4",
        "status": "completed",
        "assigned_node_id": "IS",
        "node": "IS",
        "submitted_at": (datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat(),
        "carbon_emitted": 2.7,
        "carbon_saved": 84.3,
        "scheduling_reason": "Immediate execution on Iceland edge cluster"
    },
    "job-gpt2-03": {
        "id": "job-gpt2-03",
        "type": "fine-tuning",
        "model": "GPT-2",
        "size_gb": 1.5,
        "urgency": "interactive",
        "deadline_hours": 12.0,
        "estimated_duration_hours": 6.0,
        "gpu_requirements": "A100",
        "status": "running",
        "assigned_node_id": "DK-DK1",
        "node": "DK-DK1",
        "submitted_at": (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat(),
        "carbon_emitted": 162.0,
        "carbon_saved": 882.0,
        "scheduling_reason": "Assigned to Denmark wind grid (120 gCO2/kWh)"
    }
}
TOTAL_CARBON_SAVED_GRAMS = 1640.7
TOTAL_CARBON_EMITTED_GRAMS = 186.3

# =====================================================================
# CARBON UPDATE & GRID DYNAMICS LOOP
# =====================================================================
def update_grid_carbon():
    """Computes realistic diurnal carbon variations (e.g. South India solar dip)."""
    now = datetime.now()
    hour = now.hour + now.minute / 60.0

    # South India (IN-SO): Coal base ~650, drops to ~460 during midday solar peak (10:00 - 15:00)
    solar_factor = math.exp(-((hour - 12.5) ** 2) / (2 * (2.8 ** 2)))
    EDGE_NODES["IN-SO"]["current_carbon"] = round(650.0 - 190.0 * solar_factor + (math.sin(time.time() / 10) * 5), 1)
    EDGE_NODES["IN-SO"]["renewable_pct"] = round(18.0 + 24.0 * solar_factor, 1)

    # Denmark (DK-DK1): Wind power fluctuation
    wind_factor = math.sin((hour + 4) * math.pi / 12)
    EDGE_NODES["DK-DK1"]["current_carbon"] = round(120.0 + 35.0 * wind_factor + (math.cos(time.time() / 12) * 4), 1)
    EDGE_NODES["DK-DK1"]["renewable_pct"] = round(75.0 + 15.0 * wind_factor, 1)

    # Iceland (IS): Geothermal / Hydro constant clean baseline
    EDGE_NODES["IS"]["current_carbon"] = round(18.0 + (math.sin(time.time() / 20) * 1.5), 1)
    EDGE_NODES["IS"]["renewable_pct"] = 99.9

    # Germany (DE): Industrial grid mix
    de_solar = math.exp(-((hour - 13.0) ** 2) / (2 * (3.5 ** 2)))
    EDGE_NODES["DE"]["current_carbon"] = round(370.0 - 80.0 * de_solar + (math.sin(time.time() / 15) * 6), 1)
    EDGE_NODES["DE"]["renewable_pct"] = round(45.0 + 12.0 * de_solar, 1)

# =====================================================================
# SCHEDULING ENGINE IMPLEMENTATION
# =====================================================================
class CarbonSchedulerEngine:
    @staticmethod
    def profile_job(job: Dict[str, Any]) -> Dict[str, Any]:
        urgency = job.get("urgency", "batch")
        urgency_scores = {"realtime": 0, "interactive": 25, "batch": 65, "background": 90}
        deferability = urgency_scores.get(urgency, 50)
        
        if job.get("supports_checkpoint", True):
            deferability = min(100, deferability + 10)
            
        return {
            "deferability_score": deferability,
            "can_spatially_shift": job.get("size_gb", 1.0) < 5.0,
            "can_temporally_shift": deferability >= 40,
            "max_defer_hours": max(0, (job.get("deadline_hours", 24) - job.get("estimated_duration_hours", 4)) * 0.7)
        }

    @classmethod
    def schedule(cls, job: Dict[str, Any]) -> Dict[str, Any]:
        profile = cls.profile_job(job)
        update_grid_carbon()
        
        # 1. Filter viable nodes
        candidates = []
        for nid, node in EDGE_NODES.items():
            if node["status"] == "online":
                candidates.append(node)
                
        if not candidates:
            return {"decision": "defer", "node": None, "start_time": "none", "reason": "No healthy nodes"}

        # 2. Multi-Objective Scoring: 0.6 * Carbon + 0.2 * Latency + 0.2 * Cost
        min_c = min(n["current_carbon"] for n in candidates)
        max_c = max(n["current_carbon"] for n in candidates) + 1e-5
        
        scored_nodes = []
        for n in candidates:
            norm_carbon = (n["current_carbon"] - min_c) / (max_c - min_c)
            norm_cost = n["cost_per_gpu_hr"] / 2.0
            norm_latency = 0.1 if n["id"] == "IN-SO" else 0.4 # Prefer local edge if close
            
            total_score = 0.6 * norm_carbon + 0.2 * norm_latency + 0.2 * norm_cost
            scored_nodes.append((total_score, n))
            
        scored_nodes.sort(key=lambda x: x[0])
        best_node = scored_nodes[0][1]
        
        # 3. Temporal Shifting Check
        decision_type = "spatial_shift"
        scheduled_start = datetime.now(timezone.utc)
        
        if profile["can_temporally_shift"] and profile["max_defer_hours"] > 2:
            # If target node has high carbon now but forecast drops, defer
            if best_node["id"] == "IN-SO" and best_node["current_carbon"] > 550:
                decision_type = "temporal_shift"
                scheduled_start = datetime.now(timezone.utc) + timedelta(hours=3)
                reason = "Deferred to solar peak window in South India"
            else:
                reason = f"Dispatched to greenest viable node: {best_node['name']} ({best_node['current_carbon']} gCO2/kWh)"
        else:
            reason = f"Immediate execution on {best_node['name']} (SLA-priority)"

        # 4. Carbon Savings Calculation
        # Baseline = running on average dirty grid (~580 gCO2) immediately
        duration = job.get("estimated_duration_hours", 4.0)
        baseline_carbon = 580.0 * 0.3 * duration # 0.3 kW compute power
        actual_carbon = best_node["current_carbon"] * 0.3 * duration
        saved_carbon = max(0.0, baseline_carbon - actual_carbon)

        return {
            "decision": decision_type,
            "target_node_id": best_node["id"],
            "target_node_name": best_node["name"],
            "scheduled_start": scheduled_start.isoformat(),
            "carbon_intensity": best_node["current_carbon"],
            "carbon_emitted_grams": round(actual_carbon, 1),
            "carbon_saved_grams": round(saved_carbon, 1),
            "reason": reason
        }

# =====================================================================
# BACKGROUND ASYNC JOB EXECUTION WORKER
# =====================================================================
async def execute_job_simulation(job_id: str):
    """Simulates job execution life-cycle on the assigned edge node."""
    job = JOBS_DB.get(job_id)
    if not job:
        return

    node_id = job.get("assigned_node_id")
    if not node_id or node_id not in EDGE_NODES:
        return

    node = EDGE_NODES[node_id]
    
    # 1. Mark as Running & Allocate node resources
    job["status"] = "running"
    node["gpu_used"] = min(node["gpu_total"], node["gpu_used"] + 1)
    node["cpu_used"] = min(node["cpu_total"], node["cpu_used"] + 2)
    node["active_jobs"].append(job_id)
    logger.info(f"[STARTED] Job [{job_id[:8]}] ({job['model']}) on [{node['name']}].")

    # 2. Simulate run time (scaled: 1 hour in reality = 4 seconds in demo)
    duration_secs = max(3.0, job.get("estimated_duration_hours", 4.0) * 1.5)
    await asyncio.sleep(duration_secs)

    # 3. Mark as Completed & Free resources
    job["status"] = "completed"
    node["gpu_used"] = max(0, node["gpu_used"] - 1)
    node["cpu_used"] = max(0, node["cpu_used"] - 2)
    if job_id in node["active_jobs"]:
        node["active_jobs"].remove(job_id)

    global TOTAL_CARBON_SAVED_GRAMS, TOTAL_CARBON_EMITTED_GRAMS
    TOTAL_CARBON_SAVED_GRAMS += job.get("carbon_saved", 0.0)
    TOTAL_CARBON_EMITTED_GRAMS += job.get("carbon_emitted", 0.0)
    
    logger.info(f"[DONE] Job [{job_id[:8]}] COMPLETED on [{node['name']}]. Saved {job.get('carbon_saved')}g CO2.")

# =====================================================================
# FASTAPI APPLICATION & ROUTES
# =====================================================================
app = FastAPI(
    title="Carbon-Aware ML Workload Scheduler",
    description="Real-Time Carbon-Aware ML Job Orchestration Platform for Distributed Edge Computing",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 1. Job Submission Endpoint
@app.post("/api/jobs")
async def submit_job(request: JobSubmitRequest, background_tasks: BackgroundTasks):
    job_id = str(uuid.uuid4())
    submitted_at = datetime.now(timezone.utc).isoformat()
    
    job_data = {
        "id": job_id,
        "type": request.type,
        "model": request.model,
        "size_gb": request.size_gb,
        "urgency": request.urgency,
        "deadline_hours": request.deadline_hours,
        "estimated_duration_hours": request.estimated_duration_hours,
        "gpu_requirements": request.gpu_requirements,
        "supports_checkpoint": request.supports_checkpoint,
        "status": "pending",
        "submitted_at": submitted_at
    }

    # Run Carbon-Aware Scheduling Engine
    decision = CarbonSchedulerEngine.schedule(job_data)
    
    job_data["assigned_node_id"] = decision["target_node_id"]
    job_data["node"] = decision["target_node_id"]
    job_data["scheduled_start"] = decision["scheduled_start"]
    job_data["carbon_emitted"] = decision["carbon_emitted_grams"]
    job_data["carbon_saved"] = decision["carbon_saved_grams"]
    job_data["scheduling_reason"] = decision["reason"]

    JOBS_DB[job_id] = job_data
    
    # Launch background worker execution
    background_tasks.add_task(execute_job_simulation, job_id)
    
    logger.info(f"New Job Submitted: {job_data['model']} ({job_data['type']}) -> Assigned to {job_data['node']}. Reason: {decision['reason']}")
    return job_data

# 2. List Jobs Endpoint
@app.get("/api/jobs")
async def list_jobs():
    return list(JOBS_DB.values())

# 3. Node Telemetry Endpoint (Formats for web app.js)
@app.get("/api/nodes")
async def get_nodes():
    update_grid_carbon()
    result = []
    for nid, n in EDGE_NODES.items():
        gpu_util = int((n["gpu_used"] / max(1, n["gpu_total"])) * 100)
        cpu_util = int((n["cpu_used"] / max(1, n["cpu_total"])) * 100)
        result.append({
            "id": n["id"],
            "name": n["name"],
            "region": n["region"],
            "carbon_intensity": n["current_carbon"],
            "renewable_pct": n["renewable_pct"],
            "gpu_util": gpu_util,
            "cpu_util": cpu_util,
            "jobs": len(n["active_jobs"]),
            "status": n["status"],
            "cost": n["cost_per_gpu_hr"]
        })
    return result

# 4. Carbon Telemetry Endpoint
@app.get("/api/carbon")
async def get_carbon():
    update_grid_carbon()
    return {nid: n["current_carbon"] for nid, n in EDGE_NODES.items()}

# 5. Dashboard Aggregated Statistics Endpoint
@app.get("/api/dashboard/stats")
async def get_dashboard_stats():
    update_grid_carbon()
    total_jobs = len(JOBS_DB)
    running_jobs = sum(1 for j in JOBS_DB.values() if j.get("status") == "running")
    active_nodes = sum(1 for n in EDGE_NODES.values() if n["status"] == "online")
    
    total_saved = sum(j.get("carbon_saved", 0.0) for j in JOBS_DB.values())
    total_emitted = sum(j.get("carbon_emitted", 0.0) for j in JOBS_DB.values())
    
    avg_reduction = 0.0
    if total_saved + total_emitted > 0:
        avg_reduction = round((total_saved / (total_saved + total_emitted)) * 100, 1)

    return {
        "total_jobs": total_jobs,
        "running_jobs": running_jobs,
        "carbon_saved": round(total_saved, 1),
        "total_carbon_emitted": round(total_emitted, 1),
        "active_nodes": active_nodes,
        "avg_reduction": avg_reduction
    }

# 5b. Prometheus metrics (so Grafana/Prometheus shows the same live data as the web dashboard)
@app.get("/metrics")
@app.get("/prometheus")
@app.get("/api/metrics")
async def prometheus_metrics():
    from fastapi.responses import PlainTextResponse
    update_grid_carbon()
    lines = []
    def gauge(name, help_text, rows):
        lines.append(f"# HELP {name} {help_text}")
        lines.append(f"# TYPE {name} gauge")
        for labels, value in rows:
            lines.append(f"{name}{{{labels}}} {value}" if labels else f"{name} {value}")
    def lbl(n):
        return f'node_id="{n["name"]}",region="{n["id"]}"'
    nodes = list(EDGE_NODES.values())
    gauge("edge_node_carbon_intensity", "Carbon intensity (gCO2/kWh)", [(lbl(n), n["current_carbon"]) for n in nodes])
    gauge("edge_node_renewable_pct", "Renewable share (%)", [(lbl(n), n["renewable_pct"]) for n in nodes])
    gauge("edge_node_gpu_utilization", "GPU utilization (%)", [(lbl(n), round(100 * n["gpu_used"] / max(1, n["gpu_total"]), 1)) for n in nodes])
    gauge("edge_node_jobs_running", "Running jobs", [(lbl(n), len(n["active_jobs"])) for n in nodes])
    gauge("edge_node_health", "Node health (1=online)", [(lbl(n), 1 if n["status"] == "online" else 0) for n in nodes])
    saved = sum(j.get("carbon_saved", 0.0) for j in JOBS_DB.values())
    emitted = sum(j.get("carbon_emitted", 0.0) for j in JOBS_DB.values())
    gauge("scheduler_total_carbon_saved_grams_total", "Total carbon saved (g)", [("", round(saved, 1))])
    gauge("scheduler_total_carbon_emitted_grams", "Total carbon emitted (g)", [("", round(emitted, 1))])
    gauge("scheduler_total_jobs", "Total jobs submitted", [("", len(JOBS_DB))])
    return PlainTextResponse("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")

# 6. Health check
@app.get("/api/health")
@app.get("/health")
async def health():
    return {"status": "healthy", "scheduler": "active", "timestamp": datetime.now(timezone.utc).isoformat()}

# =====================================================================
# SERVE DASHBOARD STATIC FILES
# =====================================================================
web_dir = os.path.join(os.path.dirname(__file__), "dashboard", "web")
if os.path.exists(web_dir):
    @app.get("/style.css")
    async def serve_css():
        return FileResponse(os.path.join(web_dir, "style.css"), media_type="text/css")

    @app.get("/app.js")
    async def serve_js():
        return FileResponse(os.path.join(web_dir, "app.js"), media_type="application/javascript")

    @app.get("/")
    async def serve_index():
        return FileResponse(os.path.join(web_dir, "index.html"), media_type="text/html")

# =====================================================================
# SERVER RUNNER
# =====================================================================
if __name__ == "__main__":
    import socket
    port = 8000
    print("=" * 65)
    print(" [CARBON-AWARE ML WORKLOAD SCHEDULER SYSTEM]")
    print("=" * 65)
    print(f" * Web Dashboard:       http://localhost:{port}/")
    print(f" * Health Check:        http://localhost:{port}/api/health (or /health)")
    print(f" * Prometheus Metrics:  http://localhost:{port}/metrics (or /prometheus)")
    print(f" * Interactive Docs:    http://localhost:{port}/docs")
    print(f" * Active Regions:      IN-SO (South India), DK-DK1, IS, DE")
    print("=" * 65)
    print("Press CTRL+C to stop the server.\n")

    # Create dual-stack socket (IPv6 + IPv4) so 'localhost' and '127.0.0.1' both respond instantly on Windows
    try:
        sock = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        sock.bind(('::', port))
        sock.listen(2048)
        config = uvicorn.Config(app=app, log_level="info")
        server = uvicorn.Server(config)
        server.run(sockets=[sock])
    except Exception as e:
        logger.warning(f"Dual-stack socket fallback to default host: {e}")
        uvicorn.run(app, host="0.0.0.0", port=port)
