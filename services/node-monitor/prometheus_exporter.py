import time
import logging
import os
import redis
import json
from prometheus_client import start_http_server, Gauge, Counter

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Metrics
METRIC_CARBON = Gauge("edge_node_carbon_intensity", "Carbon Intensity", ["node_id", "region"])
METRIC_GPU_AVAIL = Gauge("edge_node_gpu_available", "Available GPUs", ["node_id", "region"])
METRIC_CPU_AVAIL = Gauge("edge_node_cpu_available", "Available CPUs", ["node_id", "region"])
METRIC_MEM_AVAIL = Gauge("edge_node_memory_available", "Available Memory (GB)", ["node_id", "region"])
METRIC_JOBS_RUNNING = Gauge("edge_node_jobs_running", "Running Jobs", ["node_id", "region"])
METRIC_HEALTH = Gauge("edge_node_health", "Node Health (1=healthy, 0=offline)", ["node_id", "region"])

METRIC_TOTAL_CARBON_SAVED = Counter("scheduler_total_carbon_saved_grams", "Total Carbon Saved (g)")
METRIC_TOTAL_JOBS_SCHEDULED = Counter("scheduler_total_jobs_scheduled", "Total Jobs Scheduled")

def collect_metrics(r: redis.Redis):
    try:
        node_keys = r.keys("node:*")
        for key in node_keys:
            node_id = key.split(":")[1]
            data = r.hgetall(key)
            if not data:
                continue
                
            region = data.get("region", "unknown")
            
            carbon_val = float(data.get("carbon_intensity", 0.0))
            METRIC_CARBON.labels(node_id=node_id, region=region).set(carbon_val)
            
            METRIC_GPU_AVAIL.labels(node_id=node_id, region=region).set(float(data.get("gpu_available", 0)))
            METRIC_CPU_AVAIL.labels(node_id=node_id, region=region).set(float(data.get("cpu_available", 0)))
            METRIC_MEM_AVAIL.labels(node_id=node_id, region=region).set(float(data.get("memory_available_gb", 0.0)))
            
            try:
                jobs = json.loads(data.get("current_jobs", "[]"))
                METRIC_JOBS_RUNNING.labels(node_id=node_id, region=region).set(len(jobs))
            except:
                pass
                
            health = data.get("health_status", "offline")
            health_val = 1.0 if health == "healthy" else (0.5 if health == "degraded" else 0.0)
            METRIC_HEALTH.labels(node_id=node_id, region=region).set(health_val)
            
        job_keys = r.keys("job:*")
        total_saved = 0.0
        scheduled_count = 0
        for jk in job_keys:
            jdata = r.hgetall(jk)
            if jdata:
                total_saved += float(jdata.get("carbon_saved_grams", 0.0))
                if jdata.get("status") in ["running", "completed", "deferred"]:
                    scheduled_count += 1
        
        METRIC_TOTAL_CARBON_SAVED._value.set(total_saved)
        METRIC_TOTAL_JOBS_SCHEDULED._value.set(scheduled_count)
            
    except Exception as e:
        logger.error(f"Error collecting metrics: {e}")

def run():
    start_http_server(9090)
    logger.info("Started Prometheus exporter on port 9090")
    
    redis_host = os.environ.get('REDIS_HOST', 'localhost')
    r = redis.Redis(host=redis_host, port=6379, db=0, decode_responses=True, protocol=2)
    
    while True:
        collect_metrics(r)
        time.sleep(15)

if __name__ == "__main__":
    run()
