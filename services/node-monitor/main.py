import asyncio
import logging
import os
import yaml
import json
import httpx
import redis.asyncio as redis
import time
from datetime import datetime

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

async def load_config(path=None):
    if path is None:
        path = os.environ.get("CONFIG_PATH", "/app/configs/nodes.yaml")
        if not os.path.exists(path):
            fallback = os.path.join(os.path.dirname(__file__), "..", "..", "configs", "nodes.yaml")
            if os.path.exists(fallback):
                path = os.path.abspath(fallback)
    try:
        with open(path, 'r') as f:
            return yaml.safe_load(f)
    except Exception as e:
        logger.error(f"Failed to load config from {path}: {e}")
        return {
            "nodes": [
                {"id": "edge-south-india", "endpoint": "http://localhost:8001"},
                {"id": "edge-denmark", "endpoint": "http://localhost:8002"},
                {"id": "edge-iceland", "endpoint": "http://localhost:8003"},
                {"id": "edge-germany", "endpoint": "http://localhost:8004"},
            ]
        }

async def poll_node(client: httpx.AsyncClient, r: redis.Redis, node: dict):
    node_id = node['id']
    endpoint = node['endpoint']
    # Inside Docker, "localhost" is the container itself; nodes are reachable by service name.
    if os.environ.get("NODE_HOST_FROM_ID") == "1":
        port = endpoint.rsplit(":", 1)[-1]
        endpoint = f"http://{node_id}:{port}"
    
    try:
        response = await client.get(f"{endpoint}/status", timeout=5.0)
        response.raise_for_status()
        data = response.json()
        
        carbon_intensity = data.get('carbon_intensity', 0.0)
        cached = await r.get(f"carbon_intensity:{data.get('region', 'unknown')}")
        if cached:
            try:
                carbon_intensity = float(json.loads(cached).get('current_intensity', carbon_intensity))
            except Exception:
                pass
        
        node_status = {
            "region": data.get("region", "unknown"),
            "carbon_intensity": carbon_intensity,
            "gpu_available": data.get("gpu_available", 0),
            "cpu_available": data.get("cpu_available", 0),
            "memory_available_gb": data.get("memory_available_gb", 0.0),
            "current_jobs": json.dumps(data.get("current_jobs", [])),
            "health_status": "healthy",
            "cost_per_gpu_hour": data.get("cost_per_gpu_hour", 1.0),
            "last_seen": datetime.utcnow().isoformat()
        }
        
        for k, v in node_status.items():
            await r.hset(f"node:{node_id}", k, v)
        logger.debug(f"Updated status for node {node_id}")
        
    except httpx.RequestError as e:
        logger.warning(f"Node {node_id} is offline or unreachable: {e}")
        await r.hset(f"node:{node_id}", "health_status", "offline")
        await r.hset(f"node:{node_id}", "last_seen", datetime.utcnow().isoformat())

async def main():
    logger.info("Starting Node Monitor Service")
    config = await load_config()
    nodes = config.get("nodes", [])
    
    redis_host = os.environ.get('REDIS_HOST', 'redis')
    r = redis.Redis(host=redis_host, port=6379, db=0, decode_responses=True, protocol=2)
    
    async with httpx.AsyncClient() as client:
        while True:
            tasks = [poll_node(client, r, node) for node in nodes]
            await asyncio.gather(*tasks)
            await asyncio.sleep(10)

def _run_exporter():
    """Expose Redis node state to Prometheus on :9090 (was never started before)."""
    import prometheus_exporter as exporter
    exporter.run()

if __name__ == "__main__":
    import threading
    threading.Thread(target=_run_exporter, daemon=True).start()
    asyncio.run(main())
