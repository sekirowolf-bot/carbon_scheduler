import asyncio
import logging
import os
from datetime import datetime, timedelta, timezone
import yaml
import redis.asyncio as redis

from .models import MLJob, EdgeNodeState, SchedulingDecision
from .carbon_aggregator import CarbonSignalAggregator
from .job_profiler import JobProfiler
from .spatial_shifter import SpatialShifter
from .temporal_shifter import TemporalShifter, ResourceReservationTable
from .migration_manager import MigrationManager

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class CarbonAwareScheduler:
    def __init__(self):
        redis_host = os.environ.get('REDIS_HOST', 'redis')
        self.redis = redis.Redis(host=redis_host, port=6379, db=0, decode_responses=True, protocol=2)
        
        self.carbon_aggregator = CarbonSignalAggregator(self.redis)
        self.job_profiler = JobProfiler()
        self.spatial_shifter = SpatialShifter()
        self.temporal_shifter = TemporalShifter()
        self.reservation_table = ResourceReservationTable()
        self._epoch = datetime.now(timezone.utc)
        
        # Load static nodes
        self.nodes = self._load_nodes()
        self.migration_manager = MigrationManager(self.nodes, self.carbon_aggregator)

    def _load_nodes(self) -> list[EdgeNodeState]:
        try:
            config_path = os.environ.get("CONFIG_PATH", "/app/configs/nodes.yaml")
            if not os.path.exists(config_path):
                fallback = os.path.join(os.path.dirname(__file__), "..", "..", "configs", "nodes.yaml")
                if os.path.exists(fallback):
                    config_path = os.path.abspath(fallback)
            with open(config_path, "r") as f:
                data = yaml.safe_load(f)
                nodes = []
                for n in data.get("nodes", []):
                    hw = n.get("hardware", {})
                    net = n.get("network", {})
                    region = n.get("region", "unknown")
                    node = EdgeNodeState(
                        node_id=n.get("node_id", n.get("id", "unknown")),
                        region=region,
                        carbon_intensity=n.get("carbon_intensity", 500.0),
                        renewable_pct=n.get("renewable_pct", 20.0),
                        cpu_available=hw.get("cpu_cores", n.get("cpu_available", 8)),
                        gpu_available=hw.get("gpu_count", n.get("gpu_available", 2)),
                        memory_available_gb=hw.get("memory_gb", n.get("memory_available_gb", 32.0)),
                        network_bandwidth_mbps=net.get("bandwidth_mbps", n.get("network_bandwidth_mbps", 1000.0)),
                        health_status=n.get("health_status", "healthy"),
                        cost_per_gpu_hour=n.get("cost_per_gpu_hour", 1.0),
                        endpoint=n.get("endpoint", f"http://localhost:8001"),
                    )
                    nodes.append(node)
                return nodes
        except Exception as e:
            logger.warning(f"Failed to load nodes.yaml, using defaults: {e}")
            return [
                EdgeNodeState(node_id="edge-south-india", region="IN-SO", carbon_intensity=620, renewable_pct=30, cpu_available=8, gpu_available=2, memory_available_gb=32, network_bandwidth_mbps=1000, health_status="healthy", cost_per_gpu_hour=0.35, endpoint="http://localhost:8001"),
                EdgeNodeState(node_id="edge-denmark", region="DK-DK1", carbon_intensity=120, renewable_pct=80, cpu_available=16, gpu_available=4, memory_available_gb=64, network_bandwidth_mbps=10000, health_status="healthy", cost_per_gpu_hour=1.20, endpoint="http://localhost:8002"),
                EdgeNodeState(node_id="edge-iceland", region="IS", carbon_intensity=18, renewable_pct=99, cpu_available=8, gpu_available=2, memory_available_gb=32, network_bandwidth_mbps=1000, health_status="healthy", cost_per_gpu_hour=0.50, endpoint="http://localhost:8003"),
                EdgeNodeState(node_id="edge-germany", region="DE", carbon_intensity=350, renewable_pct=45, cpu_available=16, gpu_available=4, memory_available_gb=64, network_bandwidth_mbps=10000, health_status="healthy", cost_per_gpu_hour=1.50, endpoint="http://localhost:8004"),
            ]

    async def schedule_job(self, job: MLJob, current_time: datetime = None) -> SchedulingDecision:
        now = current_time or datetime.now(timezone.utc)
        base_slot = max(0, int((now - self._epoch).total_seconds() // 3600))
        profile = self.job_profiler.classify(job)
        carbon_data = await self.carbon_aggregator.get_all_regions()
        
        # Spatial Shifting
        target_node_id = await self.spatial_shifter.select_node(job, profile, self.nodes, carbon_data)
        
        if not target_node_id:
            return SchedulingDecision(
                job_id=job.job_id,
                decision_type="defer",
                target_node="none",
                scheduled_start=now,
                carbon_intensity_at_decision=0.0,
                estimated_carbon=0.0,
                naive_carbon=0.0,
                reason="No viable nodes available"
            )
            
        target_node = next(n for n in self.nodes if n.node_id == target_node_id)
        current_intensity = carbon_data[target_node.region].current_intensity
        power_kw = 0.3 * max(1, job.gpu_count_needed)
        naive_carbon = current_intensity * power_kw * job.estimated_duration_hours
        
        # Deadline-Aware & Reservation-Aware Temporal Shifting
        scheduled_start = None
        decision_type = "spatial_shift"
        reason = "Assigned to node with lowest viable cost function"
        chosen_offset = 0
        
        if profile.can_temporally_shift:
            optimal_time = await self.temporal_shifter.find_optimal_time(
                job,
                profile,
                target_node_id,
                target_node.region,
                self.carbon_aggregator,
                current_time=now,
                node=target_node,
                reservation_table=self.reservation_table,
                base_slot=base_slot,
            )
            if optimal_time:
                scheduled_start = optimal_time
                chosen_offset = max(0, int(round((optimal_time - now).total_seconds() / 3600.0)))
                decision_type = "temporal_shift"
                reason = "Deferred to greener feasible window with reserved capacity"
                
        if not scheduled_start:
            scheduled_start = now
            decision_type = "immediate" if decision_type != "spatial_shift" else "spatial_shift"
            # If immediate slot is already reserved, find earliest feasible slot on target_node
            while not self.reservation_table.can_reserve(
                target_node,
                base_slot + chosen_offset,
                job.estimated_duration_hours,
                job.gpu_count_needed,
                job.memory_needed_gb,
            ):
                chosen_offset += 1
                if chosen_offset > 48:
                    break
            if chosen_offset > 0:
                scheduled_start = now + timedelta(hours=chosen_offset)
                reason = "Queued to earliest feasible slot due to capacity reservation"

        self.reservation_table.reserve(
            job_id=job.job_id,
            node=target_node,
            start_slot=base_slot + chosen_offset,
            duration_hours=job.estimated_duration_hours,
            gpu_demand=job.gpu_count_needed,
            ram_demand_gb=job.memory_needed_gb,
        )

        # Estimate carbon using forecast for deferred windows when available
        est_intensity = current_intensity
        if chosen_offset > 0:
            fc = await self.carbon_aggregator.get_forecast(target_node.region, hours=24)
            dur_slots = max(1, int(round(job.estimated_duration_hours)))
            if fc and chosen_offset + dur_slots <= len(fc):
                window = fc[chosen_offset : chosen_offset + dur_slots]
                est_intensity = sum(window) / len(window)
        estimated_carbon = est_intensity * power_kw * job.estimated_duration_hours
        
        decision = SchedulingDecision(
            job_id=job.job_id,
            decision_type=decision_type,
            target_node=target_node_id,
            scheduled_start=scheduled_start,
            carbon_intensity_at_decision=current_intensity,
            estimated_carbon=estimated_carbon,
            naive_carbon=naive_carbon,
            reason=reason
        )
        
        logger.info(f"Scheduling decision for {job.job_id}: {decision}")
        return decision

    async def check_migrations(self):
        logger.info("Checking for potential migrations...")
        # In a real system, we'd fetch running jobs from DB/Redis
        # and evaluate them using self.migration_manager
        pass

    async def run(self):
        logger.info("Starting Carbon Aware Scheduler...")
        migration_task = asyncio.create_task(self._migration_loop())
        
        try:
            while True:
                # Simulating popping from redis queue
                # job_data = await self.redis.blpop("job_queue", timeout=10)
                try:
                    await self.carbon_aggregator.get_all_regions()  # refreshes Redis cache
                except Exception as e:
                    logger.warning(f"Carbon refresh failed: {e}")
                await asyncio.sleep(30)
        except asyncio.CancelledError:
            logger.info("Scheduler shutting down...")
            migration_task.cancel()

    async def _migration_loop(self):
        while True:
            await asyncio.sleep(300) # Every 5 minutes
            await self.check_migrations()

if __name__ == '__main__':
    scheduler = CarbonAwareScheduler()
    asyncio.run(scheduler.run())
