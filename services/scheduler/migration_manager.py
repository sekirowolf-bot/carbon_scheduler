import logging
import asyncio
from typing import List, Optional

from .models import MLJob, EdgeNodeState
from .carbon_aggregator import CarbonSignalAggregator

logger = logging.getLogger(__name__)

class MigrationManager:
    def __init__(self, nodes: List[EdgeNodeState], carbon_aggregator: CarbonSignalAggregator):
        self.nodes = nodes
        self.carbon_aggregator = carbon_aggregator

    async def should_migrate(self, job: MLJob, current_node: EdgeNodeState, all_nodes: List[EdgeNodeState]) -> Optional[str]:
        if not job.supports_checkpoint:
            return None
            
        # Get latest carbon intensities for all nodes
        carbon_data = await self.carbon_aggregator.get_all_regions()
        
        current_carbon = carbon_data[current_node.region].current_intensity
        
        best_node = None
        best_carbon = float('inf')
        
        for node in all_nodes:
            if node.node_id == current_node.node_id or node.health_status != 'healthy':
                continue
                
            if node.gpu_available >= job.gpu_count_needed and node.memory_available_gb >= job.memory_needed_gb:
                node_carbon = carbon_data[node.region].current_intensity
                if node_carbon < best_carbon:
                    best_carbon = node_carbon
                    best_node = node
                    
        if best_node is None:
            return None
            
        overhead_mins = self.estimate_migration_overhead(job.model_size_gb, best_node.network_bandwidth_mbps)
        
        # Check if migration condition is met (carbon diff > 40% and remaining time > overhead)
        # Assuming remaining time is at least a few hours for a migration to be worth it
        estimated_remaining_mins = (job.estimated_duration_hours * 60) * 0.5 # Simplified estimation
        
        if current_carbon > best_carbon * 1.4 and estimated_remaining_mins > overhead_mins:
            logger.info(f"Migration recommended for job {job.job_id} from {current_node.node_id} to {best_node.node_id}")
            return best_node.node_id
            
        return None

    async def migrate(self, job_id: str, source_node: str, target_node: str) -> bool:
        logger.info(f"Initiating migration for job {job_id} from {source_node} to {target_node}")
        
        # Log checkpointing
        logger.info(f"Checkpointing job {job_id} on {source_node}")
        await asyncio.sleep(1) # Simulate delay
        
        # Simulate transfer
        logger.info(f"Transferring state for job {job_id}")
        await asyncio.sleep(2) # Simulate delay
        
        # Log resume
        logger.info(f"Resuming job {job_id} on {target_node}")
        return True

    def estimate_migration_overhead(self, model_size_gb: float, bandwidth_mbps: float) -> float:
        # returns minutes
        # size in mb / bandwidth mbps = seconds
        # seconds / 60 = minutes
        # assume 10 mins base overhead
        transfer_seconds = (model_size_gb * 1024) / bandwidth_mbps
        return 10.0 + (transfer_seconds / 60.0)
