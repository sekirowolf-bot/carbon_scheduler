import logging
from typing import List, Dict, Optional

from .models import MLJob, JobProfile, EdgeNodeState, CarbonData

logger = logging.getLogger(__name__)

class SpatialShifter:
    async def select_node(
        self, 
        job: MLJob, 
        profile: JobProfile, 
        nodes: List[EdgeNodeState], 
        carbon_data: Dict[str, CarbonData],
        weights: tuple[float, float, float] = (0.6, 0.2, 0.2),
    ) -> Optional[str]:
        logger.info(f"Attempting spatial shift for job {job.job_id}")
        
        # Filter viable nodes
        viable_nodes = []
        for node in nodes:
            if node.health_status != 'healthy':
                continue
            if node.gpu_available < job.gpu_count_needed:
                continue
            if node.memory_available_gb < job.memory_needed_gb:
                continue
            # Basic hardware compatibility check
            if profile.preferred_hardware.lower() not in node.node_id.lower() and profile.preferred_hardware:
                 # Real logic might be more complex
                 pass 
            viable_nodes.append(node)
            
        if not viable_nodes:
            logger.warning(f"No viable nodes found for job {job.job_id}")
            return None
            
        # Update node carbon intensities from latest data
        for node in viable_nodes:
            if node.region in carbon_data:
                node.carbon_intensity = carbon_data[node.region].current_intensity

        # Scoring
        # Find min/max for normalization
        c_min = min(n.carbon_intensity for n in viable_nodes)
        c_max = max(n.carbon_intensity for n in viable_nodes)
        
        # Mocking latency for now (in a real system, this would come from network metrics)
        # Assuming all nodes have similar latency for simplification, or using a dummy property
        l_min, l_max = 10, 100 
        
        cost_min = min(n.cost_per_gpu_hour for n in viable_nodes)
        cost_max = max(n.cost_per_gpu_hour for n in viable_nodes)
        
        epsilon = 1e-6
        
        best_node = None
        min_score = float('inf')
        
        rankings = []
        
        for node in viable_nodes:
            norm_c = (node.carbon_intensity - c_min) / (c_max - c_min + epsilon)
            
            # Dummy latency normalized (say, 50ms for all)
            norm_l = (50 - l_min) / (l_max - l_min + epsilon) 
            
            norm_cost = (node.cost_per_gpu_hour - cost_min) / (cost_max - cost_min + epsilon)
            
            w_c, w_l, w_k = weights
            score = w_c * norm_c + w_l * norm_l + w_k * norm_cost
            rankings.append({"node_id": node.node_id, "score": score, "carbon": node.carbon_intensity})
            
            if score < min_score:
                min_score = score
                best_node = node.node_id
                
        # Sort rankings for logging
        rankings.sort(key=lambda x: x["score"])
        logger.info(f"Node rankings for job {job.job_id}: {rankings}")
        
        return best_node
