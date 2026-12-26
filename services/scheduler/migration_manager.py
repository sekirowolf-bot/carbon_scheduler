import logging
import asyncio
from datetime import datetime, timezone
from typing import Dict, List, Optional, Any

from .models import MLJob, EdgeNodeState
from .carbon_aggregator import CarbonSignalAggregator
from .temporal_shifter import ResourceReservationTable

logger = logging.getLogger(__name__)


class MigrationManager:
    def __init__(self, nodes: List[EdgeNodeState], carbon_aggregator: CarbonSignalAggregator):
        self.nodes = nodes
        self.carbon_aggregator = carbon_aggregator

    def evaluate_migration_feasibility(
        self,
        job: MLJob,
        current_node: EdgeNodeState,
        target_node: EdgeNodeState,
        current_carbon: float,
        target_carbon: float,
        current_time: Optional[datetime] = None,
        remaining_hours: Optional[float] = None,
        power_kw: Optional[float] = None,
        reservation_table: Optional[ResourceReservationTable] = None,
        target_slot: int = 0,
    ) -> Dict[str, Any]:
        """
        Evaluates whether migrating `job` from `current_node` to `target_node` is
        both deadline-feasible, capacity-feasible, and net carbon-beneficial after
        accounting for checkpoint, transfer, and restart overhead.
        """
        now = current_time or datetime.now(timezone.utc)
        rem_hours = (
            remaining_hours
            if remaining_hours is not None
            else job.estimated_duration_hours * 0.5
        )
        job_power_kw = power_kw if power_kw is not None else 0.3 * max(1, job.gpu_count_needed)

        if not job.supports_checkpoint:
            return {"feasible": False, "reason": "Job does not support checkpointing", "net_carbon_saved_g": 0.0}

        if target_node.node_id == current_node.node_id:
            return {"feasible": False, "reason": "Target node is identical to current node", "net_carbon_saved_g": 0.0}

        if target_node.health_status != "healthy":
            return {"feasible": False, "reason": "Target node is unhealthy", "net_carbon_saved_g": 0.0}

        if target_node.gpu_available < job.gpu_count_needed or target_node.memory_available_gb < job.memory_needed_gb:
            return {"feasible": False, "reason": "Target node lacks GPU or memory capacity", "net_carbon_saved_g": 0.0}

        overhead_mins = self.estimate_migration_overhead(job.model_size_gb, target_node.network_bandwidth_mbps)
        overhead_hours = overhead_mins / 60.0

        if reservation_table is not None:
            if not reservation_table.can_reserve(
                node=target_node,
                start_slot=target_slot,
                duration_hours=rem_hours + overhead_hours,
                gpu_demand=job.gpu_count_needed,
                ram_demand_gb=job.memory_needed_gb,
            ):
                return {"feasible": False, "reason": "Target node lacks future reserved capacity", "net_carbon_saved_g": 0.0}

        # Deadline-feasibility guard: checkpoint + transfer + restart + remaining work <= deadline
        deadline = job.deadline
        if deadline.tzinfo is None and now.tzinfo is not None:
            deadline = deadline.replace(tzinfo=now.tzinfo)
        elif deadline.tzinfo is not None and now.tzinfo is None:
            now = now.replace(tzinfo=deadline.tzinfo)
        time_until_deadline_hours = (deadline - now).total_seconds() / 3600.0
        total_needed_hours = overhead_hours + rem_hours

        if total_needed_hours > time_until_deadline_hours:
            return {
                "feasible": False,
                "reason": (
                    f"Migration + remaining runtime ({total_needed_hours:.2f}h) exceeds "
                    f"time until deadline ({time_until_deadline_hours:.2f}h)"
                ),
                "overhead_hours": overhead_hours,
                "net_carbon_saved_g": 0.0,
            }

        # Net carbon-benefit guard: gross savings on remaining execution minus migration energy overhead
        gross_savings_g = (current_carbon - target_carbon) * job_power_kw * rem_hours
        migration_energy_cost_g = current_carbon * job_power_kw * overhead_hours
        net_savings_g = gross_savings_g - migration_energy_cost_g

        if current_carbon <= target_carbon * 1.4 or net_savings_g <= 0.0:
            return {
                "feasible": False,
                "reason": (
                    f"Carbon benefit insufficient after overhead "
                    f"(net={net_savings_g:.2f}g, cur={current_carbon:.1f}, target={target_carbon:.1f})"
                ),
                "overhead_hours": overhead_hours,
                "net_carbon_saved_g": net_savings_g,
            }

        return {
            "feasible": True,
            "reason": "Feasible migration with positive net carbon savings",
            "overhead_hours": overhead_hours,
            "net_carbon_saved_g": net_savings_g,
        }

    async def should_migrate(
        self,
        job: MLJob,
        current_node: EdgeNodeState,
        all_nodes: List[EdgeNodeState],
        current_time: Optional[datetime] = None,
        remaining_hours: Optional[float] = None,
        reservation_table: Optional[ResourceReservationTable] = None,
        target_slot: int = 0,
    ) -> Optional[str]:
        if not job.supports_checkpoint:
            return None

        carbon_data = await self.carbon_aggregator.get_all_regions()
        current_carbon = carbon_data[current_node.region].current_intensity

        best_node: Optional[EdgeNodeState] = None
        best_net_savings = 0.0

        for node in all_nodes:
            target_carbon = carbon_data[node.region].current_intensity
            check = self.evaluate_migration_feasibility(
                job=job,
                current_node=current_node,
                target_node=node,
                current_carbon=current_carbon,
                target_carbon=target_carbon,
                current_time=current_time,
                remaining_hours=remaining_hours,
                reservation_table=reservation_table,
                target_slot=target_slot,
            )
            if check["feasible"] and check["net_carbon_saved_g"] > best_net_savings:
                best_net_savings = check["net_carbon_saved_g"]
                best_node = node

        if best_node is not None:
            logger.info(
                f"Migration recommended for job {job.job_id} from {current_node.node_id} "
                f"to {best_node.node_id} (net savings ~{best_net_savings:.1f}g CO2)"
            )
            return best_node.node_id

        return None

    async def migrate(self, job_id: str, source_node: str, target_node: str) -> bool:
        logger.info(f"Initiating migration for job {job_id} from {source_node} to {target_node}")

        # Log checkpointing
        logger.info(f"Checkpointing job {job_id} on {source_node}")
        await asyncio.sleep(1)  # Simulate delay

        # Simulate transfer
        logger.info(f"Transferring state for job {job_id}")
        await asyncio.sleep(2)  # Simulate delay

        # Log resume
        logger.info(f"Resuming job {job_id} on {target_node}")
        return True

    def estimate_migration_overhead(self, model_size_gb: float, bandwidth_mbps: float) -> float:
        """
        Estimates total migration overhead in minutes:
        checkpoint (5 min) + network transfer + restart (5 min).
        """
        safe_bw = max(1.0, bandwidth_mbps)
        transfer_seconds = (model_size_gb * 1024.0 * 8.0) / safe_bw
        return 10.0 + (transfer_seconds / 60.0)
