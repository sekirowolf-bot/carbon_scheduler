import logging
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta, timezone

from .models import MLJob, JobProfile, EdgeNodeState
from .carbon_aggregator import CarbonSignalAggregator

logger = logging.getLogger(__name__)


@dataclass
class ResourceReservation:
    """Represents a future resource reservation on a specific node and time window."""
    job_id: str
    node_id: str
    start_slot: int
    duration_slots: int
    gpu_demand: int
    ram_demand_gb: float


class ResourceReservationTable:
    """
    Tracks per-slot GPU and RAM reservations across edge nodes so that
    deferred multi-hour jobs do not overcommit future node capacity.
    """

    def __init__(self):
        # Mapping: (node_id, slot_hour) -> {"gpu": int, "ram": float}
        self._slot_usage: Dict[Tuple[str, int], Dict[str, float]] = {}
        self._reservations: Dict[str, ResourceReservation] = {}

    def get_slot_usage(self, node_id: str, slot_hour: int) -> Tuple[int, float]:
        usage = self._slot_usage.get((node_id, slot_hour))
        if not usage:
            return 0, 0.0
        return int(usage["gpu"]), float(usage["ram"])

    def can_reserve(
        self,
        node: EdgeNodeState,
        start_slot: int,
        duration_hours: float,
        gpu_demand: int,
        ram_demand_gb: float,
    ) -> bool:
        """Checks whether all occupied hourly slots [start_slot, start_slot + dur) have capacity."""
        if node.health_status != "healthy":
            return False
        duration_slots = max(1, math.ceil(duration_hours))
        for offset in range(duration_slots):
            slot = start_slot + offset
            used_gpu, used_ram = self.get_slot_usage(node.node_id, slot)
            if used_gpu + gpu_demand > node.gpu_available:
                return False
            if used_ram + ram_demand_gb > node.memory_available_gb:
                return False
        return True

    def reserve(
        self,
        job_id: str,
        node: EdgeNodeState,
        start_slot: int,
        duration_hours: float,
        gpu_demand: int,
        ram_demand_gb: float,
    ) -> bool:
        """Reserves GPU and RAM across every hourly slot occupied by the job."""
        if not self.can_reserve(node, start_slot, duration_hours, gpu_demand, ram_demand_gb):
            return False

        duration_slots = max(1, math.ceil(duration_hours))
        for offset in range(duration_slots):
            slot = start_slot + offset
            key = (node.node_id, slot)
            if key not in self._slot_usage:
                self._slot_usage[key] = {"gpu": 0, "ram": 0.0}
            self._slot_usage[key]["gpu"] += gpu_demand
            self._slot_usage[key]["ram"] += ram_demand_gb

        self._reservations[job_id] = ResourceReservation(
            job_id=job_id,
            node_id=node.node_id,
            start_slot=start_slot,
            duration_slots=duration_slots,
            gpu_demand=gpu_demand,
            ram_demand_gb=ram_demand_gb,
        )
        return True

    def release(self, job_id: str) -> None:
        """Releases all slots held by a job (e.g., on completion or migration)."""
        res = self._reservations.pop(job_id, None)
        if not res:
            return
        for offset in range(res.duration_slots):
            key = (res.node_id, res.start_slot + offset)
            if key in self._slot_usage:
                self._slot_usage[key]["gpu"] = max(0, self._slot_usage[key]["gpu"] - res.gpu_demand)
                self._slot_usage[key]["ram"] = max(0.0, self._slot_usage[key]["ram"] - res.ram_demand_gb)
                if self._slot_usage[key]["gpu"] == 0 and self._slot_usage[key]["ram"] <= 1e-6:
                    del self._slot_usage[key]

    def get_reservation(self, job_id: str) -> Optional[ResourceReservation]:
        return self._reservations.get(job_id)


class TemporalShifter:
    @staticmethod
    def compute_deadline_slack_hours(
        job: MLJob,
        current_time: Optional[datetime] = None,
    ) -> float:
        """
        Computes remaining slack:
            slack = deadline - current_time - estimated_runtime
        """
        now = current_time or datetime.now(timezone.utc)
        deadline = job.deadline
        if deadline.tzinfo is None and now.tzinfo is not None:
            deadline = deadline.replace(tzinfo=now.tzinfo)
        elif deadline.tzinfo is not None and now.tzinfo is None:
            now = now.replace(tzinfo=deadline.tzinfo)
        remaining_hours = (deadline - now).total_seconds() / 3600.0
        return remaining_hours - job.estimated_duration_hours

    async def find_optimal_time(
        self,
        job: MLJob,
        profile: JobProfile,
        node_id: str,
        region: str,
        carbon_aggregator: CarbonSignalAggregator,
        current_time: Optional[datetime] = None,
        node: Optional[EdgeNodeState] = None,
        reservation_table: Optional[ResourceReservationTable] = None,
        base_slot: int = 0,
    ) -> Optional[datetime]:
        logger.info(f"Evaluating temporal shift for job {job.job_id} on node {node_id}")

        now = current_time or datetime.now(timezone.utc)
        if not profile.can_temporally_shift:
            logger.info("Job cannot be temporally shifted")
            return None

        # Step 1: Deadline-aware slack check
        deadline_slack = self.compute_deadline_slack_hours(job, now)
        if profile.max_defer_hours > 0:
            effective_slack = min(deadline_slack, profile.max_defer_hours)
        else:
            effective_slack = deadline_slack

        if effective_slack < 1.0:
            logger.info(
                f"Insufficient deadline slack ({effective_slack:.2f}h) for job {job.job_id}; scheduling immediately"
            )
            return None

        forecast = await carbon_aggregator.get_forecast(region, hours=24)
        if not forecast:
            logger.warning(f"No forecast available for region {region}")
            return None

        current_data = await carbon_aggregator.get_carbon_intensity(region)
        current_intensity = current_data.current_intensity

        duration_hours = max(1, math.ceil(job.estimated_duration_hours))
        max_start_offset = min(int(math.floor(effective_slack)), len(forecast) - duration_hours)
        if max_start_offset < 1:
            logger.info("No feasible future window within deadline slack")
            return None

        # Step 2: Search candidate windows while respecting future resource reservations
        best_start_hour: Optional[int] = None
        best_avg_intensity = float("inf")

        for start_offset in range(1, max_start_offset + 1):
            if reservation_table is not None and node is not None:
                if not reservation_table.can_reserve(
                    node=node,
                    start_slot=base_slot + start_offset,
                    duration_hours=job.estimated_duration_hours,
                    gpu_demand=job.gpu_count_needed,
                    ram_demand_gb=job.memory_needed_gb,
                ):
                    continue

            window = forecast[start_offset : start_offset + duration_hours]
            if len(window) < duration_hours:
                continue
            avg_intensity = sum(window) / len(window)
            if avg_intensity < best_avg_intensity:
                best_avg_intensity = avg_intensity
                best_start_hour = start_offset

        if best_start_hour is None:
            logger.info("No feasible future window with available reserved capacity")
            return None

        # Check if savings are worth it (at least 20% lower than running immediately)
        if best_avg_intensity <= current_intensity * 0.8:
            optimal_start = now + timedelta(hours=best_start_hour)
            logger.info(
                f"Found optimal time {optimal_start} (+{best_start_hour}h) with avg intensity {best_avg_intensity:.2f}"
            )
            return optimal_start

        logger.info("Savings from temporal shift are insufficient (<20%)")
        return None

    async def find_joint_optimal_placement(
        self,
        job: MLJob,
        profile: JobProfile,
        nodes: List[EdgeNodeState],
        carbon_aggregator: CarbonSignalAggregator,
        reservation_table: ResourceReservationTable,
        current_time: Optional[datetime] = None,
        base_slot: int = 0,
        safety_margin_hours: float = 0.5,
        weights: Tuple[float, float, float] = (0.6, 0.2, 0.2),
    ) -> Optional[Tuple[str, datetime, float]]:
        """
        Jointly evaluates (node, start_offset) pairs across all healthy nodes.
        Enforces a hard deadline guard (offset + duration + safety_margin <= deadline)
        when deferring (offset > 0), and checks ResourceReservationTable across every
        occupied hourly slot.
        Returns (node_id, scheduled_start, expected_avg_intensity) or None.
        """
        now = current_time or datetime.now(timezone.utc)
        deadline_slack = self.compute_deadline_slack_hours(job, now)
        if not profile.can_temporally_shift:
            max_defer = 0
        else:
            eff = min(deadline_slack, profile.max_defer_hours) if profile.max_defer_hours > 0 else deadline_slack
            max_defer = max(0, int(math.floor(eff - safety_margin_hours)))

        carbon_data = await carbon_aggregator.get_all_regions()
        forecasts: Dict[str, List[float]] = {}
        for n in nodes:
            if n.region not in forecasts:
                forecasts[n.region] = await carbon_aggregator.get_forecast(n.region, hours=24)

        dur_slots = max(1, math.ceil(job.estimated_duration_hours))
        candidates = []

        for node in nodes:
            if node.health_status != "healthy":
                continue
            if node.gpu_available < job.gpu_count_needed or node.memory_available_gb < job.memory_needed_gb:
                continue

            cur_c = carbon_data[node.region].current_intensity
            fc = forecasts.get(node.region, [])
            node_max_offset = min(max_defer, max(0, len(fc) - dur_slots)) if fc else 0

            for offset in range(0, node_max_offset + 1):
                if not reservation_table.can_reserve(
                    node=node,
                    start_slot=base_slot + offset,
                    duration_hours=job.estimated_duration_hours,
                    gpu_demand=job.gpu_count_needed,
                    ram_demand_gb=job.memory_needed_gb,
                ):
                    continue
                if offset == 0:
                    exp_c = cur_c
                else:
                    window = fc[offset : offset + dur_slots]
                    if len(window) < dur_slots:
                        continue
                    exp_c = sum(window) / len(window)
                candidates.append((node, offset, exp_c))

        if not candidates:
            return None

        c_vals = [c[2] for c in candidates]
        k_vals = [c[0].cost_per_gpu_hour for c in candidates]
        c_min, c_max = min(c_vals), max(c_vals)
        k_min, k_max = min(k_vals), max(k_vals)
        eps = 1e-6
        w_c, w_l, w_k = weights

        best = None
        best_score = float("inf")
        for node, offset, exp_c in candidates:
            nc = (exp_c - c_min) / (c_max - c_min + eps)
            nk = (node.cost_per_gpu_hour - k_min) / (k_max - k_min + eps)
            nl = 0.44  # uniform normalized latency placeholder matching SpatialShifter
            defer_penalty = 0.02 * (offset / 24.0)
            score = w_c * nc + w_l * nl + w_k * nk + defer_penalty
            if score < best_score:
                best_score = score
                best = (node.node_id, now + timedelta(hours=offset), exp_c)

        return best

    def calculate_carbon_savings(
        self,
        current_intensity: float,
        optimal_intensity: float,
        duration_hours: float,
        power_kw: float = 0.3,
    ) -> float:
        """
        Calculate grams of CO2 saved.
        intensity is gCO2/kWh
        """
        current_emissions = current_intensity * power_kw * duration_hours
        optimal_emissions = optimal_intensity * power_kw * duration_hours
        return max(0.0, current_emissions - optimal_emissions)
