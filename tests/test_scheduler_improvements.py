import asyncio
import os
import sys
import unittest
from datetime import datetime, timedelta, timezone

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from services.scheduler.models import CarbonData, EdgeNodeState, JobProfile, MLJob
from services.scheduler.temporal_shifter import ResourceReservationTable, TemporalShifter
from services.scheduler.migration_manager import MigrationManager


class FakeCarbonAggregator:
    """Deterministic in-memory carbon aggregator for unit tests."""

    def __init__(self, intensities, forecasts):
        self.intensities = intensities
        self.forecasts = forecasts

    async def get_carbon_intensity(self, region: str) -> CarbonData:
        return CarbonData(
            region=region,
            current_intensity=self.intensities[region],
            forecast=self.forecasts.get(region, []),
            renewable_pct=50.0,
            timestamp=datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc),
        )

    async def get_forecast(self, region: str, hours: int = 24):
        return self.forecasts.get(region, [])[:hours]

    async def get_all_regions(self):
        return {
            r: CarbonData(
                region=r,
                current_intensity=val,
                forecast=self.forecasts.get(r, []),
                renewable_pct=50.0,
                timestamp=datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc),
            )
            for r, val in self.intensities.items()
        }


def make_node(node_id: str, region: str, gpus: int = 2, ram_gb: float = 32.0, bw: float = 1000.0) -> EdgeNodeState:
    return EdgeNodeState(
        node_id=node_id,
        region=region,
        carbon_intensity=400.0,
        renewable_pct=30.0,
        cpu_available=8.0,
        gpu_available=gpus,
        memory_available_gb=ram_gb,
        network_bandwidth_mbps=bw,
        health_status="healthy",
        cost_per_gpu_hour=0.5,
        endpoint="http://localhost:8001",
    )


def make_job(
    job_id: str,
    now: datetime,
    duration_hours: float,
    deadline_hours: float,
    gpus: int = 1,
    ram_gb: float = 8.0,
    model_size_gb: float = 0.5,
    supports_checkpoint: bool = True,
) -> MLJob:
    return MLJob(
        job_id=job_id,
        job_type="training",
        model_name="BERT-base",
        model_size_gb=model_size_gb,
        urgency="batch",
        deadline=now + timedelta(hours=deadline_hours),
        estimated_duration_hours=duration_hours,
        gpu_requirements="T4",
        gpu_count_needed=gpus,
        memory_needed_gb=ram_gb,
        supports_checkpoint=supports_checkpoint,
        submitted_at=now,
    )


class TestSchedulerImprovements(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
        self.shifter = TemporalShifter()
        # Current intensity 500; hours 3..6 dip to 200 (>20% greener)
        self.forecast_in = [500.0] * 3 + [200.0] * 4 + [450.0] * 17
        self.agg = FakeCarbonAggregator(
            intensities={"IN-SO": 500.0, "IS": 20.0},
            forecasts={"IN-SO": self.forecast_in, "IS": [20.0] * 24},
        )

    def test_job_with_almost_no_slack_runs_immediately(self):
        """Step 1: A job with almost no deadline slack must NOT be deferred."""
        job = make_job("job-tight", self.now, duration_hours=3.0, deadline_hours=3.4)
        profile = JobProfile(
            can_spatially_shift=True,
            can_temporally_shift=True,
            deferability_score=0.2,
            max_defer_hours=10.0,  # Profile allows deferring, but job deadline does not!
            preferred_hardware="T4",
        )
        node = make_node("edge-in", "IN-SO", gpus=2)
        res_table = ResourceReservationTable()

        result = asyncio.run(
            self.shifter.find_optimal_time(
                job, profile, node.node_id, node.region, self.agg,
                current_time=self.now, node=node, reservation_table=res_table, base_slot=0
            )
        )
        self.assertIsNone(result, "Job with 0.4h slack should schedule immediately, not defer")

    def test_flexible_job_defers_to_greener_window(self):
        """Step 1 & 2: A flexible job with sufficient slack defers to the greener future window."""
        job = make_job("job-flex", self.now, duration_hours=3.0, deadline_hours=12.0)
        profile = JobProfile(
            can_spatially_shift=True,
            can_temporally_shift=True,
            deferability_score=0.9,
            max_defer_hours=12.0,
            preferred_hardware="T4",
        )
        node = make_node("edge-in", "IN-SO", gpus=2)
        res_table = ResourceReservationTable()

        result = asyncio.run(
            self.shifter.find_optimal_time(
                job, profile, node.node_id, node.region, self.agg,
                current_time=self.now, node=node, reservation_table=res_table, base_slot=0
            )
        )
        self.assertIsNotNone(result)
        self.assertEqual(result, self.now + timedelta(hours=3))

    def test_competing_jobs_respect_future_gpu_reservations(self):
        """Step 2: Two jobs competing for the same GPU capacity cannot both reserve the same window."""
        node = make_node("edge-in", "IN-SO", gpus=1, ram_gb=32.0)
        res_table = ResourceReservationTable()
        profile = JobProfile(
            can_spatially_shift=True,
            can_temporally_shift=True,
            deferability_score=0.9,
            max_defer_hours=12.0,
            preferred_hardware="T4",
        )

        # Forecast has green window at hours 3..6 (200), and hours 7..10 at 300 (still <= 0.8 * 500 = 400)
        fc = [500.0] * 3 + [200.0] * 3 + [300.0] * 3 + [480.0] * 15
        agg = FakeCarbonAggregator(intensities={"IN-SO": 500.0}, forecasts={"IN-SO": fc})

        job1 = make_job("job-1", self.now, duration_hours=3.0, deadline_hours=12.0, gpus=1)
        t1 = asyncio.run(
            self.shifter.find_optimal_time(
                job1, profile, node.node_id, node.region, agg,
                current_time=self.now, node=node, reservation_table=res_table, base_slot=0
            )
        )
        self.assertEqual(t1, self.now + timedelta(hours=3))
        reserved = res_table.reserve(job1.job_id, node, start_slot=3, duration_hours=3.0, gpu_demand=1, ram_demand_gb=8.0)
        self.assertTrue(reserved)

        # Second job needs 1 GPU for 3h; hours 3..5 are full, so it must pick hours 6..8 (or >=6), NOT 3!
        job2 = make_job("job-2", self.now, duration_hours=3.0, deadline_hours=12.0, gpus=1)
        t2 = asyncio.run(
            self.shifter.find_optimal_time(
                job2, profile, node.node_id, node.region, agg,
                current_time=self.now, node=node, reservation_table=res_table, base_slot=0
            )
        )
        self.assertIsNotNone(t2)
        self.assertGreaterEqual(t2, self.now + timedelta(hours=6))

    def test_migration_rejected_when_cannot_finish_before_deadline(self):
        """Step 3: Reject migration when checkpoint+transfer+remaining runtime exceeds deadline."""
        src = make_node("edge-in", "IN-SO", gpus=2, bw=100.0)
        dst = make_node("edge-is", "IS", gpus=2, bw=100.0)  # Large model transfer takes time
        mgr = MigrationManager([src, dst], self.agg)

        # Job has 2.0h remaining, deadline is in 2.1h, model is 20 GB -> transfer + 10m > 0.1h slack
        job = make_job("job-mig-late", self.now, duration_hours=4.0, deadline_hours=2.1, model_size_gb=20.0)
        check = mgr.evaluate_migration_feasibility(
            job=job,
            current_node=src,
            target_node=dst,
            current_carbon=600.0,
            target_carbon=20.0,
            current_time=self.now,
            remaining_hours=2.0,
        )
        self.assertFalse(check["feasible"])
        self.assertIn("deadline", check["reason"].lower())

    def test_migration_feasible_with_plausible_carbon_benefit(self):
        """Step 3: Accept migration when deadline, capacity, and net carbon benefit all hold."""
        src = make_node("edge-in", "IN-SO", gpus=2, bw=1000.0)
        dst = make_node("edge-is", "IS", gpus=2, bw=1000.0)
        mgr = MigrationManager([src, dst], self.agg)

        # 3.0h remaining, 10h until deadline, small 0.5 GB model -> ~10.07 min overhead, huge carbon savings
        job = make_job("job-mig-ok", self.now, duration_hours=6.0, deadline_hours=10.0, model_size_gb=0.5)
        check = mgr.evaluate_migration_feasibility(
            job=job,
            current_node=src,
            target_node=dst,
            current_carbon=600.0,
            target_carbon=20.0,
            current_time=self.now,
            remaining_hours=3.0,
        )
        self.assertTrue(check["feasible"])
        self.assertGreater(check["net_carbon_saved_g"], 0.0)

    def test_joint_spatio_temporal_reroutes_around_reserved_node(self):
        """Joint placement should route to alternate node when primary node's slots are booked."""
        node_a = make_node("edge-is", "IS", gpus=1, ram_gb=32.0)
        node_b = make_node("edge-dk", "DK-DK1", gpus=1, ram_gb=32.0)
        res_table = ResourceReservationTable()
        profile = JobProfile(
            can_spatially_shift=True,
            can_temporally_shift=True,
            deferability_score=0.9,
            max_defer_hours=12.0,
            preferred_hardware="T4",
        )
        agg = FakeCarbonAggregator(
            intensities={"IS": 20.0, "DK-DK1": 100.0},
            forecasts={"IS": [20.0] * 24, "DK-DK1": [100.0] * 24},
        )
        # Book node_a completely for hours 0..5
        res_table.reserve("blocker", node_a, start_slot=0, duration_hours=6.0, gpu_demand=1, ram_demand_gb=8.0)

        # Job has deadline 4h, duration 3h -> cannot wait 6h for node_a, must pick node_b immediately
        job = make_job("job-joint", self.now, duration_hours=3.0, deadline_hours=4.0, gpus=1)
        choice = asyncio.run(
            self.shifter.find_joint_optimal_placement(
                job, profile, [node_a, node_b], agg, res_table, current_time=self.now, base_slot=0
            )
        )
        self.assertIsNotNone(choice)
        chosen_node, chosen_time, _ = choice
        self.assertEqual(chosen_node, "edge-dk")
        self.assertEqual(chosen_time, self.now)


if __name__ == "__main__":
    unittest.main()
