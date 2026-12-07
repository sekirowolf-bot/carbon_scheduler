import logging
import math
from typing import Optional
from datetime import datetime, timedelta, timezone

from .models import MLJob, JobProfile
from .carbon_aggregator import CarbonSignalAggregator

logger = logging.getLogger(__name__)

class TemporalShifter:
    async def find_optimal_time(
        self,
        job: MLJob,
        profile: JobProfile,
        node_id: str,
        region: str,
        carbon_aggregator: CarbonSignalAggregator
    ) -> Optional[datetime]:
        logger.info(f"Evaluating temporal shift for job {job.job_id} on node {node_id}")
        
        if not profile.can_temporally_shift or profile.max_defer_hours <= 0:
            logger.info("Job cannot be temporally shifted")
            return None
            
        forecast = await carbon_aggregator.get_forecast(region, hours=24)
        if not forecast:
            logger.warning(f"No forecast available for region {region}")
            return None
            
        current_data = await carbon_aggregator.get_carbon_intensity(region)
        current_intensity = current_data.current_intensity
        
        duration_hours = math.ceil(job.estimated_duration_hours)
        deadline_hours = math.floor(profile.max_defer_hours + job.estimated_duration_hours)
        
        best_start_hour = carbon_aggregator.find_greenest_window(forecast, duration_hours, deadline_hours)
        
        if best_start_hour is None or best_start_hour == 0:
            logger.info("Running immediately is the best option")
            return None
            
        # Calculate avg intensity of the window
        window = forecast[best_start_hour:best_start_hour + duration_hours]
        avg_window_intensity = sum(window) / len(window)
        
        # Check if savings are worth it (at least 20% lower)
        if avg_window_intensity <= current_intensity * 0.8:
            optimal_start = datetime.now(timezone.utc) + timedelta(hours=best_start_hour)
            logger.info(f"Found optimal time {optimal_start} with avg intensity {avg_window_intensity}")
            return optimal_start
            
        logger.info("Savings from temporal shift are insufficient (<20%)")
        return None

    def calculate_carbon_savings(
        self, 
        current_intensity: float, 
        optimal_intensity: float, 
        duration_hours: float, 
        power_kw: float = 0.3
    ) -> float:
        """
        Calculate grams of CO2 saved.
        intensity is gCO2/kWh
        """
        current_emissions = current_intensity * power_kw * duration_hours
        optimal_emissions = optimal_intensity * power_kw * duration_hours
        return max(0.0, current_emissions - optimal_emissions)
