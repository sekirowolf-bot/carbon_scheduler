from datetime import datetime, timezone
import logging

from .models import MLJob, JobProfile

logger = logging.getLogger(__name__)

class JobProfiler:
    def classify(self, job: MLJob) -> JobProfile:
        logger.info(f"Profiling job {job.job_id} of type {job.job_type}")
        
        # Calculate deferability score based on urgency
        urgency_scores = {
            "realtime": 0.0,
            "interactive": 20.0,
            "batch": 60.0,
            "background": 90.0
        }
        base_score = urgency_scores.get(job.urgency.lower(), 0.0)
        
        # Add points for checkpoint support
        if job.supports_checkpoint:
            base_score += 10.0
            
        deferability_score = min(100.0, base_score)
        
        # Spatial shifting: smaller models are easier to move
        can_spatially_shift = job.model_size_gb < 5.0
        
        # Temporal shifting: deferability score > 40
        can_temporally_shift = deferability_score > 40.0
        
        # Max defer hours based on deadline slack
        now = datetime.now(timezone.utc)
        time_to_deadline = (job.deadline - now).total_seconds() / 3600.0
        
        if time_to_deadline > job.estimated_duration_hours:
            slack = time_to_deadline - job.estimated_duration_hours
            max_defer_hours = slack * 0.7
        else:
            max_defer_hours = 0.0
            can_temporally_shift = False # Cannot shift if no slack
            
        profile = JobProfile(
            can_spatially_shift=can_spatially_shift,
            can_temporally_shift=can_temporally_shift,
            deferability_score=deferability_score,
            max_defer_hours=max_defer_hours,
            preferred_hardware=job.gpu_requirements
        )
        
        logger.info(f"Profile for job {job.job_id}: {profile}")
        return profile
