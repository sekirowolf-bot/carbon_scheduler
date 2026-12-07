SAMPLE_JOBS = [
    {"job_type": "training", "model_name": "BERT-base", "model_size_gb": 0.4, "urgency": "batch", "deadline_hours": 24, "estimated_duration_hours": 4, "gpu_requirements": "T4", "gpu_count_needed": 1, "memory_needed_gb": 8, "supports_checkpoint": True},
    {"job_type": "inference", "model_name": "ResNet-50", "model_size_gb": 0.1, "urgency": "realtime", "deadline_hours": 1, "estimated_duration_hours": 0.5, "gpu_requirements": "T4", "gpu_count_needed": 1, "memory_needed_gb": 4, "supports_checkpoint": False},
    {"job_type": "fine-tuning", "model_name": "GPT-2", "model_size_gb": 1.5, "urgency": "interactive", "deadline_hours": 12, "estimated_duration_hours": 6, "gpu_requirements": "A100", "gpu_count_needed": 2, "memory_needed_gb": 32, "supports_checkpoint": True},
    {"job_type": "training", "model_name": "YOLOv8", "model_size_gb": 0.2, "urgency": "background", "deadline_hours": 48, "estimated_duration_hours": 8, "gpu_requirements": "T4", "gpu_count_needed": 1, "memory_needed_gb": 8, "supports_checkpoint": True},
    {"job_type": "preprocessing", "model_name": "DataPipeline", "model_size_gb": 0.05, "urgency": "batch", "deadline_hours": 6, "estimated_duration_hours": 1, "gpu_requirements": "T4", "gpu_count_needed": 0, "memory_needed_gb": 16, "supports_checkpoint": False},
    {"job_type": "training", "model_name": "Whisper-small", "model_size_gb": 0.9, "urgency": "batch", "deadline_hours": 18, "estimated_duration_hours": 5, "gpu_requirements": "T4", "gpu_count_needed": 1, "memory_needed_gb": 12, "supports_checkpoint": True},
]
