# Architecture Documentation

## System Overview

```text
+-------------------+       +-----------------------+       +-------------------+
|                   |       |                       |       |                   |
|   Web Dashboard   +<----->+       Job API         +<----->+   Job Profiler    |
|                   |       |                       |       |                   |
+-------------------+       +-----------+-----------+       +-------------------+
                                        |
                                        v
                            +-----------+-----------+
                            |                       |
                            |       Scheduler       |
                            |                       |
                            +-----------+-----------+
                                        |
                                        v
+-------------------+       +-----------+-----------+       +-------------------+
|                   |       |                       |       |                   |
|   Carbon Oracle   +<----->+   Data Aggregator     +<----->+   Edge Nodes (4)  |
|                   |       |                       |       |                   |
+-------------------+       +-----------------------+       +-------------------+
```

## Component Descriptions

1. **Web Dashboard**: Modern SPA providing real-time visibility into edge node statuses, job queue, and carbon intensity metrics.
2. **Job API**: REST API (http://localhost:8000) for job submission and status retrieval.
3. **Job Profiler**: Analyzes job requirements (model size, estimated duration, GPU needs) to guide scheduling decisions.
4. **Scheduler**: The core logic engine that implements spatial and temporal shifting algorithms to minimize carbon footprint while meeting deadlines.
5. **Data Aggregator**: Collects and caches carbon intensity and node availability metrics.
6. **Carbon Oracle**: Interfaces with external APIs (e.g., WattTime, ElectricityMaps) to get real-time carbon intensity per region.
7. **Edge Nodes**: The actual execution environments (IN-SO, DK-DK1, IS, DE).

## Data Flow

1. **Job Submission**: User submits job via Dashboard -> Job API.
2. **Profiling**: Job API sends job to Profiler.
3. **Scheduling**: Scheduler evaluates profiled job against Data Aggregator metrics.
4. **Dispatch**: Job dispatched to optimal Edge Node.
5. **Monitoring**: Edge nodes report status back; Carbon Oracle feeds new data.

## Carbon Data Pipeline

Carbon API -> Carbon Oracle -> Data Aggregator (Cache) -> Scheduler

## Scheduling Algorithm

Uses a mix of:
- **Spatial Shifting**: Routing workloads to regions (e.g., Iceland) where current carbon intensity is lower.
- **Temporal Shifting**: Delaying workloads (if deadlines permit) until carbon intensity drops locally.

## Migration Flow

If carbon intensity spikes during execution (and the job supports checkpointing), the scheduler can pause the job, create a checkpoint, and migrate it to a greener node.

## Tech Stack

| Component | Technology |
|---|---|
| Frontend | HTML5, CSS3, Vanilla JS |
| Backend API | Python / FastAPI |
| Metrics | Prometheus & Grafana |
| Nodes | Docker / Kubernetes |

## API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/api/jobs` | GET | List all jobs |
| `/api/jobs` | POST | Submit a job |
| `/api/nodes` | GET | Edge node statuses |
| `/api/carbon` | GET | Carbon intensity data |
| `/api/dashboard/stats` | GET | Aggregated stats |
