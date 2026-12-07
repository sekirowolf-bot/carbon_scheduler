# Carbon-Aware ML Workload Scheduler

A distributed system designed to schedule Machine Learning workloads across geographically distributed edge nodes based on real-time and forecasted carbon intensity. By intelligently routing and scheduling compute-heavy ML tasks, this system aims to significantly reduce the CO2 emissions footprint of AI training and inference.

## Why it matters
Training large machine learning models requires immense computational power, translating into high energy usage. The carbon footprint of a workload can vary drastically based on *where* and *when* it is executed, as power grids rely on different energy sources (renewable vs. fossil fuels) throughout the day. This scheduler optimizes for clean energy, targeting an expected **25-60% reduction** in carbon emissions.

## Architecture

```text
[ Users ] ---> ( Job API ) 
                   |
                   v
            ( RL Scheduler ) <=======> [ Carbon Forecaster (LSTM) ] ---> (External Carbon API)
                   |
                   | <---> [ Redis Cache / Task Queue (Celery) ]
                   v
            ( Node Monitor )
                   |
  +----------------+----------------+----------------+
  |                |                |                |
[Edge DK]      [Edge DE]        [Edge IN]        [Edge IS]
(Wind)         (Mixed)          (Coal+Solar)     (Geothermal)

```

## Features
- **Spatial Shifting**: Routing workloads to regions where the current grid has a lower carbon intensity.
- **Temporal Shifting**: Delaying flexible workloads until renewable energy generation is forecasted to be higher.
- **Live Migration**: Migrating active workloads to different regions if grid carbon intensity spikes.
- **LSTM Forecaster**: Deep learning-based forecasting to predict grid carbon intensity over the next 24-48 hours.
- **RL Scheduler**: Reinforcement Learning agent (using PPO via Stable-Baselines3) that balances workload latency requirements, node cost, and carbon intensity to make optimal placement decisions.
- **Real-time Dashboard**: Integrated Prometheus & Grafana to monitor system status, carbon savings, and active jobs.

## Tech Stack
| Component | Technology |
|---|---|
| REST API | FastAPI |
| Task Queue | Celery, Redis |
| Machine Learning (RL) | Gymnasium, Stable-Baselines3, PyTorch |
| Machine Learning (LSTM) | PyTorch |
| Metrics & Monitoring | Prometheus, Grafana |
| Containerization | Docker, Docker Compose |

## Edge Nodes Table
The system manages edge nodes across 4 distinct regions with different energy profiles:

| Region Code | Label | Primary Energy Source | Avg Carbon Intensity |
|---|---|---|---|
| IN-SO | South India | Coal + Solar | ~620 gCO2/kWh |
| DK-DK1 | Denmark (West)| Wind | ~120 gCO2/kWh |
| IS | Iceland | Geothermal | ~18 gCO2/kWh |
| DE | Germany | Mixed | ~350 gCO2/kWh |

## Configuration

To use real-time carbon data, you must provide an API key for the selected provider (e.g., Electricity Maps). Set the following environment variable before starting the stack:

```bash
export ELECTRICITY_MAPS_API_KEY="your-api-key-here"
```

If not provided, the system will fallback to static carbon intensity profiles defined in `configs/carbon_regions.yaml`.

## Quick Start

Run the entire system locally using Docker Compose:

```bash
docker-compose up --build
```

## API Endpoints
| Endpoint | Method | Description |
|---|---|---|
| `/jobs` | POST | Submit a new ML workload |
| `/jobs/{id}` | GET | Check the status of a workload |
| `/nodes` | GET | List available edge nodes and their current status |
| `/carbon/forecast` | GET | Retrieve carbon intensity forecasts for regions |
| `/metrics` | GET | Prometheus metrics endpoint |

## Project Structure
```text
carbon-scheduler/
├── configs/
│   ├── carbon_regions.yaml
│   └── nodes.yaml
├── docker-compose.yml
├── requirements.txt
├── README.md
└── ... (Python source modules)
```

## License
MIT
