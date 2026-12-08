# AI Inference Engineering & Client Infrastructure

A production-grade repository for AI inference systems, low-latency LLM serving client architecture, and streaming telemetry benchmarking.

---

## Architecture Overview

```text
+-----------------------------------------------------------------------------------+
|                        Inference Client Infrastructure (Python)                   |
|                                                                                   |
|  [ Typed Config Layer ]             [ Asynchronous Streaming Engine ]             |
|  - Pydantic / Dataclass validation  - Async HTTPX client connection pooling       |
|  - Timeout & retry policies         - Server-Sent Events (SSE) token stream parser|
|                                                                                   |
|  [ Real-Time Telemetry & Metrics ]  [ Resilient Error Classifier ]                |
|  - Time-To-First-Token (TTFT) clock - HTTPStatusError & ConnectError recovery     |
|  - End-to-End latency breakdown     - Graceful chunk cancellation                 |
+------------------------------------------+----------------------------------------+
                                           |
                                           v
+-----------------------------------------------------------------------------------+
|                   Model Serving & Deployment Runtime (Docker / GPU)               |
|                                                                                   |
|  - NVIDIA Container Toolkit & CUDA integration (`docker-compose.gpu.yml`)         |
|  - High-throughput token generation benchmarks and validation gates               |
|  - Standardized request/response inference payload protocols                      |
+-----------------------------------------------------------------------------------+
```

---

## Key Capabilities

1. **Low-Latency Streaming Client (`track1-client/src/inference_client`)**:
   - Asynchronous streaming token ingestion powered by `httpx` and `asyncio`.
   - Real-time chunk timing capturing nanosecond-accurate Time-To-First-Token (TTFT) and end-to-end token latency.
   - Comprehensive error handling matrix covering socket timeouts, HTTP status errors, and stream aborts.

2. **Production Inference Service (`track1-client/service`)**:
   - FastAPI streaming service with Server-Sent Events (SSE) and client disconnect/cancellation cleanup.
   - Concurrency admission control (`admission.py`), graceful `SIGTERM` drain lifecycle (`lifecycle.py`), and structured JSONL request logging (`logging.py`).
   - Prometheus metrics instrumentation (`metrics.py`) with bounded-cardinality labels and lifecycle verification suites (`test_metrics.py`, `test_lifecycle_integration.py`, `test_week08_gate.py`).

3. **Benchmarking, KV-Cache Math & Validation Artifacts**:
   - Reference attention, sampling, and KV-cache memory modeling (`src/inference_math/`, `tools/kv_memory_calculator.py`, `tools/memory_budget.py`).
   - Structured experimental runs, gate reports, and trace files in `track1-client/artifacts/` and `track1-client/gates/`.
   - Self-contained GPU deployment recipes (`docker-compose.gpu.yml`).

4. **Inference Engineering Systems Curriculum**:
   - Comprehensive architecture breakdowns, token economics, and commercialization curriculum in `Resources/`.

---

## Technology Stack

- **Language**: Python 3.12+ / 3.14
- **Service & Async Runtime**: FastAPI, Uvicorn, Python `asyncio`, `httpx`
- **Observability & Metrics**: Prometheus (`prometheus_client`), structured JSONL logging
- **Data Modeling & Validation**: Python `dataclasses`, `pydantic`
- **Containerization & Compute**: Docker, Docker Compose, NVIDIA CUDA GPU acceleration
- **Testing**: `pytest`, `pytest-asyncio`

---

## Project Structure

```text
AI-Inference-Engineering/
├── track1-client/                       # Core inference client & service package
│   ├── service/                         # Production FastAPI inference service
│   │   ├── app.py                       # HTTP/SSE endpoints & middleware
│   │   ├── admission.py                 # Concurrency & backpressure control
│   │   ├── lifecycle.py                 # Graceful SIGTERM drain & readiness
│   │   ├── logging.py                   # Structured JSONL request logging
│   │   ├── metrics.py                   # Prometheus telemetry & cardinality guards
│   │   ├── settings.py                  # Service runtime configuration
│   │   └── streaming.py                 # Token streaming & cancel handling
│   ├── src/
│   │   ├── inference_client/            # Async streaming client, CLI & TTFT timer
│   │   └── inference_math/              # Reference attention, sampling & generation
│   ├── tools/                           # KV-cache calculators & benchmark summarizers
│   ├── scripts/                         # Latency sweeps, admission & PagedAttention sims
│   ├── tests/                           # Unit, lifecycle, metrics & gate test suites
│   ├── artifacts/ & gates/              # Daily telemetry, benchmarks & weekly gate reports
│   ├── Dockerfile                       # Containerized client runtime
│   ├── docker-compose.gpu.yml           # GPU-accelerated server environment
│   └── pyproject.toml
├── artifacts/                           # Top-level telemetry & logs
├── Resources/                           # Curricula, progress tracker & architectural specs
├── CodeWork/                            # Prototyping scripts
└── README.md
```

---

## Getting Started

### Installation
```bash
cd track1-client
python -m venv .venv
source .venv/bin/activate  # Or on Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Running Streaming Benchmarks
```powershell
$env:PYTHONPATH = "src"
python -m inference_client.cli --url http://127.0.0.1:8765/stream --prompt "Explain transformer attention mechanics."
```

### Running Test Suite
```powershell
$env:PYTHONPATH = ".;src"
pytest tests -v
```
