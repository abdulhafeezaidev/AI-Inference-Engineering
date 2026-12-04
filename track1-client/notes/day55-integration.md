# Day 55 — Production Lifecycle Integration Lab

## Integrated Request Path
1. **Startup & Readiness (`service/lifecycle.py`):** Service starts in `starting` (`/healthz` = 200, `/readyz` = 503 `MODEL_NOT_READY`) and transitions to `ready` once backend loading finishes.
2. **Lifecycle Acceptance (`service/lifecycle.py`):** `/generate` checks `lifecycle.try_accept_request()` so requests arriving during `starting` or `draining` fail fast with HTTP `503` (`SERVICE_DRAINING`).
3. **Bounded Admission & Deadlines (`service/admission.py`):** Accepted requests enter `BoundedAdmissionController` (`max_concurrent_requests`, `max_queue_size`, `X-Request-Deadline-Sec`), shedding excess load with `429 OVERLOAD_REJECTED` and expiring slow queued work with `504 REQUEST_DEADLINE_EXCEEDED`.
4. **Cancellable Streaming (`service/streaming.py`):** Client disconnects or stream cancellations cancel the background producer task cleanly and guarantee `stream_terminated` cleanup.
5. **Correlated JSONL Logging (`service/logging.py`):** Every request emits bounded lifecycle states (`accepted`, `started`, `first_chunk`, and terminal states with `reason` and `duration_ms`) keyed by `request_id` without logging raw prompts.
6. **Graceful Drain (`SIGTERM`):** On shutdown signal, state transitions to `draining` (`/readyz` = 503), in-flight requests finish up to `INFERENCE_DRAIN_TIMEOUT_SEC`, and the process exits cleanly (`exit_code=0`) with zero stranded tasks.

## Verified Artifacts
- `tests/test_lifecycle_integration.py`: Automated 7-scenario integration suite (`valid`, `malformed`, `cancellation`, `full-queue 429`, `timeout 504`, `readiness`, `graceful drain`).
- `artifacts/day55-lifecycle-run.jsonl`: Correlated JSONL event log from the end-to-end integration run.
- `artifacts/day55/sigterm-requests.jsonl` & `logs/day53-drain.jsonl`: Live `SIGTERM` drain evidence confirming `drained_cleanly` and zero stranded processes.

## Bounded Failure Diagnosis (Task 5)
- **Broken Assumption:** Configured `max_concurrent_requests=1` with `max_queue_size=0` (zero queue buffer).
- **Symptom:** A second concurrent request while slot 1 was busy was immediately rejected with HTTP `429 OVERLOAD_REJECTED` and logged as `state="rejected"`, while the active request completed normally and subsequent requests succeeded once the slot freed.
