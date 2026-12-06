# AI Inference Engineering Curriculum (Updated from Day 61 — Commercialization Edition)

> [!IMPORTANT]
> **Curriculum Update (Effective Day 61 — Monday, December 7, 2026):** Days 1–60 below are preserved 100% intact as your completed engineering foundation. Starting at **Day 61**, this curriculum pivots to **Commercial Execution First (70% immediate commercial skills / 20% portfolio & client acquisition / 10% inference foundations)** to secure your **first legitimate dollar by January 1, 2027**, then expands through January–March 2027 and transitions directly back into Track 2 AI Inference Engineering. Your original pre-pivot V1 files are preserved in rchive_v1_original/.


## 1. Mission and Progression

This revision is an evidence-driven path from **minimum competency** to **demonstrable projects**, **pursue opportunities**, **gain experience**, **specialize**, and **advance**. The initial career target is **Path A: AI Inference Systems / ML Infrastructure / Model Serving Engineering**. The longer-term target is **Path B: Advanced AI Systems / GPU / Low-Level Inference Engineering**.

The five roadmap PDFs remain source material, but they are not prerequisites to finish in order. The independent audit referenced in the brief was not present as a workspace file, so this revision implements the stated audit findings directly and records each curriculum decision in the change log.

**Track 1:** 16 weeks, 24 focused hours per week, six study/build days per week, approximately 384 hours. The learner may apply for appropriate Path A roles after the final gate; advanced kernel engineering, engine-source modification, and paper reproduction are not entry requirements.

**Track 2:** optional sequenced modules. Begin while applying or after gaining practical experience. Each module has a prerequisite, bounded depth, exercises, and a stopping condition so specialization does not become an unbounded prerequisite chain.

### Progression checkpoints

| Stage | Evidence | Decision |
|---|---|---|
| Minimum competency | Linux/Python environment, containerized vLLM service, benchmark, model-mechanics notes, and failure report | Start applying to Path A internships, junior, and adjacent ML infrastructure roles |
| Demonstrable projects | Reproducible end-to-end capstone with metrics, quantization comparison, profiling trace, and runbook | Pursue opportunities and request technical review |
| Gain experience | Operate or improve a real service; document incidents and capacity decisions | Select a Path B specialization based on actual work or hardware |
| Specialize | Complete one advanced module with measured artifact | Target GPU, runtime, engine, or distributed-inference roles |
| Advance | Combine modules into a production or research contribution | Own system design, performance, or low-level implementation work |

## 2. Path A Competency Contract

At the end of Track 1, the learner must be able to:

1. Write typed, packaged Python for inference tooling, including async I/O.
2. Use Linux command-line tools, `/proc`, `ps`, `top`, signals, logs, and basic troubleshooting workflows.
3. Build reproducible Docker images and run GPU containers with the NVIDIA Container Toolkit and `nvidia-ctk`.
4. Explain tensors, shapes, embeddings, Q/K/V attention, causal masking, logits, and sampling.
5. Explain why prefill and decode have different compute, memory, and latency behavior.
6. Calculate KV-cache memory and estimate context capacity under a GPU memory budget.
7. Deploy and tune vLLM hands-on; compare Triton and SGLang at awareness level.
8. Measure TTFT, ITL, p50, p95, p99, tokens/sec, concurrency, utilization, and failure rate.
9. Use reproducible benchmark controls, roofline reasoning, and evidence-based bottleneck diagnosis.
10. Deploy AWQ, GPTQ, or FP8 when supported and report the quality/performance Pareto tradeoff.
11. Operate an HTTP streaming service with health/readiness, timeouts, draining, and safe shutdown.
12. Expose Prometheus metrics, troubleshoot operational failures, inject faults, and write a post-mortem.
13. Present and document an end-to-end inference-serving capstone.

### Depth levels

- **Level 1, Awareness:** define it, identify it in documentation, and explain why it exists.
- **Level 2, Working knowledge:** configure it, test normal behavior, and diagnose common failures.
- **Level 3, Implementation:** implement or integrate a bounded version and test it.
- **Level 4, Systems tuning:** connect behavior to memory, scheduling, hardware, latency, reliability, and cost; profile and improve it.

## 3. Track 1: Minimum Career-Entry Competency

### Workload contract

Each week is 24 hours across six days: four hours per day. Use one hour for exact reading or retrieval, two hours for implementation and lab work, and one hour for measurement, debugging, documentation, or review. Every benchmark records hardware, driver/runtime, software versions, model, prompt/output lengths, concurrency, warm-up policy, metric definitions, repetitions, and failures. Use at least five measured repetitions after warm-up.

### Track 1 Weeks 1-8: granular daily curriculum

Every day below is one four-hour block. The mapped resource names the exact entry in Section 7. Do not add courses or chapters because a topic feels interesting; obey the stop condition and move on.

#### Week 1 - Python tooling, async I/O, Linux orientation

##### Day 1: Python environment / Linux shell `[CORE: Track 1]` `[MINOR: Linux shell, files, and process signals]`

> [!NOTE]
> **The Big Picture:** Think of this week as setting up a workshop. Python is the tool you will use to automate inference work, while Linux commands let you see what your programs are actually doing instead of guessing.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Create a reproducible Python 3.12 environment; understand `venv`, `pip`, `PATH`, exit codes, stdout/stderr, shell history, and working directories.
- **Secondary Focus [MINOR - 30% Weight]:** Linux shell, files, and process signals. the shell and process tools are the workshop around the Python program.
- **Mapped Guides & Docs:** Python Packaging User Guide, **Writing your pyproject.toml**, https://packaging.python.org/en/latest/guides/writing-pyproject-toml/. Study project metadata and dependencies; skip publishing.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day01` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Create `track1-client/`, initialize a virtual environment, add `pyproject.toml`, install the package locally, write `hello_inference.py`, run it through the shell, redirect stdout and stderr, and record the commands from a clean terminal.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `track1-client/pyproject.toml`, `hello_inference.py`, and `environment.md`..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Linux shell, files, and process signals: Run `pwd`, `python --version`, `ps`, and `echo $?`; save the output beside the primary artifact.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `Python environment / Linux shell` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not skip the verification step for python environment / linux shell. A script that runs once is not yet a reliable engineering result.

> [!IMPORTANT]
> **Daily boundary:** A new terminal can recreate the environment, install the package, run the script, and explain the difference between stdout, stderr, exit code, and the active interpreter.

- **Tangible Deliverable:** `track1-client/pyproject.toml`, `hello_inference.py`, and `environment.md`.
- **STOP WHEN:** A new terminal can recreate the environment, install the package, run the script, and explain the difference between stdout, stderr, exit code, and the active interpreter.
- **Do Not Study Yet:** Poetry internals, publishing to PyPI, shell implementation, Linux kernel internals, and Python metaprogramming.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 2: Python functions, typing, and structured configuration `[CORE: Track 1]` `[MINOR: Linux shell, files, and process signals]`

> [!NOTE]
> **The Big Picture:** Think of this week as setting up a workshop. Python is the tool you will use to automate inference work, while Linux commands let you see what your programs are actually doing instead of guessing.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Use functions, type annotations, `dataclass`, enums, JSON, and explicit error handling to represent an inference request and configuration.
- **Secondary Focus [MINOR - 30% Weight]:** Linux shell, files, and process signals. the shell and process tools are the workshop around the Python program.
- **Mapped Guides & Docs:** Python Packaging User Guide, **Writing your pyproject.toml**, URL above. Study metadata and console scripts; skip build backend internals.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day02` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Define typed `InferenceRequest`, `GenerationConfig`, and `ServerConfig` objects. Parse a JSON request, validate required fields, reject an invalid token limit, and expose a CLI command named `infer-config`.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `src/inference_client/config.py`, `src/inference_client/cli.py`, and tests for valid and invalid JSON..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Linux shell, files, and process signals: Run `pwd`, `python --version`, `ps`, and `echo $?`; save the output beside the primary artifact.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `Python functions, typing, and structured configuration` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not skip the verification step for python functions, typing, and structured configuration. A script that runs once is not yet a reliable engineering result.

> [!IMPORTANT]
> **Daily boundary:** The CLI returns a typed object for valid input, a useful error for invalid input, and tests pass from a clean environment.

- **Tangible Deliverable:** `src/inference_client/config.py`, `src/inference_client/cli.py`, and tests for valid and invalid JSON.
- **STOP WHEN:** The CLI returns a typed object for valid input, a useful error for invalid input, and tests pass from a clean environment.
- **Do Not Study Yet:** Pydantic internals, decorators beyond basic use, metaclasses, static type-checker implementation, and framework dependency injection.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 3: Async tasks, cancellation, and timeouts `[CORE: Track 1]` `[MINOR: Linux shell, files, and process signals]`

> [!NOTE]
> **The Big Picture:** Think of this week as setting up a workshop. Python is the tool you will use to automate inference work, while Linux commands let you see what your programs are actually doing instead of guessing.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Understand coroutine, task, await, timeout, cancellation, and cleanup in `asyncio`.
- **Secondary Focus [MINOR - 30% Weight]:** Linux shell, files, and process signals. the shell and process tools are the workshop around the Python program.
- **Mapped Guides & Docs:** Python docs, **Coroutines and Tasks**, https://docs.python.org/3/library/asyncio-task.html. Study tasks, cancellation, and timeouts; skip event-loop implementation.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day03` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Write an async fake inference call that sleeps for a configurable duration. Run three requests concurrently, apply a deadline, cancel one task, and use `try/finally` to record completion state.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `src/inference_client/async_demo.py` and `tests/test_async_demo.py`..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Linux shell, files, and process signals: Run `pwd`, `python --version`, `ps`, and `echo $?`; save the output beside the primary artifact.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `Async tasks, cancellation, and timeouts` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not confuse a cancelled client with a completed request. Check task state and server logs, then verify cleanup rather than trusting the HTTP status alone.

> [!IMPORTANT]
> **Daily boundary:** Concurrent work overlaps, timeout raises a controlled error, cancellation executes cleanup, and the test proves no task remains pending.

- **Tangible Deliverable:** `src/inference_client/async_demo.py` and `tests/test_async_demo.py`.
- **STOP WHEN:** Concurrent work overlaps, timeout raises a controlled error, cancellation executes cleanup, and the test proves no task remains pending.
- **Do Not Study Yet:** Custom event loops, lock-free async structures, uvloop internals, and coroutine bytecode.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 4: Async HTTP client and streaming chunks `[CORE: Track 1]` `[MINOR: Linux shell, files, and process signals]`

> [!NOTE]
> **The Big Picture:** Think of this week as setting up a workshop. Python is the tool you will use to automate inference work, while Linux commands let you see what your programs are actually doing instead of guessing.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Make an async HTTP request, consume a streaming response, handle status codes, and preserve request IDs.
- **Secondary Focus [MINOR - 30% Weight]:** Linux shell, files, and process signals. the shell and process tools are the workshop around the Python program.
- **Mapped Guides & Docs:** Python docs, **Coroutines and Tasks**, URL above; use the official HTTP library documentation for the installed client as a reference only. Study cancellation and timeout interaction.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day04` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Create a local fake streaming endpoint or use a small test server. Implement an async client that sends JSON, consumes newline-delimited chunks, timestamps first and final chunks, and cancels on deadline.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `src/inference_client/client.py`, `tests/test_client.py`, and `logs/day04.jsonl`..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Linux shell, files, and process signals: Run `pwd`, `python --version`, `ps`, and `echo $?`; save the output beside the primary artifact.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `Async HTTP client and streaming chunks` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not confuse a cancelled client with a completed request. Check task state and server logs, then verify cleanup rather than trusting the HTTP status alone.

> [!IMPORTANT]
> **Daily boundary:** The client handles normal stream, HTTP error, server delay, and cancellation while producing request ID, first-byte time, final time, and error type.

- **Tangible Deliverable:** `src/inference_client/client.py`, `tests/test_client.py`, and `logs/day04.jsonl`.
- **STOP WHEN:** The client handles normal stream, HTTP error, server delay, and cancellation while producing request ID, first-byte time, final time, and error type.
- **Do Not Study Yet:** HTTP/2 internals, TLS implementation, connection-pool internals, and distributed tracing libraries.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 5: Linux files, processes, and observations `[CORE: Track 1]` `[MINOR: Linux shell, files, and process signals]`

> [!NOTE]
> **The Big Picture:** Think of this week as setting up a workshop. Python is the tool you will use to automate inference work, while Linux commands let you see what your programs are actually doing instead of guessing.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Use shell tools to inspect files, processes, environment, permissions, and exit status.
- **Secondary Focus [MINOR - 30% Weight]:** Linux shell, files, and process signals. the shell and process tools are the workshop around the Python program.
- **Mapped Guides & Docs:** Linux man-pages, **ps(1)**, https://man7.org/linux/man-pages/man1/ps.1.html. Study process selection and fields; skip procfs implementation.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day05` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Run the async client while capturing `pwd`, `env`, `ls -l`, `ps -ef`, exit status, and open output files. Write a shell script that records the current process tree and command line.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `scripts/observe_process.sh` and `logs/day05-process.txt`..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Linux shell, files, and process signals: Run `pwd`, `python --version`, `ps`, and `echo $?`; save the output beside the primary artifact.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `Linux files, processes, and observations` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not skip the verification step for linux files, processes, and observations. A script that runs once is not yet a reliable engineering result.

> [!IMPORTANT]
> **Daily boundary:** The script records PID, parent PID, command, status, working directory, and exit result for the client, and you can explain each field.

- **Tangible Deliverable:** `scripts/observe_process.sh` and `logs/day05-process.txt`.
- **STOP WHEN:** The script records PID, parent PID, command, status, working directory, and exit result for the client, and you can explain each field.
- **Do Not Study Yet:** Bash parser implementation, systemd internals, namespaces, and kernel scheduling.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 6: First local inference request `[CORE: Track 1]` `[MINOR: Linux shell, files, and process signals]`

> [!NOTE]
> **The Big Picture:** Think of this week as setting up a workshop. Python is the tool you will use to automate inference work, while Linux commands let you see what your programs are actually doing instead of guessing.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Connect the typed client, async stream handling, and Linux observation to one model request; define token, TTFT, output length, and failure rate.
- **Secondary Focus [MINOR - 30% Weight]:** Linux shell, files, and process signals. the shell and process tools are the workshop around the Python program.
- **Mapped Guides & Docs:** Hugging Face Transformers docs, **Model outputs**, https://huggingface.co/docs/transformers/main/en/main_classes/output. Study inputs, logits, and generated output; skip fine-tuning.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day06` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Run a small local model or documented CPU fallback. Send five prompts, record request ID, prompt length, output length, first token time, final time, and failures, while observing the process.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `logs/day06-inference.jsonl` and `notes/first-request.md`..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Linux shell, files, and process signals: Run `pwd`, `python --version`, `ps`, and `echo $?`; save the output beside the primary artifact.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `First local inference request` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not skip the verification step for first local inference request. A script that runs once is not yet a reliable engineering result.

> [!IMPORTANT]
> **Daily boundary:** Five requests complete or fail with classified errors, the timing fields are populated, and you can describe the request path from shell to response.

- **Tangible Deliverable:** `logs/day06-inference.jsonl` and `notes/first-request.md`.
- **STOP WHEN:** Five requests complete or fail with classified errors, the timing fields are populated, and you can describe the request path from shell to response.
- **Do Not Study Yet:** Model training, tokenizer implementation, GPU kernel work, and production deployment.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 7: Week 1 review and gate `[CORE: Track 1]` `[MINOR: Linux shell, files, and process signals]`

> [!NOTE]
> **The Big Picture:** Think of this week as setting up a workshop. Python is the tool you will use to automate inference work, while Linux commands let you see what your programs are actually doing instead of guessing.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Retrieve Python packaging, async cancellation, HTTP streaming, and process-inspection knowledge without notes.
- **Secondary Focus [MINOR - 30% Weight]:** Linux shell, files, and process signals. the shell and process tools are the workshop around the Python program.
- **Mapped Guides & Docs:** Revisit the exact Python Packaging Guide, Python **Coroutines and Tasks**, and Linux **ps(1)** entries from Section 7; read no new material.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day07` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Delete the virtual environment, recreate it, run the package, start the fake server, cancel one request, and produce a process report. Answer ten short questions and repair one seeded timeout bug.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `gates/week01-report.md`, recreated environment log, and corrected test commit..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Linux shell, files, and process signals: Run `pwd`, `python --version`, `ps`, and `echo $?`; save the output beside the primary artifact.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `Week 1 review and gate` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not skip the verification step for week 1 review and gate. A script that runs once is not yet a reliable engineering result.

> [!IMPORTANT]
> **Daily boundary:** Clean rebuild succeeds, all tests pass, timeout/cancellation behavior is explained, and the report contains one failure, cause, fix, and evidence.

- **Tangible Deliverable:** `gates/week01-report.md`, recreated environment log, and corrected test commit.
- **STOP WHEN:** Clean rebuild succeeds, all tests pass, timeout/cancellation behavior is explained, and the report contains one failure, cause, fix, and evidence.
- **Do Not Study Yet:** Docker, vLLM source, advanced typing, and Python performance tuning.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 8: Linux process state and `/proc` `[CORE: Track 1]` `[MINOR: Linux process inspection and GPU runtime checks]`

> [!NOTE]
> **The Big Picture:** A container is a labeled box for the software and its dependencies. Linux and the NVIDIA runtime are the loading dock: they determine whether the box can actually reach the GPU, files, ports, and logs it needs.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Read PID, PPID, state, threads, virtual memory, RSS, and file descriptors from `/proc`.
- **Secondary Focus [MINOR - 30% Weight]:** Linux process inspection and GPU runtime checks. the operating environment must be visible and reproducible.
- **Mapped Guides & Docs:** Linux man-pages, **proc_pid_status(5)**, https://man7.org/linux/man-pages/man5/proc_pid_status.5.html. Study RSS, threads, signals, and process state; skip kernel source.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day08` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Add a long-running test server, locate its PID, read `/proc/PID/status`, `/proc/PID/smaps_rollup`, `/proc/PID/cmdline`, and `/proc/PID/fd`, then stop it cleanly.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `logs/day08-proc-report.md` and `scripts/proc_snapshot.sh`..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Linux process inspection and GPU runtime checks: Run `docker ps`, inspect the relevant process or container logs, and record GPU visibility or the exact missing prerequisite.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `Linux process state and `/proc`` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not skip the verification step for linux process state and `/proc`. A script that runs once is not yet a reliable engineering result.

> [!IMPORTANT]
> **Daily boundary:** The snapshot records process identity, thread count, VmRSS, VmSize, open descriptors, and signal state, and you can distinguish virtual from resident memory.

- **Tangible Deliverable:** `logs/day08-proc-report.md` and `scripts/proc_snapshot.sh`.
- **STOP WHEN:** The snapshot records process identity, thread count, VmRSS, VmSize, open descriptors, and signal state, and you can distinguish virtual from resident memory.
- **Do Not Study Yet:** eBPF, cgroups internals, NUMA, page-table implementation, and kernel memory reclaim.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 9: Linux CPU, memory, disk, and sockets `[CORE: Track 1]` `[MINOR: Linux process inspection and GPU runtime checks]`

> [!NOTE]
> **The Big Picture:** A container is a labeled box for the software and its dependencies. Linux and the NVIDIA runtime are the loading dock: they determine whether the box can actually reach the GPU, files, ports, and logs it needs.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Troubleshoot a service using `ps`, `top`, `df`, `du`, `ss`, logs, and controlled load.
- **Secondary Focus [MINOR - 30% Weight]:** Linux process inspection and GPU runtime checks. the operating environment must be visible and reproducible.
- **Mapped Guides & Docs:** Linux man-pages, **ps(1)** and **proc_pid_status(5)** entries from Section 7. Study operational fields; skip command implementation.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day09` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Run the fake server under three conditions: idle, CPU-heavy handler, and blocked handler. Capture process snapshots, disk/cache usage, socket state, and logs; classify the symptom.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `logs/day09-troubleshooting.md` with three evidence-backed diagnoses..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Linux process inspection and GPU runtime checks: Run `docker ps`, inspect the relevant process or container logs, and record GPU visibility or the exact missing prerequisite.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `Linux CPU, memory, disk, and sockets` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not compare runs with different prompt/output lengths or forget the factor of two for keys and values. Record units and assumptions beside every number.

> [!IMPORTANT]
> **Daily boundary:** Each condition has a distinct observation, a bounded diagnosis, and a command or log line supporting the conclusion.

- **Tangible Deliverable:** `logs/day09-troubleshooting.md` with three evidence-backed diagnoses.
- **STOP WHEN:** Each condition has a distinct observation, a bounded diagnosis, and a command or log line supporting the conclusion.
- **Do Not Study Yet:** Full Linux performance tracing, eBPF, perf event internals, and kernel tuning.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 10: Dockerfile and reproducible Python image `[CORE: Track 1]` `[MINOR: Linux process inspection and GPU runtime checks]`

> [!NOTE]
> **The Big Picture:** A container is a labeled box for the software and its dependencies. Linux and the NVIDIA runtime are the loading dock: they determine whether the box can actually reach the GPU, files, ports, and logs it needs.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Understand image layers, base image, `RUN`, `COPY`, `ENV`, ports, non-root execution, and reproducible dependency installation.
- **Secondary Focus [MINOR - 30% Weight]:** Linux process inspection and GPU runtime checks. the operating environment must be visible and reproducible.
- **Mapped Guides & Docs:** Docker Docs, **Dockerfile reference**, https://docs.docker.com/reference/dockerfile/. Study `FROM`, `RUN`, `COPY`, `ENV`, ports, and health checks; skip BuildKit internals.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day10` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Write a Dockerfile for the typed client/fake server, pin the Python base image tag and dependencies, build it, run it with a mounted log directory, and compare clean rebuild behavior.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `Dockerfile`, `.dockerignore`, `docker-compose.dev.yml` or run command, and `logs/day10-build.txt`..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Linux process inspection and GPU runtime checks: Run `docker ps`, inspect the relevant process or container logs, and record GPU visibility or the exact missing prerequisite.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `Dockerfile and reproducible Python image` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not assume a container can see the host GPU automatically. Verify the runtime, image, device visibility, mounted paths, and logs separately.

> [!IMPORTANT]
> **Daily boundary:** The image builds from an empty local layer cache, runs as a non-root user, serves the test endpoint, and writes logs to the mounted directory.

- **Tangible Deliverable:** `Dockerfile`, `.dockerignore`, `docker-compose.dev.yml` or run command, and `logs/day10-build.txt`.
- **STOP WHEN:** The image builds from an empty local layer cache, runs as a non-root user, serves the test endpoint, and writes logs to the mounted directory.
- **Do Not Study Yet:** Multi-stage compiler optimization, image-builder internals, Kubernetes, and registry operations.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 11: NVIDIA Container Toolkit and `nvidia-ctk` `[CORE: Track 1]` `[MINOR: Linux process inspection and GPU runtime checks]`

> [!NOTE]
> **The Big Picture:** A container is a labeled box for the software and its dependencies. Linux and the NVIDIA runtime are the loading dock: they determine whether the box can actually reach the GPU, files, ports, and logs it needs.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Understand host driver versus container CUDA libraries, GPU visibility, runtime configuration, and the limits of container portability.
- **Secondary Focus [MINOR - 30% Weight]:** Linux process inspection and GPU runtime checks. the operating environment must be visible and reproducible.
- **Mapped Guides & Docs:** NVIDIA Container Toolkit, **Installing the NVIDIA Container Toolkit**, https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html. Study runtime configuration and `nvidia-ctk`; skip Kubernetes integration.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day11` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Verify host driver and GPU, run `nvidia-ctk runtime configure --runtime=docker` where appropriate, restart Docker if required, and run a CUDA base image with `nvidia-smi`.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `notes/day11-gpu-container.md` with host driver, toolkit, image, GPU name, and exact commands..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Linux process inspection and GPU runtime checks: Run `docker ps`, inspect the relevant process or container logs, and record GPU visibility or the exact missing prerequisite.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `NVIDIA Container Toolkit and `nvidia-ctk`` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not assume a container can see the host GPU automatically. Verify the runtime, image, device visibility, mounted paths, and logs separately.

> [!IMPORTANT]
> **Daily boundary:** A documented container sees the intended GPU, `nvidia-smi` works inside it, and you can explain which components remain host responsibilities.

- **Tangible Deliverable:** `notes/day11-gpu-container.md` with host driver, toolkit, image, GPU name, and exact commands.
- **STOP WHEN:** A documented container sees the intended GPU, `nvidia-smi` works inside it, and you can explain which components remain host responsibilities.
- **Do Not Study Yet:** CUDA kernel authoring, driver internals, MIG administration, and multi-node GPU networking.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 12: Model cache and GPU-serving image `[CORE: Track 1]` `[MINOR: Linux process inspection and GPU runtime checks]`

> [!NOTE]
> **The Big Picture:** A container is a labeled box for the software and its dependencies. Linux and the NVIDIA runtime are the loading dock: they determine whether the box can actually reach the GPU, files, ports, and logs it needs.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Keep model artifacts outside the image, use volumes, set cache paths, expose ports, and distinguish image reproducibility from model reproducibility.
- **Secondary Focus [MINOR - 30% Weight]:** Linux process inspection and GPU runtime checks. the operating environment must be visible and reproducible.
- **Mapped Guides & Docs:** Docker Docs, **Dockerfile reference**, URL above; NVIDIA Container Toolkit installation guide, URL above. Study volumes, environment, and GPU runtime only.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day12` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Extend the image with a model-cache volume and a health command. Run a small model-serving placeholder or vLLM image if hardware permits; otherwise validate the same volume/runtime contract with the fake server.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `docker-compose.gpu.yml` or `scripts/run_gpu_container.ps1`, `notes/day12-cache.md`, and startup log..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Linux process inspection and GPU runtime checks: Run `docker ps`, inspect the relevant process or container logs, and record GPU visibility or the exact missing prerequisite.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `Model cache and GPU-serving image` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not assume a container can see the host GPU automatically. Verify the runtime, image, device visibility, mounted paths, and logs separately.

> [!IMPORTANT]
> **Daily boundary:** A stopped-and-restarted container reuses the documented cache, exposes the service port, and fails with a clear prerequisite message when GPU access is unavailable.

- **Tangible Deliverable:** `docker-compose.gpu.yml` or `scripts/run_gpu_container.ps1`, `notes/day12-cache.md`, and startup log.
- **STOP WHEN:** A stopped-and-restarted container reuses the documented cache, exposes the service port, and fails with a clear prerequisite message when GPU access is unavailable.
- **Do Not Study Yet:** Kubernetes persistent volumes, image signing, cluster scheduling, and distributed model loading.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 13: Container troubleshooting `[CORE: Track 1]` `[MINOR: Linux process inspection and GPU runtime checks]`

> [!NOTE]
> **The Big Picture:** A container is a labeled box for the software and its dependencies. Linux and the NVIDIA runtime are the loading dock: they determine whether the box can actually reach the GPU, files, ports, and logs it needs.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Diagnose image startup failure, missing environment, port collision, permission issue, missing GPU, and missing model cache.
- **Secondary Focus [MINOR - 30% Weight]:** Linux process inspection and GPU runtime checks. the operating environment must be visible and reproducible.
- **Mapped Guides & Docs:** Docker Docs, **Dockerfile reference**, and NVIDIA Container Toolkit installation guide from Section 7. Study only the commands needed to diagnose the five failure classes.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day13` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Seed each failure one at a time, capture `docker ps`, logs, inspect output, exit code, GPU visibility, and mounted paths, then repair it.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `logs/day13-container-failures.md` with symptom, evidence, root cause, fix, and prevention for all five cases..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Linux process inspection and GPU runtime checks: Run `docker ps`, inspect the relevant process or container logs, and record GPU visibility or the exact missing prerequisite.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `Container troubleshooting` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not assume a container can see the host GPU automatically. Verify the runtime, image, device visibility, mounted paths, and logs separately.

> [!IMPORTANT]
> **Daily boundary:** Five failures are reproducible and repaired without guesswork; the report distinguishes host, image, runtime, and application causes.

- **Tangible Deliverable:** `logs/day13-container-failures.md` with symptom, evidence, root cause, fix, and prevention for all five cases.
- **STOP WHEN:** Five failures are reproducible and repaired without guesswork; the report distinguishes host, image, runtime, and application causes.
- **Do Not Study Yet:** Container runtime implementation, Kubernetes debugging, and cloud-specific GPU provisioning.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 14: Week 2 review and gate `[CORE: Track 1]` `[MINOR: Linux process inspection and GPU runtime checks]`

> [!NOTE]
> **The Big Picture:** A container is a labeled box for the software and its dependencies. Linux and the NVIDIA runtime are the loading dock: they determine whether the box can actually reach the GPU, files, ports, and logs it needs.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Rebuild the Python service in Docker, inspect its process and memory state, and validate GPU runtime prerequisites.
- **Secondary Focus [MINOR - 30% Weight]:** Linux process inspection and GPU runtime checks. the operating environment must be visible and reproducible.
- **Mapped Guides & Docs:** Revisit Docker **Dockerfile reference** and NVIDIA Container Toolkit installation guide; no new reading.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day14` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** From an empty build cache, build and run the image, execute the client, capture `/proc` data from inside or beside the container, and complete a ten-question troubleshooting test.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `gates/week02-report.md`, image digest, run log, and failure table..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Linux process inspection and GPU runtime checks: Run `docker ps`, inspect the relevant process or container logs, and record GPU visibility or the exact missing prerequisite.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `Week 2 review and gate` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not skip the verification step for week 2 review and gate. A script that runs once is not yet a reliable engineering result.

> [!IMPORTANT]
> **Daily boundary:** A clean-shell command builds the image, starts it, returns a response, and the learner can diagnose one intentional missing-GPU or missing-volume failure.

- **Tangible Deliverable:** `gates/week02-report.md`, image digest, run log, and failure table.
- **STOP WHEN:** A clean-shell command builds the image, starts it, returns a response, and the learner can diagnose one intentional missing-GPU or missing-volume failure.
- **Do Not Study Yet:** Kubernetes, Triton deployment, custom Docker networking, and container security hardening beyond non-root execution.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 15: Tensor shape, dtype, and device `[CORE: Track 1]` `[MINOR: Numerical precision and tensor-shape checks]`

> [!NOTE]
> **The Big Picture:** A transformer is a chain of shape-preserving math operations. Treat tensor shapes like the dimensions written on pipes: if one pipe is the wrong size, the next operation either fails loudly or produces a misleading result.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Read tensor rank, shape, dtype, device, indexing, broadcasting, and contiguous versus non-contiguous awareness.
- **Secondary Focus [MINOR - 30% Weight]:** Numerical precision and tensor-shape checks. small shape and dtype mistakes can silently change model behavior.
- **Mapped Guides & Docs:** PyTorch Tutorials, **Tensors**, https://pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html. Study shape, dtype, device, indexing, and broadcasting; skip training loops.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day15` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Create tensors for token IDs, embeddings, hidden states, and logits. Print shapes/dtypes/devices at each stage and add assertions for expected ranks.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `notebooks/day15_tensor_shapes.py` or `.ipynb`, plus `notes/day15-shapes.md`..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Numerical precision and tensor-shape checks: Add one assertion for shape/dtype/device and deliberately make it fail once before restoring it.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `Tensor shape, dtype, and device` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not rely on a printed value without checking shape, dtype, device, and tolerance. A tensor can look plausible while having the wrong dimension.

> [!IMPORTANT]
> **Daily boundary:** Five intentional shape/dtype errors are caught by assertions and you can explain each tensor's role in one forward pass.

- **Tangible Deliverable:** `notebooks/day15_tensor_shapes.py` or `.ipynb`, plus `notes/day15-shapes.md`.
- **STOP WHEN:** Five intentional shape/dtype errors are caught by assertions and you can explain each tensor's role in one forward pass.
- **Do Not Study Yet:** Autograd internals, distributed tensors, custom operators, and compiler graph lowering.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 16: Token IDs, embeddings, and model inputs `[CORE: Track 1]` `[MINOR: Numerical precision and tensor-shape checks]`

> [!NOTE]
> **The Big Picture:** A transformer is a chain of shape-preserving math operations. Treat tensor shapes like the dimensions written on pipes: if one pipe is the wrong size, the next operation either fails loudly or produces a misleading result.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Understand token IDs, vocabulary dimension, embedding lookup, batch dimension, sequence dimension, and attention-mask shape.
- **Secondary Focus [MINOR - 30% Weight]:** Numerical precision and tensor-shape checks. small shape and dtype mistakes can silently change model behavior.
- **Mapped Guides & Docs:** Hugging Face Transformers docs, **Model outputs**, https://huggingface.co/docs/transformers/main/en/main_classes/output. Study model inputs and output containers; skip fine-tuning.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day16` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Tokenize three prompts with a small model, print IDs and masks, gather embedding rows, and verify batch/sequence shapes for padded and unpadded inputs.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `artifacts/day16-token-trace.json` and `notes/day16-embedding-trace.md`..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Numerical precision and tensor-shape checks: Add one assertion for shape/dtype/device and deliberately make it fail once before restoring it.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `Token IDs, embeddings, and model inputs` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not rely on a printed value without checking shape, dtype, device, and tolerance. A tensor can look plausible while having the wrong dimension.

> [!IMPORTANT]
> **Daily boundary:** You can trace text to token IDs to embeddings, explain padding/mask dimensions, and detect one incorrect batch shape.

- **Tangible Deliverable:** `artifacts/day16-token-trace.json` and `notes/day16-embedding-trace.md`.
- **STOP WHEN:** You can trace text to token IDs to embeddings, explain padding/mask dimensions, and detect one incorrect batch shape.
- **Do Not Study Yet:** Tokenizer training, BPE algorithm implementation, embedding training, and multilingual model comparison.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 17: Q, K, V and scaled dot-product attention `[CORE: Track 1]` `[MINOR: Numerical precision and tensor-shape checks]`

> [!NOTE]
> **The Big Picture:** A transformer is a chain of shape-preserving math operations. Treat tensor shapes like the dimensions written on pipes: if one pipe is the wrong size, the next operation either fails loudly or produces a misleading result.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Understand Q/K/V projections, head dimension, score matrix shape, scaling, weighted values, and output shape.
- **Secondary Focus [MINOR - 30% Weight]:** Numerical precision and tensor-shape checks. small shape and dtype mistakes can silently change model behavior.
- **Mapped Guides & Docs:** PyTorch docs, **scaled_dot_product_attention**, https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html. Study Q/K/V, scale, causal mask, and output shape; skip backend kernels.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day17` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Implement one attention head with small deterministic tensors. Print every intermediate shape and compare against PyTorch's reference function.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `src/inference_math/attention_reference.py` and `tests/test_attention_reference.py`..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Numerical precision and tensor-shape checks: Add one assertion for shape/dtype/device and deliberately make it fail once before restoring it.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `Q, K, V and scaled dot-product attention` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not rely on a printed value without checking shape, dtype, device, and tolerance. A tensor can look plausible while having the wrong dimension.

> [!IMPORTANT]
> **Daily boundary:** The implementation matches the reference within a stated tolerance for two shapes and you can explain why the score matrix is sequence-by-sequence.

- **Tangible Deliverable:** `src/inference_math/attention_reference.py` and `tests/test_attention_reference.py`.
- **STOP WHEN:** The implementation matches the reference within a stated tolerance for two shapes and you can explain why the score matrix is sequence-by-sequence.
- **Do Not Study Yet:** FlashAttention, fused kernels, multi-query attention variants, and attention research papers.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 18: Causal masking and numerical behavior `[CORE: Track 1]` `[MINOR: Numerical precision and tensor-shape checks]`

> [!NOTE]
> **The Big Picture:** A transformer is a chain of shape-preserving math operations. Treat tensor shapes like the dimensions written on pipes: if one pipe is the wrong size, the next operation either fails loudly or produces a misleading result.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Prevent future-token access; understand mask values, softmax stability, dtype effects, and output comparison tolerance.
- **Secondary Focus [MINOR - 30% Weight]:** Numerical precision and tensor-shape checks. small shape and dtype mistakes can silently change model behavior.
- **Mapped Guides & Docs:** PyTorch docs, **scaled_dot_product_attention**, URL above. Study causal masking and output behavior; skip implementation details of optimized backends.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day18` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Add a causal mask to the reference attention, deliberately remove it to create a failing test, then restore it. Compare FP32 and FP16/BF16 if hardware supports them.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `tests/test_causal_attention.py` and `logs/day18-numerics.json`..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Numerical precision and tensor-shape checks: Add one assertion for shape/dtype/device and deliberately make it fail once before restoring it.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `Causal masking and numerical behavior` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not skip the verification step for causal masking and numerical behavior. A script that runs once is not yet a reliable engineering result.

> [!IMPORTANT]
> **Daily boundary:** The test fails when future access is possible, passes after repair, and you can state the accepted numerical tolerance and dtype limitation.

- **Tangible Deliverable:** `tests/test_causal_attention.py` and `logs/day18-numerics.json`.
- **STOP WHEN:** The test fails when future access is possible, passes after repair, and you can state the accepted numerical tolerance and dtype limitation.
- **Do Not Study Yet:** Mixed-precision training, loss scaling, custom softmax kernels, and numerical-analysis research.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 19: Logits, softmax, and sampling `[CORE: Track 1]` `[MINOR: Numerical precision and tensor-shape checks]`

> [!NOTE]
> **The Big Picture:** A transformer is a chain of shape-preserving math operations. Treat tensor shapes like the dimensions written on pipes: if one pipe is the wrong size, the next operation either fails loudly or produces a misleading result.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Interpret logits, softmax probabilities, greedy choice, temperature, top-k, top-p, and deterministic versus sampled output.
- **Secondary Focus [MINOR - 30% Weight]:** Numerical precision and tensor-shape checks. small shape and dtype mistakes can silently change model behavior.
- **Mapped Guides & Docs:** Hugging Face Transformers docs, **Model outputs**, URL above. Study logits and generated outputs; skip generation internals.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day19` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Implement greedy and top-k sampling over a fixed logits vector, then compare temperature settings and record selected tokens with a fixed seed.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `src/inference_math/sampling.py`, tests, and `logs/day19-sampling.json`..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Numerical precision and tensor-shape checks: Add one assertion for shape/dtype/device and deliberately make it fail once before restoring it.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `Logits, softmax, and sampling` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not rely on a printed value without checking shape, dtype, device, and tolerance. A tensor can look plausible while having the wrong dimension.

> [!IMPORTANT]
> **Daily boundary:** Greedy output is deterministic, seeded sampling is repeatable, and you can explain how temperature changes the distribution without claiming it improves quality universally.

- **Tangible Deliverable:** `src/inference_math/sampling.py`, tests, and `logs/day19-sampling.json`.
- **STOP WHEN:** Greedy output is deterministic, seeded sampling is repeatable, and you can explain how temperature changes the distribution without claiming it improves quality universally.
- **Do Not Study Yet:** Beam-search research, RLHF, decoding theory, and training-time probability estimation.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 20: Model output trace `[CORE: Track 1]` `[MINOR: Numerical precision and tensor-shape checks]`

> [!NOTE]
> **The Big Picture:** A transformer is a chain of shape-preserving math operations. Treat tensor shapes like the dimensions written on pipes: if one pipe is the wrong size, the next operation either fails loudly or produces a misleading result.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Trace inputs, hidden states, logits, generated IDs, and output text through an actual model request.
- **Secondary Focus [MINOR - 30% Weight]:** Numerical precision and tensor-shape checks. small shape and dtype mistakes can silently change model behavior.
- **Mapped Guides & Docs:** Hugging Face Transformers docs, **Model outputs**, URL above. Study logits, hidden states, and cache concepts; skip fine-tuning.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day20` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Run one small model with output inspection enabled. Record input IDs, selected output IDs, logits shape, hidden-state shape if available, and timing for prompt and generated tokens.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `artifacts/day20-model-output.json` and `notes/day20-forward-trace.md`..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Numerical precision and tensor-shape checks: Add one assertion for shape/dtype/device and deliberately make it fail once before restoring it.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `Model output trace` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not skip the verification step for model output trace. A script that runs once is not yet a reliable engineering result.

> [!IMPORTANT]
> **Daily boundary:** The trace includes all available shapes, the output can be reproduced under greedy decoding, and one mismatch is either fixed or documented as a model limitation.

- **Tangible Deliverable:** `artifacts/day20-model-output.json` and `notes/day20-forward-trace.md`.
- **STOP WHEN:** The trace includes all available shapes, the output can be reproduced under greedy decoding, and one mismatch is either fixed or documented as a model limitation.
- **Do Not Study Yet:** Training loops, gradient inspection, model conversion, and architecture surveys.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 21: Week 3 review and gate `[CORE: Track 1]` `[MINOR: Numerical precision and tensor-shape checks]`

> [!NOTE]
> **The Big Picture:** A transformer is a chain of shape-preserving math operations. Treat tensor shapes like the dimensions written on pipes: if one pipe is the wrong size, the next operation either fails loudly or produces a misleading result.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Demonstrate tensor-shape literacy, attention correctness, causal masking, and sampling behavior.
- **Secondary Focus [MINOR - 30% Weight]:** Numerical precision and tensor-shape checks. small shape and dtype mistakes can silently change model behavior.
- **Mapped Guides & Docs:** Revisit PyTorch **Tensors**, PyTorch **scaled_dot_product_attention**, and Hugging Face **Model outputs**; no new reading.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day21` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Complete a closed-book shape quiz, implement one attention-head function from a signature, repair a removed causal mask, and explain one model-output trace in five minutes.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `gates/week03-report.md`, test output, and annotated tensor diagram..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Numerical precision and tensor-shape checks: Add one assertion for shape/dtype/device and deliberately make it fail once before restoring it.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `Week 3 review and gate` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not skip the verification step for week 3 review and gate. A script that runs once is not yet a reliable engineering result.

> [!IMPORTANT]
> **Daily boundary:** Shape implementation, causal test, sampling test, and oral explanation all pass; otherwise repeat only the failed topic card.

- **Tangible Deliverable:** `gates/week03-report.md`, test output, and annotated tensor diagram.
- **STOP WHEN:** Shape implementation, causal test, sampling test, and oral explanation all pass; otherwise repeat only the failed topic card.
- **Do Not Study Yet:** KV cache, batching, quantization, and inference-engine configuration.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 22: Prefill versus decode `[CORE: Track 1]` `[MINOR: Memory layout and per-token footprint analysis]`

> [!NOTE]
> **The Big Picture:** Prefill is the model reading the prompt; decode is the model writing one new token at a time. The KV cache is like keeping notes from the pages already read so the model does not reread the whole book for every word.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Distinguish prompt prefill from autoregressive decode, token loop behavior, TTFT, ITL, compute work, and memory behavior.
- **Secondary Focus [MINOR - 30% Weight]:** Memory layout and per-token footprint analysis. capacity estimates connect model math to real GPU limits.
- **Mapped Guides & Docs:** Hugging Face Transformers docs, **Model outputs**, URL above; use the model-output and cache concepts only. Skip fine-tuning and trainer material.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day22` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Instrument generation to record prompt processing duration, first generated token, each subsequent token, final response, prompt tokens, and output tokens.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `logs/day22-prefill-decode.jsonl` and `notes/day22-phase-comparison.md`..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Memory layout and per-token footprint analysis: Write down units, dimensions, and one memory-footprint calculation beside the experiment.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `Prefill versus decode` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not compare runs with different prompt/output lengths or forget the factor of two for keys and values. Record units and assumptions beside every number.

> [!IMPORTANT]
> **Daily boundary:** You can calculate TTFT and ITL from the log and explain why prompt length affects prefill while output length affects decode.

- **Tangible Deliverable:** `logs/day22-prefill-decode.jsonl` and `notes/day22-phase-comparison.md`.
- **STOP WHEN:** You can calculate TTFT and ITL from the log and explain why prompt length affects prefill while output length affects decode.
- **Do Not Study Yet:** Speculative decoding, disaggregated serving, and attention-kernel implementation.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 23: Reference autoregressive token loop `[CORE: Track 1]` `[MINOR: Memory layout and per-token footprint analysis]`

> [!NOTE]
> **The Big Picture:** Prefill is the model reading the prompt; decode is the model writing one new token at a time. The KV cache is like keeping notes from the pages already read so the model does not reread the whole book for every word.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Implement one-token-at-a-time generation, stop conditions, maximum output length, and prompt/output accounting.
- **Secondary Focus [MINOR - 30% Weight]:** Memory layout and per-token footprint analysis. capacity estimates connect model math to real GPU limits.
- **Mapped Guides & Docs:** Hugging Face Transformers docs, **Model outputs**, URL above. Study inputs, logits, and generated outputs; skip training.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day23` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Write a small reference loop around the model's forward call, append one token per iteration, stop on EOS or max tokens, and compare with the library generation path.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `src/inference_math/reference_generate.py` and `tests/test_reference_generate.py`..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Memory layout and per-token footprint analysis: Write down units, dimensions, and one memory-footprint calculation beside the experiment.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `Reference autoregressive token loop` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not skip the verification step for reference autoregressive token loop. A script that runs once is not yet a reliable engineering result.

> [!IMPORTANT]
> **Daily boundary:** Greedy output matches the library for three prompts, termination works for EOS and max length, and token counts are correct.

- **Tangible Deliverable:** `src/inference_math/reference_generate.py` and `tests/test_reference_generate.py`.
- **STOP WHEN:** Greedy output matches the library for three prompts, termination works for EOS and max length, and token counts are correct.
- **Do Not Study Yet:** Beam search, speculative decoding, and model parallel generation.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 24: KV-cache layout and correctness `[CORE: Track 1]` `[MINOR: Memory layout and per-token footprint analysis]`

> [!NOTE]
> **The Big Picture:** Prefill is the model reading the prompt; decode is the model writing one new token at a time. The KV cache is like keeping notes from the pages already read so the model does not reread the whole book for every word.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Understand cached keys/values, layer/head dimensions, append-per-token behavior, reuse of prompt history, and cache invalidation.
- **Secondary Focus [MINOR - 30% Weight]:** Memory layout and per-token footprint analysis. capacity estimates connect model math to real GPU limits.
- **Mapped Guides & Docs:** Hugging Face Transformers docs, **Model outputs**, URL above; study cache concepts only. Skip model-specific cache internals.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day24` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Implement a small tensor-level KV cache for a toy attention layer. Run cached and uncached generation with identical inputs and compare every token.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `src/inference_math/kv_cache_reference.py` and `tests/test_kv_cache_reference.py`..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Memory layout and per-token footprint analysis: Write down units, dimensions, and one memory-footprint calculation beside the experiment.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `KV-cache layout and correctness` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not compare runs with different prompt/output lengths or forget the factor of two for keys and values. Record units and assumptions beside every number.

> [!IMPORTANT]
> **Daily boundary:** Cached and uncached outputs match for short and multi-step prompts, and the test catches an incorrect position or stale cache.

- **Tangible Deliverable:** `src/inference_math/kv_cache_reference.py` and `tests/test_kv_cache_reference.py`.
- **STOP WHEN:** Cached and uncached outputs match for short and multi-step prompts, and the test catches an incorrect position or stale cache.
- **Do Not Study Yet:** PagedAttention implementation, prefix caching, cache quantization, and engine source code.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 25: KV memory formula and capacity calculator `[CORE: Track 1]` `[MINOR: Memory layout and per-token footprint analysis]`

> [!NOTE]
> **The Big Picture:** Prefill is the model reading the prompt; decode is the model writing one new token at a time. The KV cache is like keeping notes from the pages already read so the model does not reread the whole book for every word.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Calculate KV memory from layers, KV heads, head dimension, bytes per element, and tokens; estimate concurrent context capacity under a budget.
- **Secondary Focus [MINOR - 30% Weight]:** Memory layout and per-token footprint analysis. capacity estimates connect model math to real GPU limits.
- **Mapped Guides & Docs:** CUDA C Best Practices Guide, **Performance Metrics**, https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/. Study bytes moved and bandwidth concepts; skip architecture tuning.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day25` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Implement the formula `layers * 2 * KV_heads * head_dim * bytes_per_element * tokens`, include weights and safety margin, and generate a table for sequence length and concurrency.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `tools/kv_capacity.py`, `artifacts/day25-capacity.csv`, and `notes/day25-assumptions.md`..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Memory layout and per-token footprint analysis: Write down units, dimensions, and one memory-footprint calculation beside the experiment.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `KV memory formula and capacity calculator` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not compare runs with different prompt/output lengths or forget the factor of two for keys and values. Record units and assumptions beside every number.

> [!IMPORTANT]
> **Daily boundary:** The calculator has unit tests, states every assumption, and predicts a small allocation experiment within an explicitly stated tolerance.

- **Tangible Deliverable:** `tools/kv_capacity.py`, `artifacts/day25-capacity.csv`, and `notes/day25-assumptions.md`.
- **STOP WHEN:** The calculator has unit tests, states every assumption, and predicts a small allocation experiment within an explicitly stated tolerance.
- **Do Not Study Yet:** Allocator fragmentation internals, paged block algorithms, NUMA, and multi-GPU memory placement.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 26: Cached versus uncached measurement `[CORE: Track 1]` `[MINOR: Memory layout and per-token footprint analysis]`

> [!NOTE]
> **The Big Picture:** Prefill is the model reading the prompt; decode is the model writing one new token at a time. The KV cache is like keeping notes from the pages already read so the model does not reread the whole book for every word.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Compare correctness, TTFT, ITL, memory growth, and output length for cached and uncached paths.
- **Secondary Focus [MINOR - 30% Weight]:** Memory layout and per-token footprint analysis. capacity estimates connect model math to real GPU limits.
- **Mapped Guides & Docs:** vLLM docs, **Benchmarking**, https://docs.vllm.ai/en/latest/performance/benchmarking.html. Study workload controls and reported metrics; skip engine-specific tuning for now.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day26` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Run fixed prompts at two prompt lengths and two output lengths, warm up, repeat at least five times, and collect timing/memory data for both paths.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `artifacts/day26-cache-comparison.csv`, chart, and `notes/day26-results.md`..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Memory layout and per-token footprint analysis: Write down units, dimensions, and one memory-footprint calculation beside the experiment.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `Cached versus uncached measurement` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not skip the verification step for cached versus uncached measurement. A script that runs once is not yet a reliable engineering result.

> [!IMPORTANT]
> **Daily boundary:** The report separates correctness from performance, uses repeated runs, and explains one result using the KV formula.

- **Tangible Deliverable:** `artifacts/day26-cache-comparison.csv`, chart, and `notes/day26-results.md`.
- **STOP WHEN:** The report separates correctness from performance, uses repeated runs, and explains one result using the KV formula.
- **Do Not Study Yet:** Continuous batching, paged attention, FlashAttention, and quantization.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 27: Week 4 capacity review `[CORE: Track 1]` `[MINOR: Memory layout and per-token footprint analysis]`

> [!NOTE]
> **The Big Picture:** Prefill is the model reading the prompt; decode is the model writing one new token at a time. The KV cache is like keeping notes from the pages already read so the model does not reread the whole book for every word.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Retrieve prefill/decode, cache correctness, memory sizing, and capacity reasoning.
- **Secondary Focus [MINOR - 30% Weight]:** Memory layout and per-token footprint analysis. capacity estimates connect model math to real GPU limits.
- **Mapped Guides & Docs:** Revisit Hugging Face **Model outputs**, vLLM **Benchmarking**, and CUDA Best Practices **Performance Metrics**; no new reading.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day27` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Given a model configuration and GPU budget, calculate maximum safe context/concurrency, then validate one case experimentally. Repair a seeded off-by-one cache bug.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `gates/week04-report.md`, corrected cache test, and capacity worksheet..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Memory layout and per-token footprint analysis: Write down units, dimensions, and one memory-footprint calculation beside the experiment.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `Week 4 capacity review` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not compare runs with different prompt/output lengths or forget the factor of two for keys and values. Record units and assumptions beside every number.

> [!IMPORTANT]
> **Daily boundary:** The cache test passes, calculation assumptions are explicit, and you can explain TTFT versus ITL without notes.

- **Tangible Deliverable:** `gates/week04-report.md`, corrected cache test, and capacity worksheet.
- **STOP WHEN:** The cache test passes, calculation assumptions are explicit, and you can explain TTFT versus ITL without notes.
- **Do Not Study Yet:** vLLM scheduler internals, paged KV source, multi-GPU, and speculative decoding.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 28: KV-capacity experiment and week gate preparation `[CORE: Track 1]` `[MINOR: Memory layout and per-token footprint analysis]`

> [!NOTE]
> **The Big Picture:** Prefill is the model reading the prompt; decode is the model writing one new token at a time. The KV cache is like keeping notes from the pages already read so the model does not reread the whole book for every word.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Connect the capacity formula to measured allocation, safety margin, and a concrete admission limit.
- **Secondary Focus [MINOR - 30% Weight]:** Memory layout and per-token footprint analysis. capacity estimates connect model math to real GPU limits.
- **Mapped Guides & Docs:** vLLM docs, **Benchmarking**, https://docs.vllm.ai/en/latest/performance/benchmarking.html. Study workload controls and repeated measurement; skip engine source.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day28` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Choose one model and GPU budget, predict the maximum safe sequence/concurrency pair, run a stepped allocation experiment, and record the first failure or safe ceiling.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `artifacts/day28-capacity-experiment.csv` and `notes/day28-capacity-decision.md`..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Memory layout and per-token footprint analysis: Write down units, dimensions, and one memory-footprint calculation beside the experiment.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `KV-capacity experiment and week gate preparation` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not compare runs with different prompt/output lengths or forget the factor of two for keys and values. Record units and assumptions beside every number.

> [!IMPORTANT]
> **Daily boundary:** The predicted and observed ceiling are compared, the discrepancy is explained, and one safe operating limit is written for the next week.

- **Tangible Deliverable:** `artifacts/day28-capacity-experiment.csv` and `notes/day28-capacity-decision.md`.
- **STOP WHEN:** The predicted and observed ceiling are compared, the discrepancy is explained, and one safe operating limit is written for the next week.
- **Do Not Study Yet:** PagedAttention source, allocator tuning, and multi-GPU capacity planning.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 29: vLLM installation and OpenAI-compatible server `[CORE: Track 1]` `[MINOR: Container logs and engine startup diagnosis]`

> [!NOTE]
> **The Big Picture:** An inference engine is the reusable machinery around a model. You are learning to operate one confidently, not to build every engine from scratch; the supporting logs and comparisons help you choose settings rationally.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Launch vLLM, select a model, set dtype and model limits, send a completion/chat request, and read startup logs.
- **Secondary Focus [MINOR - 30% Weight]:** Container logs and engine startup diagnosis. logs tell you why an otherwise correct server did not start.
- **Mapped Guides & Docs:** vLLM docs, **OpenAI-Compatible Server**, https://docs.vllm.ai/en/latest/serving/openai_compatible_server.html. Study launch options, dtype, limits, streaming, and API; skip source modifications.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day29` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Launch the smallest suitable model, call it with curl and the typed client, save the command and logs, and verify deterministic greedy output.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `scripts/run_vllm.sh` or `.ps1`, `logs/day29-vllm-startup.txt`, and `notes/day29-baseline.md`..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Container logs and engine startup diagnosis: Capture startup logs and one process/container status snapshot; label the symptom and likely layer.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `vLLM installation and OpenAI-compatible server` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not skip the verification step for vllm installation and openai-compatible server. A script that runs once is not yet a reliable engineering result.

> [!IMPORTANT]
> **Daily boundary:** The server starts from the documented command, returns a streamed response, and one startup failure is diagnosed from logs.

- **Tangible Deliverable:** `scripts/run_vllm.sh` or `.ps1`, `logs/day29-vllm-startup.txt`, and `notes/day29-baseline.md`.
- **STOP WHEN:** The server starts from the documented command, returns a streamed response, and one startup failure is diagnosed from logs.
- **Do Not Study Yet:** Scheduler source, custom model backends, and every vLLM flag.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 30: vLLM limits, dtype, and model loading `[CORE: Track 1]` `[MINOR: Container logs and engine startup diagnosis]`

> [!NOTE]
> **The Big Picture:** An inference engine is the reusable machinery around a model. You are learning to operate one confidently, not to build every engine from scratch; the supporting logs and comparisons help you choose settings rationally.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Understand GPU memory utilization, max model length, max sequences/tokens, dtype, seed, and model cache behavior.
- **Secondary Focus [MINOR - 30% Weight]:** Container logs and engine startup diagnosis. logs tell you why an otherwise correct server did not start.
- **Mapped Guides & Docs:** vLLM docs, **OpenAI-Compatible Server**, URL above. Study only launch options affecting memory, correctness, and request behavior.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day30` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Run a controlled matrix changing one setting at a time. Record startup success, peak memory, output correctness, and failure message for an intentionally oversized limit.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `artifacts/day30-vllm-config.csv` and `notes/day30-config-findings.md`..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Container logs and engine startup diagnosis: Capture startup logs and one process/container status snapshot; label the symptom and likely layer.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `vLLM limits, dtype, and model loading` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not skip the verification step for vllm limits, dtype, and model loading. A script that runs once is not yet a reliable engineering result.

> [!IMPORTANT]
> **Daily boundary:** You can select safe settings for a stated GPU budget and explain one failure from a measured or logged cause.

- **Tangible Deliverable:** `artifacts/day30-vllm-config.csv` and `notes/day30-config-findings.md`.
- **STOP WHEN:** You can select safe settings for a stated GPU budget and explain one failure from a measured or logged cause.
- **Do Not Study Yet:** Custom schedulers, engine compilation, and source-level memory allocator changes.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 31: vLLM streaming and API compatibility `[CORE: Track 1]` `[MINOR: Container logs and engine startup diagnosis]`

> [!NOTE]
> **The Big Picture:** An inference engine is the reusable machinery around a model. You are learning to operate one confidently, not to build every engine from scratch; the supporting logs and comparisons help you choose settings rationally.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Use streaming responses, request parameters, usage fields, error schemas, and client cancellation.
- **Secondary Focus [MINOR - 30% Weight]:** Container logs and engine startup diagnosis. logs tell you why an otherwise correct server did not start.
- **Mapped Guides & Docs:** vLLM docs, **OpenAI-Compatible Server**, URL above. Study streaming and request parameters; skip compatibility edge cases outside the chosen endpoint.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day31` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Add streaming to the typed client, capture first chunk and final chunk, cancel after a token threshold, and test malformed model/parameter requests.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `tests/test_vllm_streaming.py` and `logs/day31-streaming.jsonl`..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Container logs and engine startup diagnosis: Capture startup logs and one process/container status snapshot; label the symptom and likely layer.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `vLLM streaming and API compatibility` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not confuse a cancelled client with a completed request. Check task state and server logs, then verify cleanup rather than trusting the HTTP status alone.

> [!IMPORTANT]
> **Daily boundary:** Normal, malformed, timeout, and cancellation cases produce classified results and no hanging client task.

- **Tangible Deliverable:** `tests/test_vllm_streaming.py` and `logs/day31-streaming.jsonl`.
- **STOP WHEN:** Normal, malformed, timeout, and cancellation cases produce classified results and no hanging client task.
- **Do Not Study Yet:** WebSocket protocol internals, OpenAI SDK internals, and multi-tenant gateway design.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 32: Triton comparative deployment `[CORE: Track 1]` `[MINOR: Container logs and engine startup diagnosis]`

> [!NOTE]
> **The Big Picture:** An inference engine is the reusable machinery around a model. You are learning to operate one confidently, not to build every engine from scratch; the supporting logs and comparisons help you choose settings rationally.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Understand Triton server/model-repository concepts, model configuration, metrics, and how its deployment model differs from vLLM.
- **Secondary Focus [MINOR - 30% Weight]:** Container logs and engine startup diagnosis. logs tell you why an otherwise correct server did not start.
- **Mapped Guides & Docs:** NVIDIA Triton Inference Server, **User Guide**, https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/. Study server/model-repository concepts and metrics; skip custom backends.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day32` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Inspect or run a minimal Triton example if supported. Record model repository structure, endpoint shape, startup behavior, and one metric; compare it with the vLLM path.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `notes/day32-triton-comparison.md` and `artifacts/day32-engine-notes.json`..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Container logs and engine startup diagnosis: Capture startup logs and one process/container status snapshot; label the symptom and likely layer.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `Triton comparative deployment` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not skip the verification step for triton comparative deployment. A script that runs once is not yet a reliable engineering result.

> [!IMPORTANT]
> **Daily boundary:** You can state when Triton is useful, what it does not provide automatically for LLM serving, and one evidence-backed reason to keep vLLM primary.

- **Tangible Deliverable:** `notes/day32-triton-comparison.md` and `artifacts/day32-engine-notes.json`.
- **STOP WHEN:** You can state when Triton is useful, what it does not provide automatically for LLM serving, and one evidence-backed reason to keep vLLM primary.
- **Do Not Study Yet:** Triton backend development, ensemble internals, and scheduler source.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 33: SGLang awareness and engine choice `[CORE: Track 1]` `[MINOR: Container logs and engine startup diagnosis]`

> [!NOTE]
> **The Big Picture:** An inference engine is the reusable machinery around a model. You are learning to operate one confidently, not to build every engine from scratch; the supporting logs and comparisons help you choose settings rationally.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Compare vLLM and SGLang at the deployment/feature level without starting a framework collection project.
- **Secondary Focus [MINOR - 30% Weight]:** Container logs and engine startup diagnosis. logs tell you why an otherwise correct server did not start.
- **Mapped Guides & Docs:** SGLang docs, **Quick Start**, https://docs.sglang.ai/start/quickstart.html. Study deployment shape and intended use; skip internals.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day33` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Read the quick start, record model/API assumptions, and build an engine decision matrix across interactive serving, prefix reuse, compatibility, and operational complexity.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `artifacts/day33-engine-selection.md`..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Container logs and engine startup diagnosis: Capture startup logs and one process/container status snapshot; label the symptom and likely layer.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `SGLang awareness and engine choice` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not skip the verification step for sglang awareness and engine choice. A script that runs once is not yet a reliable engineering result.

> [!IMPORTANT]
> **Daily boundary:** The matrix contains a primary choice, an alternative, evidence, unknowns, and a retest condition for the chosen workload.

- **Tangible Deliverable:** `artifacts/day33-engine-selection.md`.
- **STOP WHEN:** The matrix contains a primary choice, an alternative, evidence, unknowns, and a retest condition for the chosen workload.
- **Do Not Study Yet:** SGLang source, every benchmark claim, and serving-framework API memorization.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 34: vLLM configuration mini-lab `[CORE: Track 1]` `[MINOR: Container logs and engine startup diagnosis]`

> [!NOTE]
> **The Big Picture:** An inference engine is the reusable machinery around a model. You are learning to operate one confidently, not to build every engine from scratch; the supporting logs and comparisons help you choose settings rationally.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Apply vLLM settings to one workload and observe memory, latency, throughput, and failure behavior.
- **Secondary Focus [MINOR - 30% Weight]:** Container logs and engine startup diagnosis. logs tell you why an otherwise correct server did not start.
- **Mapped Guides & Docs:** vLLM docs, **OpenAI-Compatible Server**, URL above. Study only the settings selected for the experiment.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day34` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Choose three configurations, keep model and workload fixed, warm up, run five repetitions at one concurrency, and record startup, output equality, peak memory, TTFT, and throughput.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `artifacts/day34-vllm-mini-lab.csv`, chart, and `notes/day34-choice.md`..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Container logs and engine startup diagnosis: Capture startup logs and one process/container status snapshot; label the symptom and likely layer.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `vLLM configuration mini-lab` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not skip the verification step for vllm configuration mini-lab. A script that runs once is not yet a reliable engineering result.

> [!IMPORTANT]
> **Daily boundary:** Every configuration has a pass/fail result and the selected configuration meets the stated memory and correctness constraints.

- **Tangible Deliverable:** `artifacts/day34-vllm-mini-lab.csv`, chart, and `notes/day34-choice.md`.
- **STOP WHEN:** Every configuration has a pass/fail result and the selected configuration meets the stated memory and correctness constraints.
- **Do Not Study Yet:** Large-model fleet tuning, prefix caching, multi-GPU, and kernel tuning.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 35: Week 5 review and gate `[CORE: Track 1]` `[MINOR: Container logs and engine startup diagnosis]`

> [!NOTE]
> **The Big Picture:** An inference engine is the reusable machinery around a model. You are learning to operate one confidently, not to build every engine from scratch; the supporting logs and comparisons help you choose settings rationally.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Demonstrate hands-on vLLM deployment and bounded comparative awareness of Triton and SGLang.
- **Secondary Focus [MINOR - 30% Weight]:** Container logs and engine startup diagnosis. logs tell you why an otherwise correct server did not start.
- **Mapped Guides & Docs:** Revisit vLLM **OpenAI-Compatible Server**, Triton **User Guide**, and SGLang **Quick Start**; no new reading.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day35` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Rebuild the server command, send a streaming request, intentionally exceed a configured limit, diagnose the failure, and defend the engine choice in five minutes.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `gates/week05-report.md`, configuration matrix, and corrected failure log..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Container logs and engine startup diagnosis: Capture startup logs and one process/container status snapshot; label the symptom and likely layer.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `Week 5 review and gate` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not skip the verification step for week 5 review and gate. A script that runs once is not yet a reliable engineering result.

> [!IMPORTANT]
> **Daily boundary:** Clean start, correct response, controlled failure diagnosis, and engine choice defense all pass.

- **Tangible Deliverable:** `gates/week05-report.md`, configuration matrix, and corrected failure log.
- **STOP WHEN:** Clean start, correct response, controlled failure diagnosis, and engine choice defense all pass.
- **Do Not Study Yet:** vLLM source modifications, custom Triton backends, and SGLang internals.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 36: Benchmark harness contract `[CORE: Track 1]` `[MINOR: Benchmark metadata and statistical hygiene]`

> [!NOTE]
> **The Big Picture:** A benchmark is an experiment, not a speed advertisement. Like timing a runner, you must warm up, repeat the run, control the course, and report slow as well as typical finishes.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Define benchmark inputs, warm-up, steady state, repetitions, metadata, output schema, and failure recording.
- **Secondary Focus [MINOR - 30% Weight]:** Benchmark metadata and statistical hygiene. good measurements need controlled conditions and honest summaries.
- **Mapped Guides & Docs:** vLLM docs, **Benchmarking**, https://docs.vllm.ai/en/latest/performance/benchmarking.html. Study workload controls, warm-up, and reported metrics.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day36` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Extend the client into a CLI accepting model URL, prompt file, output limit, concurrency, repetitions, and seed. Write JSONL records with environment metadata.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `tools/bench_inference.py`, `schemas/benchmark_record.json`, and `README-benchmark.md`..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Benchmark metadata and statistical hygiene: Record hardware, software, model, workload, warm-up, repetition count, and failures in the run manifest.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `Benchmark harness contract` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not report one fast run as a performance result. Exclude warm-up, repeat the test, keep the workload fixed, and record failures and percentiles.

> [!IMPORTANT]
> **Daily boundary:** The harness can run five warm-up and five measured requests, records failures without aborting the batch, and produces valid JSONL.

- **Tangible Deliverable:** `tools/bench_inference.py`, `schemas/benchmark_record.json`, and `README-benchmark.md`.
- **STOP WHEN:** The harness can run five warm-up and five measured requests, records failures without aborting the batch, and produces valid JSONL.
- **Do Not Study Yet:** Distributed load generators, statistical significance testing, and benchmark-suite engineering.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 37: TTFT and ITL measurement `[CORE: Track 1]` `[MINOR: Benchmark metadata and statistical hygiene]`

> [!NOTE]
> **The Big Picture:** A benchmark is an experiment, not a speed advertisement. Like timing a runner, you must warm up, repeat the run, control the course, and report slow as well as typical finishes.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Measure time to first token, inter-token latency, total latency, prompt tokens, output tokens, and tokens/sec.
- **Secondary Focus [MINOR - 30% Weight]:** Benchmark metadata and statistical hygiene. good measurements need controlled conditions and honest summaries.
- **Mapped Guides & Docs:** vLLM docs, **Benchmarking**, URL above. Study metric definitions and workload controls; skip unrelated benchmark modes.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day37` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Instrument streamed chunks, calculate TTFT, per-token deltas, mean ITL, total latency, and output tokens/sec. Validate calculations against a hand-computed three-token trace.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `src/inference_client/metrics.py`, unit tests, and `artifacts/day37-latency.jsonl`..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Benchmark metadata and statistical hygiene: Record hardware, software, model, workload, warm-up, repetition count, and failures in the run manifest.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `TTFT and ITL measurement` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not skip the verification step for ttft and itl measurement. A script that runs once is not yet a reliable engineering result.

> [!IMPORTANT]
> **Daily boundary:** Hand calculation and program agree, warm-up is excluded, and missing/empty streams produce an explicit failure record.

- **Tangible Deliverable:** `src/inference_client/metrics.py`, unit tests, and `artifacts/day37-latency.jsonl`.
- **STOP WHEN:** Hand calculation and program agree, warm-up is excluded, and missing/empty streams produce an explicit failure record.
- **Do Not Study Yet:** Tail-latency theory, tracing systems, and kernel timestamps.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 38: Percentiles and failure rate `[CORE: Track 1]` `[MINOR: Benchmark metadata and statistical hygiene]`

> [!NOTE]
> **The Big Picture:** A benchmark is an experiment, not a speed advertisement. Like timing a runner, you must warm up, repeat the run, control the course, and report slow as well as typical finishes.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Compute p50, p95, p99, throughput, failure rate, and sample count without hiding outliers.
- **Secondary Focus [MINOR - 30% Weight]:** Benchmark metadata and statistical hygiene. good measurements need controlled conditions and honest summaries.
- **Mapped Guides & Docs:** vLLM docs, **Benchmarking**, URL above. Study reported latency/throughput fields; use Python standard-library statistics as implementation support.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day38` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Aggregate the Day 37 JSONL, implement percentile calculation with a documented convention, separate successful and failed requests, and generate a summary table.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `tools/summarize_benchmark.py`, `artifacts/day38-summary.json`, and `notes/day38-percentiles.md`..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Benchmark metadata and statistical hygiene: Record hardware, software, model, workload, warm-up, repetition count, and failures in the run manifest.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `Percentiles and failure rate` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not report one fast run as a performance result. Exclude warm-up, repeat the test, keep the workload fixed, and record failures and percentiles.

> [!IMPORTANT]
> **Daily boundary:** Summary includes p50/p95/p99, throughput, failure rate, count, and the percentile convention; a synthetic outlier test passes.

- **Tangible Deliverable:** `tools/summarize_benchmark.py`, `artifacts/day38-summary.json`, and `notes/day38-percentiles.md`.
- **STOP WHEN:** Summary includes p50/p95/p99, throughput, failure rate, count, and the percentile convention; a synthetic outlier test passes.
- **Do Not Study Yet:** Confidence intervals, A/B experiment design, and online telemetry aggregation.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 39: Concurrency sweep `[CORE: Track 1]` `[MINOR: Benchmark metadata and statistical hygiene]`

> [!NOTE]
> **The Big Picture:** A benchmark is an experiment, not a speed advertisement. Like timing a runner, you must warm up, repeat the run, control the course, and report slow as well as typical finishes.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Observe how concurrency changes queueing, TTFT, ITL, throughput, utilization, and failures.
- **Secondary Focus [MINOR - 30% Weight]:** Benchmark metadata and statistical hygiene. good measurements need controlled conditions and honest summaries.
- **Mapped Guides & Docs:** vLLM docs, **Benchmarking**, URL above. Study workload controls; skip engine internals.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day39` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Run concurrency 1, 2, 4, and the highest safe value with fixed prompts/output limits. Keep five measured repetitions per setting and plot latency versus throughput.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `artifacts/day39-concurrency.csv`, plot, and `notes/day39-sweep.md`..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Benchmark metadata and statistical hygiene: Record hardware, software, model, workload, warm-up, repetition count, and failures in the run manifest.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `Concurrency sweep` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not skip the verification step for concurrency sweep. A script that runs once is not yet a reliable engineering result.

> [!IMPORTANT]
> **Daily boundary:** The sweep identifies a saturation or failure point and explains it using at least two measured signals.

- **Tangible Deliverable:** `artifacts/day39-concurrency.csv`, plot, and `notes/day39-sweep.md`.
- **STOP WHEN:** The sweep identifies a saturation or failure point and explains it using at least two measured signals.
- **Do Not Study Yet:** Autoscaling, queue scheduler source, and multi-node load generation.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 40: Benchmark reproducibility and metadata `[CORE: Track 1]` `[MINOR: Benchmark metadata and statistical hygiene]`

> [!NOTE]
> **The Big Picture:** A benchmark is an experiment, not a speed advertisement. Like timing a runner, you must warm up, repeat the run, control the course, and report slow as well as typical finishes.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Control model, software, hardware, prompt lengths, output lengths, warm-up, repetition count, and failure policy.
- **Secondary Focus [MINOR - 30% Weight]:** Benchmark metadata and statistical hygiene. good measurements need controlled conditions and honest summaries.
- **Mapped Guides & Docs:** vLLM docs, **Benchmarking**, URL above. Study reproducibility controls; skip benchmark implementation details not used by the harness.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day40` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Add a metadata manifest containing GPU/CPU, driver/runtime, model revision, command, git commit, input distribution, and timestamp. Re-run after restarting the server and compare variance.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `artifacts/day40-run-manifest.json`, `artifacts/day40-repeat.csv`, and `notes/day40-variance.md`..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Benchmark metadata and statistical hygiene: Record hardware, software, model, workload, warm-up, repetition count, and failures in the run manifest.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `Benchmark reproducibility and metadata` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not report one fast run as a performance result. Exclude warm-up, repeat the test, keep the workload fixed, and record failures and percentiles.

> [!IMPORTANT]
> **Daily boundary:** Another shell can reproduce the run and the report distinguishes environmental variance from a real configuration change.

- **Tangible Deliverable:** `artifacts/day40-run-manifest.json`, `artifacts/day40-repeat.csv`, and `notes/day40-variance.md`.
- **STOP WHEN:** Another shell can reproduce the run and the report distinguishes environmental variance from a real configuration change.
- **Do Not Study Yet:** Distributed reproducibility, benchmark databases, and formal experimental design.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 41: Week 6 review and gate `[CORE: Track 1]` `[MINOR: Benchmark metadata and statistical hygiene]`

> [!NOTE]
> **The Big Picture:** A benchmark is an experiment, not a speed advertisement. Like timing a runner, you must warm up, repeat the run, control the course, and report slow as well as typical finishes.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Defend the benchmark methodology and interpret a latency-throughput curve.
- **Secondary Focus [MINOR - 30% Weight]:** Benchmark metadata and statistical hygiene. good measurements need controlled conditions and honest summaries.
- **Mapped Guides & Docs:** Revisit vLLM **Benchmarking**; no new reading.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day41` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Run a clean benchmark, calculate metrics independently for one small sample, identify one outlier, and answer a five-minute review explaining warm-up, p95, ITL, and failure rate.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `gates/week06-report.md`, final JSON/CSV benchmark, and one chart..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Benchmark metadata and statistical hygiene: Record hardware, software, model, workload, warm-up, repetition count, and failures in the run manifest.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `Week 6 review and gate` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not skip the verification step for week 6 review and gate. A script that runs once is not yet a reliable engineering result.

> [!IMPORTANT]
> **Daily boundary:** The benchmark is reproducible, metric calculations are correct, and the learner can reject an unfair benchmark claim.

- **Tangible Deliverable:** `gates/week06-report.md`, final JSON/CSV benchmark, and one chart.
- **STOP WHEN:** The benchmark is reproducible, metric calculations are correct, and the learner can reject an unfair benchmark claim.
- **Do Not Study Yet:** Roofline modeling, Nsight, quantization, and distributed benchmarking.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 42: Week 6 benchmark gate rerun `[CORE: Track 1]` `[MINOR: Benchmark metadata and statistical hygiene]`

> [!NOTE]
> **The Big Picture:** A benchmark is an experiment, not a speed advertisement. Like timing a runner, you must warm up, repeat the run, control the course, and report slow as well as typical finishes.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Prove that the benchmark survives a clean restart and preserves its metric definitions and metadata.
- **Secondary Focus [MINOR - 30% Weight]:** Benchmark metadata and statistical hygiene. good measurements need controlled conditions and honest summaries.
- **Mapped Guides & Docs:** vLLM docs, **Benchmarking**, https://docs.vllm.ai/en/latest/performance/benchmarking.html. Revisit warm-up, workload controls, and reported metrics; read no new material.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day42` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Stop and restart the server, rerun the selected concurrency sweep, compare manifests, and investigate one variance beyond the expected range.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `gates/week06-rerun.md`, `artifacts/day42-rerun.csv`, and a variance note..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Benchmark metadata and statistical hygiene: Record hardware, software, model, workload, warm-up, repetition count, and failures in the run manifest.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `Week 6 benchmark gate rerun` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not report one fast run as a performance result. Exclude warm-up, repeat the test, keep the workload fixed, and record failures and percentiles.

> [!IMPORTANT]
> **Daily boundary:** The rerun is reproducible, variance is classified as expected or actionable, and the benchmark is ready for profiling.

- **Tangible Deliverable:** `gates/week06-rerun.md`, `artifacts/day42-rerun.csv`, and a variance note.
- **STOP WHEN:** The rerun is reproducible, variance is classified as expected or actionable, and the benchmark is ready for profiling.
- **Do Not Study Yet:** Automated tuning, distributed load generation, and profiler internals.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 43: Weight and KV memory accounting `[CORE: Track 1]` `[MINOR: Hardware telemetry and timeline evidence]`

> [!NOTE]
> **The Big Picture:** Performance debugging is detective work. A GPU that looks idle may be waiting for the CPU, a copy, or a synchronization point, so the timeline is the evidence that tells you which suspect to test.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Estimate weight memory, KV memory, bytes moved, memory budget, and safety margin for a serving workload.
- **Secondary Focus [MINOR - 30% Weight]:** Hardware telemetry and timeline evidence. system tools turn a performance guess into a testable explanation.
- **Mapped Guides & Docs:** NVIDIA, **CUDA C Best Practices Guide: Performance Metrics**, https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/. Study bandwidth, arithmetic intensity, and measurement caveats; skip architecture tuning.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day43` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Extend the capacity calculator to include parameter count/dtype, KV cache, runtime overhead, and requested concurrency. Compare estimated and observed peak memory.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `tools/memory_budget.py`, `artifacts/day42-memory-budget.csv`, and `notes/day42-memory.md`..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Hardware telemetry and timeline evidence: Capture the relevant CPU/GPU/telemetry observation and state what evidence would falsify the primary hypothesis.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `Weight and KV memory accounting` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not compare runs with different prompt/output lengths or forget the factor of two for keys and values. Record units and assumptions beside every number.

> [!IMPORTANT]
> **Daily boundary:** The budget lists assumptions, predicts whether a workload fits, and explains any observed discrepancy using evidence.

- **Tangible Deliverable:** `tools/memory_budget.py`, `artifacts/day42-memory-budget.csv`, and `notes/day42-memory.md`.
- **STOP WHEN:** The budget lists assumptions, predicts whether a workload fits, and explains any observed discrepancy using evidence.
- **Do Not Study Yet:** Allocator internals, memory compression research, and GPU architecture reverse engineering.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 44: Arithmetic intensity and roofline hypothesis `[CORE: Track 1]` `[MINOR: Hardware telemetry and timeline evidence]`

> [!NOTE]
> **The Big Picture:** Performance debugging is detective work. A GPU that looks idle may be waiting for the CPU, a copy, or a synchronization point, so the timeline is the evidence that tells you which suspect to test.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Understand FLOPs, bytes moved, arithmetic intensity, bandwidth ceiling, compute ceiling, and why a roofline is a hypothesis tool.
- **Secondary Focus [MINOR - 30% Weight]:** Hardware telemetry and timeline evidence. system tools turn a performance guess into a testable explanation.
- **Mapped Guides & Docs:** NVIDIA, **CUDA C Best Practices Guide: Performance Metrics**, URL above. Study bandwidth and arithmetic intensity; skip advanced architecture metrics.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day44` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Estimate arithmetic intensity for one matrix/attention stage, record hardware bandwidth/compute specifications, and write two competing bottleneck hypotheses.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `notes/day43-roofline.md` and `artifacts/day43-roofline.csv`..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Hardware telemetry and timeline evidence: Capture the relevant CPU/GPU/telemetry observation and state what evidence would falsify the primary hypothesis.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `Arithmetic intensity and roofline hypothesis` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not report one fast run as a performance result. Exclude warm-up, repeat the test, keep the workload fixed, and record failures and percentiles.

> [!IMPORTANT]
> **Daily boundary:** Each hypothesis names a measurable signal and a condition that would falsify it; no claim is made from FLOPs alone.

- **Tangible Deliverable:** `notes/day43-roofline.md` and `artifacts/day43-roofline.csv`.
- **STOP WHEN:** Each hypothesis names a measurable signal and a condition that would falsify it; no claim is made from FLOPs alone.
- **Do Not Study Yet:** Formal roofline proof, occupancy calculators, and kernel-level optimization.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 45: Nsight Systems CLI capture `[CORE: Track 1]` `[MINOR: Hardware telemetry and timeline evidence]`

> [!NOTE]
> **The Big Picture:** Performance debugging is detective work. A GPU that looks idle may be waiting for the CPU, a copy, or a synchronization point, so the timeline is the evidence that tells you which suspect to test.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Capture a timeline, identify CPU launch, host-device copy, synchronization, and GPU execution tracks.
- **Secondary Focus [MINOR - 30% Weight]:** Hardware telemetry and timeline evidence. system tools turn a performance guess into a testable explanation.
- **Mapped Guides & Docs:** NVIDIA, **Nsight Systems User Guide: Command Line Options**, https://docs.nvidia.com/nsight-systems/UserGuide/index.html. Study CLI capture and timeline tracks; skip deep kernel analysis.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day45` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Run an `nsys profile` capture around a representative PyTorch/vLLM request, save the report, and annotate one interval with request timestamps.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `profiles/day44-serving.nsys-rep` or documented fallback trace, `notes/day44-trace.md`..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Hardware telemetry and timeline evidence: Capture the relevant CPU/GPU/telemetry observation and state what evidence would falsify the primary hypothesis.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `Nsight Systems CLI capture` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not report one fast run as a performance result. Exclude warm-up, repeat the test, keep the workload fixed, and record failures and percentiles.

> [!IMPORTANT]
> **Daily boundary:** A trace opens, one request interval is correlated to CPU/GPU activity, and you can name one unknown requiring more instrumentation.

- **Tangible Deliverable:** `profiles/day44-serving.nsys-rep` or documented fallback trace, `notes/day44-trace.md`.
- **STOP WHEN:** A trace opens, one request interval is correlated to CPU/GPU activity, and you can name one unknown requiring more instrumentation.
- **Do Not Study Yet:** SASS, Nsight Compute, occupancy micro-optimization, and custom kernels.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 46: CPU launch stalls and host-device copies `[CORE: Track 1]` `[MINOR: Hardware telemetry and timeline evidence]`

> [!NOTE]
> **The Big Picture:** Performance debugging is detective work. A GPU that looks idle may be waiting for the CPU, a copy, or a synchronization point, so the timeline is the evidence that tells you which suspect to test.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Distinguish CPU launch gaps, host-device transfer time, synchronization gaps, and actual GPU execution.
- **Secondary Focus [MINOR - 30% Weight]:** Hardware telemetry and timeline evidence. system tools turn a performance guess into a testable explanation.
- **Mapped Guides & Docs:** NVIDIA, **Nsight Systems User Guide: Command Line Options**, URL above; CUDA Best Practices **Performance Metrics**, URL above. Study only timeline and bandwidth concepts.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day46` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Capture a workload with a deliberately introduced synchronization or copy. Compare the trace with the normal path and calculate the changed interval.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `profiles/day45-before.nsys-rep`, `profiles/day45-after.nsys-rep`, and `notes/day45-stall-analysis.md`..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Hardware telemetry and timeline evidence: Capture the relevant CPU/GPU/telemetry observation and state what evidence would falsify the primary hypothesis.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `CPU launch stalls and host-device copies` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not skip the verification step for cpu launch stalls and host-device copies. A script that runs once is not yet a reliable engineering result.

> [!IMPORTANT]
> **Daily boundary:** The report identifies the introduced cause from the trace and does not label all idle GPU time as a GPU kernel problem.

- **Tangible Deliverable:** `profiles/day45-before.nsys-rep`, `profiles/day45-after.nsys-rep`, and `notes/day45-stall-analysis.md`.
- **STOP WHEN:** The report identifies the introduced cause from the trace and does not label all idle GPU time as a GPU kernel problem.
- **Do Not Study Yet:** Stream programming, kernel fusion, and CUDA graph internals.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 47: One bounded tuning experiment `[CORE: Track 1]` `[MINOR: Hardware telemetry and timeline evidence]`

> [!NOTE]
> **The Big Picture:** Performance debugging is detective work. A GPU that looks idle may be waiting for the CPU, a copy, or a synchronization point, so the timeline is the evidence that tells you which suspect to test.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Use a baseline, change one variable, remeasure, and decide whether the result is meaningful.
- **Secondary Focus [MINOR - 30% Weight]:** Hardware telemetry and timeline evidence. system tools turn a performance guess into a testable explanation.
- **Mapped Guides & Docs:** vLLM docs, **Benchmarking**, https://docs.vllm.ai/en/latest/performance/benchmarking.html; NVIDIA Nsight Systems CLI guide, URL above. Study fair comparison and trace capture.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day47` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Select one safe variable such as concurrency, max batched tokens, dtype, or request length. Form a prediction, run baseline/change with five repetitions, capture a trace if useful, and report the result.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `artifacts/day46-tuning.csv`, `profiles/day46-tuning.nsys-rep` if applicable, and `notes/day46-experiment.md`..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Hardware telemetry and timeline evidence: Capture the relevant CPU/GPU/telemetry observation and state what evidence would falsify the primary hypothesis.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `One bounded tuning experiment` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not skip the verification step for one bounded tuning experiment. A script that runs once is not yet a reliable engineering result.

> [!IMPORTANT]
> **Daily boundary:** The experiment changes one variable, includes correctness, reports latency/throughput/memory, and concludes improve/regress/no meaningful change.

- **Tangible Deliverable:** `artifacts/day46-tuning.csv`, `profiles/day46-tuning.nsys-rep` if applicable, and `notes/day46-experiment.md`.
- **STOP WHEN:** The experiment changes one variable, includes correctness, reports latency/throughput/memory, and concludes improve/regress/no meaningful change.
- **Do Not Study Yet:** Multi-variable search, auto-tuning, custom CUDA, and engine source changes.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 48: Second bounded tuning experiment `[CORE: Track 1]` `[MINOR: Hardware telemetry and timeline evidence]`

> [!NOTE]
> **The Big Picture:** Performance debugging is detective work. A GPU that looks idle may be waiting for the CPU, a copy, or a synchronization point, so the timeline is the evidence that tells you which suspect to test.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Test whether the first tuning result generalizes across one workload dimension without turning the exercise into open-ended optimization.
- **Secondary Focus [MINOR - 30% Weight]:** Hardware telemetry and timeline evidence. system tools turn a performance guess into a testable explanation.
- **Mapped Guides & Docs:** vLLM docs, **Benchmarking**, https://docs.vllm.ai/en/latest/performance/benchmarking.html; NVIDIA, **Nsight Systems User Guide: Command Line Options**, https://docs.nvidia.com/nsight-systems/UserGuide/index.html. Study fair comparison and one timeline capture.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day48` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Keep the successful or rejected change from Day 47, vary one input length or concurrency condition, rerun baseline/change with five repetitions, and compare the bottleneck signal.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `artifacts/day48-generalization.csv` and `notes/day48-tuning-boundary.md`..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Hardware telemetry and timeline evidence: Capture the relevant CPU/GPU/telemetry observation and state what evidence would falsify the primary hypothesis.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `Second bounded tuning experiment` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not skip the verification step for second bounded tuning experiment. A script that runs once is not yet a reliable engineering result.

> [!IMPORTANT]
> **Daily boundary:** You can state whether the change is workload-specific, general, or inconclusive and have a measured reason to stop further tuning.

- **Tangible Deliverable:** `artifacts/day48-generalization.csv` and `notes/day48-tuning-boundary.md`.
- **STOP WHEN:** You can state whether the change is workload-specific, general, or inconclusive and have a measured reason to stop further tuning.
- **Do Not Study Yet:** Auto-tuners, kernel fusion, CUDA graphs, and profiler-driven rabbit holes.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 49: Week 7 review and gate `[CORE: Track 1]` `[MINOR: Hardware telemetry and timeline evidence]`

> [!NOTE]
> **The Big Picture:** Performance debugging is detective work. A GPU that looks idle may be waiting for the CPU, a copy, or a synchronization point, so the timeline is the evidence that tells you which suspect to test.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Defend a bottleneck hypothesis using memory accounting, roofline reasoning, benchmark data, and a timeline.
- **Secondary Focus [MINOR - 30% Weight]:** Hardware telemetry and timeline evidence. system tools turn a performance guess into a testable explanation.
- **Mapped Guides & Docs:** Revisit CUDA Best Practices **Performance Metrics**, Nsight Systems CLI guide, and vLLM **Benchmarking**; no new reading.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day49` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Present the baseline, hypothesis, falsifying signal, trace, tuning change, and final decision in five minutes. Repair one intentionally misleading chart label.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `gates/week07-report.md`, final profile, and corrected chart..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Hardware telemetry and timeline evidence: Capture the relevant CPU/GPU/telemetry observation and state what evidence would falsify the primary hypothesis.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `Week 7 review and gate` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not skip the verification step for week 7 review and gate. A script that runs once is not yet a reliable engineering result.

> [!IMPORTANT]
> **Daily boundary:** The hypothesis is supported or rejected by evidence and the learner can identify what was not measured.

- **Tangible Deliverable:** `gates/week07-report.md`, final profile, and corrected chart.
- **STOP WHEN:** The hypothesis is supported or rejected by evidence and the learner can identify what was not measured.
- **Do Not Study Yet:** Nsight Compute, CUDA kernel authoring, FlashAttention, and GPU microarchitecture research.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 50: FastAPI service skeleton and typed settings `[CORE: Track 1]` `[MINOR: Signals, logs, and service lifecycle]`

> [!NOTE]
> **The Big Picture:** A service is more than a successful response. It must say whether it is ready, stream work, enforce deadlines, and leave no unfinished work behind when it shuts down.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Organize an HTTP service, typed settings, startup/shutdown hooks, request validation, and structured error responses.
- **Secondary Focus [MINOR - 30% Weight]:** Signals, logs, and service lifecycle. a useful endpoint must also stop, fail, and recover predictably.
- **Mapped Guides & Docs:** FastAPI docs, **Concurrency and async / await**, https://fastapi.tiangolo.com/async/. Study async endpoints, streaming, exceptions, and dependencies; skip framework internals.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day50` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Create `service/` with typed settings, `/healthz`, `/readyz`, and `/generate` endpoints. Add request IDs, validation, and a fake backend interface.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `service/app.py`, `service/settings.py`, and `tests/test_service_contract.py`..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Signals, logs, and service lifecycle: Send a signal or lifecycle event, inspect structured logs, and verify that no task or process is stranded.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `FastAPI service skeleton and typed settings` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not skip the verification step for fastapi service skeleton and typed settings. A script that runs once is not yet a reliable engineering result.

> [!IMPORTANT]
> **Daily boundary:** Valid requests return a typed response, invalid requests return controlled errors, and health/readiness are distinct endpoints.

- **Tangible Deliverable:** `service/app.py`, `service/settings.py`, and `tests/test_service_contract.py`.
- **STOP WHEN:** Valid requests return a typed response, invalid requests return controlled errors, and health/readiness are distinct endpoints.
- **Do Not Study Yet:** Service mesh, GraphQL, framework internals, and authentication systems.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 51: Streaming endpoint and client cancellation `[CORE: Track 1]` `[MINOR: Signals, logs, and service lifecycle]`

> [!NOTE]
> **The Big Picture:** A service is more than a successful response. It must say whether it is ready, stream work, enforce deadlines, and leave no unfinished work behind when it shuts down.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Stream tokens/chunks, handle slow clients, propagate cancellation, and close resources.
- **Secondary Focus [MINOR - 30% Weight]:** Signals, logs, and service lifecycle. a useful endpoint must also stop, fail, and recover predictably.
- **Mapped Guides & Docs:** FastAPI docs, **Concurrency and async / await**, URL above. Study async endpoints and streaming; skip dependency-injection internals.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day51` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Replace the fake single response with an async generator. Stream five chunks, cancel after two from the client, and test that the backend task is cancelled and logged.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `service/streaming.py`, `tests/test_streaming_cancel.py`, and `logs/day49-cancel.jsonl`..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Signals, logs, and service lifecycle: Send a signal or lifecycle event, inspect structured logs, and verify that no task or process is stranded.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `Streaming endpoint and client cancellation` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not confuse a cancelled client with a completed request. Check task state and server logs, then verify cleanup rather than trusting the HTTP status alone.

> [!IMPORTANT]
> **Daily boundary:** Normal stream, client cancellation, backend exception, and disconnect all terminate without a hanging task.

- **Tangible Deliverable:** `service/streaming.py`, `tests/test_streaming_cancel.py`, and `logs/day49-cancel.jsonl`.
- **STOP WHEN:** Normal stream, client cancellation, backend exception, and disconnect all terminate without a hanging task.
- **Do Not Study Yet:** WebSocket scaling, HTTP/2 flow-control internals, and distributed cancellation protocols.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 52: Deadlines, timeouts, and bounded admission `[CORE: Track 1]` `[MINOR: Signals, logs, and service lifecycle]`

> [!NOTE]
> **The Big Picture:** A service is more than a successful response. It must say whether it is ready, stream work, enforce deadlines, and leave no unfinished work behind when it shuts down.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Apply request deadlines, reject excessive work, distinguish timeout from overload, and bound in-flight requests.
- **Secondary Focus [MINOR - 30% Weight]:** Signals, logs, and service lifecycle. a useful endpoint must also stop, fail, and recover predictably.
- **Mapped Guides & Docs:** FastAPI docs, **Concurrency and async / await**, URL above. Study async cancellation and exceptions; skip framework internals.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day52` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Add a semaphore or bounded queue, request deadline, `429`/`503` policy, and structured error codes. Test fast, slow, full-queue, and cancelled requests.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `service/admission.py`, `tests/test_admission.py`, and `artifacts/day50-admission.json`..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Signals, logs, and service lifecycle: Send a signal or lifecycle event, inspect structured logs, and verify that no task or process is stranded.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `Deadlines, timeouts, and bounded admission` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not confuse a cancelled client with a completed request. Check task state and server logs, then verify cleanup rather than trusting the HTTP status alone.

> [!IMPORTANT]
> **Daily boundary:** Admission never exceeds the configured bound, deadlines are enforced, and overload responses are deterministic and documented.

- **Tangible Deliverable:** `service/admission.py`, `tests/test_admission.py`, and `artifacts/day50-admission.json`.
- **STOP WHEN:** Admission never exceeds the configured bound, deadlines are enforced, and overload responses are deterministic and documented.
- **Do Not Study Yet:** Distributed queues, autoscaling controllers, and formal queueing proofs.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 53: Readiness, startup, and draining `[CORE: Track 1]` `[MINOR: Signals, logs, and service lifecycle]`

> [!NOTE]
> **The Big Picture:** A service is more than a successful response. It must say whether it is ready, stream work, enforce deadlines, and leave no unfinished work behind when it shuts down.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Distinguish liveness/readiness, model loading state, graceful drain, in-flight completion, and safe shutdown.
- **Secondary Focus [MINOR - 30% Weight]:** Signals, logs, and service lifecycle. a useful endpoint must also stop, fail, and recover predictably.
- **Mapped Guides & Docs:** FastAPI docs, **Concurrency and async / await**, URL above. Study startup/shutdown behavior and exceptions; skip framework internals.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day53` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Add service states `starting`, `ready`, `draining`, and `stopped`. Reject new work during drain, allow accepted work to finish until a deadline, then exit with a report.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `service/lifecycle.py`, `tests/test_lifecycle.py`, and `logs/day51-drain.jsonl`..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Signals, logs, and service lifecycle: Send a signal or lifecycle event, inspect structured logs, and verify that no task or process is stranded.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `Readiness, startup, and draining` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not confuse a cancelled client with a completed request. Check task state and server logs, then verify cleanup rather than trusting the HTTP status alone.

> [!IMPORTANT]
> **Daily boundary:** Readiness changes correctly, new work is rejected during drain, accepted work completes or expires visibly, and process exit is clean.

- **Tangible Deliverable:** `service/lifecycle.py`, `tests/test_lifecycle.py`, and `logs/day51-drain.jsonl`.
- **STOP WHEN:** Readiness changes correctly, new work is rejected during drain, accepted work completes or expires visibly, and process exit is clean.
- **Do Not Study Yet:** Kubernetes probes/controllers, service mesh draining, and multi-replica rollout systems.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 54: Structured logs and request lifecycle `[CORE: Track 1]` `[MINOR: Signals, logs, and service lifecycle]`

> [!NOTE]
> **The Big Picture:** A service is more than a successful response. It must say whether it is ready, stream work, enforce deadlines, and leave no unfinished work behind when it shuts down.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Log request ID, state transitions, timings, model/backend result, token counts, and error class without high-cardinality mistakes.
- **Secondary Focus [MINOR - 30% Weight]:** Signals, logs, and service lifecycle. a useful endpoint must also stop, fail, and recover predictably.
- **Mapped Guides & Docs:** FastAPI docs, **Concurrency and async / await**, URL above. Study exceptions and request handling; skip logging framework internals.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day54` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Add JSON logs for accepted, queued, started, first chunk, completed, cancelled, timed out, rejected, and failed states. Correlate one request across client and server logs.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `service/logging.py`, `logs/day52-request.jsonl`, and `notes/day52-log-schema.md`..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Signals, logs, and service lifecycle: Send a signal or lifecycle event, inspect structured logs, and verify that no task or process is stranded.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `Structured logs and request lifecycle` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not skip the verification step for structured logs and request lifecycle. A script that runs once is not yet a reliable engineering result.

> [!IMPORTANT]
> **Daily boundary:** One request can be followed end-to-end and every terminal state has a reason, duration, and request ID.

- **Tangible Deliverable:** `service/logging.py`, `logs/day52-request.jsonl`, and `notes/day52-log-schema.md`.
- **STOP WHEN:** One request can be followed end-to-end and every terminal state has a reason, duration, and request ID.
- **Do Not Study Yet:** Distributed tracing backend deployment, log indexing internals, and PII-sensitive production policy design.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 55: Production lifecycle integration lab `[CORE: Track 1]` `[MINOR: Signals, logs, and service lifecycle]`

> [!NOTE]
> **The Big Picture:** A service is more than a successful response. It must say whether it is ready, stream work, enforce deadlines, and leave no unfinished work behind when it shuts down.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Integrate streaming, admission, deadlines, readiness, draining, and structured logs into one service path.
- **Secondary Focus [MINOR - 30% Weight]:** Signals, logs, and service lifecycle. a useful endpoint must also stop, fail, and recover predictably.
- **Mapped Guides & Docs:** FastAPI docs, **Concurrency and async / await**, https://fastapi.tiangolo.com/async/. Study async endpoints, streaming, exceptions, and dependencies; skip framework internals.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day55` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Connect the fake backend or vLLM client to the service, run a mixed workload, trigger timeout and cancellation, enter drain while work is active, and inspect the correlated logs.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `artifacts/day55-lifecycle-run.jsonl`, `notes/day55-integration.md`, and an end-to-end test..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Signals, logs, and service lifecycle: Send a signal or lifecycle event, inspect structured logs, and verify that no task or process is stranded.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `Production lifecycle integration lab` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not skip the verification step for production lifecycle integration lab. A script that runs once is not yet a reliable engineering result.

> [!IMPORTANT]
> **Daily boundary:** The integrated service passes valid, malformed, timeout, cancellation, full-queue, readiness, and drain scenarios in one repeatable command.

- **Tangible Deliverable:** `artifacts/day55-lifecycle-run.jsonl`, `notes/day55-integration.md`, and an end-to-end test.
- **STOP WHEN:** The integrated service passes valid, malformed, timeout, cancellation, full-queue, readiness, and drain scenarios in one repeatable command.
- **Do Not Study Yet:** Prometheus exporters, quantization, autoscaling, and cloud deployment.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 56: Week 8 review and gate `[CORE: Track 1]` `[MINOR: Signals, logs, and service lifecycle]`

> [!NOTE]
> **The Big Picture:** A service is more than a successful response. It must say whether it is ready, stream work, enforce deadlines, and leave no unfinished work behind when it shuts down.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Demonstrate a production-style HTTP lifecycle with streaming, failure handling, admission, readiness, and drain.
- **Secondary Focus [MINOR - 30% Weight]:** Signals, logs, and service lifecycle. a useful endpoint must also stop, fail, and recover predictably.
- **Mapped Guides & Docs:** Revisit FastAPI **Concurrency and async / await**; no new reading.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day56` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Run an automated scenario covering valid request, malformed request, slow backend, slow client, timeout, cancellation, full queue, readiness transition, and graceful drain.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `gates/week08-report.md`, test output, and a short lifecycle diagram..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Signals, logs, and service lifecycle: Send a signal or lifecycle event, inspect structured logs, and verify that no task or process is stranded.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `Week 8 review and gate` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not skip the verification step for week 8 review and gate. A script that runs once is not yet a reliable engineering result.

> [!IMPORTANT]
> **Daily boundary:** All scenarios have deterministic expected outcomes, logs identify the cause, and the service exits without stranded work.

- **Tangible Deliverable:** `gates/week08-report.md`, test output, and a short lifecycle diagram.
- **STOP WHEN:** All scenarios have deterministic expected outcomes, logs identify the cause, and the service exits without stranded work.
- **Do Not Study Yet:** Prometheus internals, quantization, autoscaling, and production cloud deployment.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 57: Metrics philosophy / Prometheus types `[CORE: Track 1]` `[MINOR: Request IDs and operational log correlation]`

> [!NOTE]
> **The Big Picture:** Observability is the service speaking about itself. Counters tell you how much happened, gauges show what is happening now, and histograms show how a crowd of requests experienced latency.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Distinguish counters, gauges, histograms, labels, and cardinality; choose a metric type from behavior rather than convenience.
- **Secondary Focus [MINOR - 30% Weight]:** Request IDs and operational log correlation. metrics show where a problem is and logs help explain one request.
- **Mapped Guides & Docs:** Prometheus docs, **Metric types**, https://prometheus.io/docs/concepts/metric_types/ and **Instrumentation**, https://prometheus.io/docs/practices/instrumentation/. Study counters, gauges, histograms, labels, and cardinality; skip TSDB internals.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day57` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Inventory the service's request lifecycle and design metrics for request count, active requests, queue depth, errors, TTFT, ITL, output tokens, and GPU memory. Mark every label as bounded or unsafe.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `notes/day57-metric-contract.md` and `artifacts/day57-metric-catalog.csv`..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Request IDs and operational log correlation: Use a bounded request ID in logs and show the exact query or grep command that finds one request.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `Metrics philosophy / Prometheus types` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not put request IDs, prompts, or user data into metric labels. Keep labels bounded and use logs for per-request detail.

> [!IMPORTANT]
> **Daily boundary:** Every metric has a type, unit, label policy, and operational question; no metric uses request ID or prompt text as a label.

- **Tangible Deliverable:** `notes/day57-metric-contract.md` and `artifacts/day57-metric-catalog.csv`.
- **STOP WHEN:** Every metric has a type, unit, label policy, and operational question; no metric uses request ID or prompt text as a label.
- **Do Not Study Yet:** Prometheus storage internals, recording-rule architecture, OpenTelemetry collector internals, and custom metric backends.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 58: FastAPI metrics endpoint / request instrumentation `[CORE: Track 1]` `[MINOR: Request IDs and operational log correlation]`

> [!NOTE]
> **The Big Picture:** Observability is the service speaking about itself. Counters tell you how much happened, gauges show what is happening now, and histograms show how a crowd of requests experienced latency.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Expose `/metrics`; instrument total requests, active requests, completed requests, rejected requests, and errors without changing service behavior.
- **Secondary Focus [MINOR - 30% Weight]:** Request IDs and operational log correlation. metrics show where a problem is and logs help explain one request.
- **Mapped Guides & Docs:** Prometheus docs, **Instrumentation**, https://prometheus.io/docs/practices/instrumentation/; FastAPI docs, **Concurrency and async / await**, https://fastapi.tiangolo.com/async/. Study instrumentation and async request handling; skip exporter internals.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day58` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Add a Prometheus client, counters, and an active-request gauge to the FastAPI service. Exercise success, validation failure, timeout, cancellation, and admission rejection.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `service/metrics.py`, updated `service/app.py`, `tests/test_metrics.py`, and `artifacts/day58-metrics.txt`..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Request IDs and operational log correlation: Use a bounded request ID in logs and show the exact query or grep command that finds one request.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `FastAPI metrics endpoint / request instrumentation` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not put request IDs, prompts, or user data into metric labels. Keep labels bounded and use logs for per-request detail.

> [!IMPORTANT]
> **Daily boundary:** `/metrics` returns valid exposition text, every test scenario changes the intended metric, and the service still passes its Week 8 lifecycle tests.

- **Tangible Deliverable:** `service/metrics.py`, updated `service/app.py`, `tests/test_metrics.py`, and `artifacts/day58-metrics.txt`.
- **STOP WHEN:** `/metrics` returns valid exposition text, every test scenario changes the intended metric, and the service still passes its Week 8 lifecycle tests.
- **Do Not Study Yet:** High-cardinality labels, custom collectors, distributed metric aggregation, and dashboard design.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 59: Latency histograms / TTFT and ITL `[CORE: Track 1]` `[MINOR: Request IDs and operational log correlation]`

> [!NOTE]
> **The Big Picture:** Observability is the service speaking about itself. Counters tell you how much happened, gauges show what is happening now, and histograms show how a crowd of requests experienced latency.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Record TTFT and ITL as distributions; choose buckets that make interactive latency visible without excessive cardinality.
- **Secondary Focus [MINOR - 30% Weight]:** Request IDs and operational log correlation. metrics show where a problem is and logs help explain one request.
- **Mapped Guides & Docs:** Prometheus docs, **Metric types**, https://prometheus.io/docs/concepts/metric_types/ and **Instrumentation**, https://prometheus.io/docs/practices/instrumentation/. Study histograms and bucket selection; skip storage implementation.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day59` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Add TTFT and ITL histograms with bounded labels for model and outcome. Configure explicit latency buckets, run short and long requests, and inspect bucket counts.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `service/latency_metrics.py`, `tests/test_latency_metrics.py`, and `artifacts/day59-histograms.txt`..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Request IDs and operational log correlation: Use a bounded request ID in logs and show the exact query or grep command that finds one request.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `Latency histograms / TTFT and ITL` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not report one fast run as a performance result. Exclude warm-up, repeat the test, keep the workload fixed, and record failures and percentiles.

> [!IMPORTANT]
> **Daily boundary:** Five warm requests and five measured requests produce non-empty TTFT/ITL buckets, and you can explain the resolution and limitation of the chosen buckets.

- **Tangible Deliverable:** `service/latency_metrics.py`, `tests/test_latency_metrics.py`, and `artifacts/day59-histograms.txt`.
- **STOP WHEN:** Five warm requests and five measured requests produce non-empty TTFT/ITL buckets, and you can explain the resolution and limitation of the chosen buckets.
- **Do Not Study Yet:** Native histograms, percentile math inside the server, custom histogram implementations, and trace exemplars.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

##### Day 60: Prometheus scrape integration `[CORE: Track 1]` `[MINOR: Request IDs and operational log correlation]`

> [!NOTE]
> **The Big Picture:** Observability is the service speaking about itself. Counters tell you how much happened, gauges show what is happening now, and histograms show how a crowd of requests experienced latency.
>
> Today the primary subject gets about 70% of the time. The secondary subject is the supporting lens that makes the primary task easier to operate and diagnose.

- **Primary Focus [CORE - 70% Weight]:** Configure a local Prometheus scrape job, verify target health, and distinguish application metric failure from scrape failure.
- **Secondary Focus [MINOR - 30% Weight]:** Request IDs and operational log correlation. metrics show where a problem is and logs help explain one request.
- **Mapped Guides & Docs:** Prometheus docs, **Instrumentation**, https://prometheus.io/docs/practices/instrumentation/. Study scrape endpoint expectations and instrumentation workflow; skip Prometheus server internals.

###### Step-by-Step To-Do Tasks:
- [ ] **[CORE] Task 1: Setup & Environment:** Open the existing project and run `git status`; create a dated work folder such as `artifacts/day60` before changing code.
- [ ] **[CORE] Task 2: Core Implementation:** Add a minimal Prometheus container/configuration that scrapes the FastAPI service. Verify target state, scrape interval, sample count, and behavior when the service is stopped.
- [ ] **[CORE] Task 3: Verification & Test:** Run the project tests or the exact verification command from the practical task, then save the output next to `monitoring/prometheus.yml`, `docker-compose.monitoring.yml`, and `logs/day60-scrape-health.md`..
- [ ] **[MINOR] Task 4: Systems / Tooling Task:** Request IDs and operational log correlation: Use a bounded request ID in logs and show the exact query or grep command that finds one request.
- [ ] **Task 5: Diagnosis & Failure Test:** Break one bounded assumption for `Prometheus scrape integration` (invalid input, missing dependency, timeout, or wrong limit), observe the failure, restore it, and record the symptom.

> [!WARNING]
> **Beginner Trap to Avoid:** Do not put request IDs, prompts, or user data into metric labels. Keep labels bounded and use logs for per-request detail.

> [!IMPORTANT]
> **Daily boundary:** The target is healthy while the service runs, becomes unhealthy when stopped, and recovers after restart with evidence from the Prometheus UI or API.

- **Tangible Deliverable:** `monitoring/prometheus.yml`, `docker-compose.monitoring.yml`, and `logs/day60-scrape-health.md`.
- **STOP WHEN:** The target is healthy while the service runs, becomes unhealthy when stopped, and recovers after restart with evidence from the Prometheus UI or API.
- **Do Not Study Yet:** Alertmanager routing, remote write, federated Prometheus, and production retention policy.
- **Estimated Time:** 4.0 Hours total (Full Track: 4h | Compressed Track [Core Only]: 2.5h)

---

## 3B. Day 61 Pivot: Commercialization Mission & Priority Shift

For the past 60 days, your curriculum trained you like a future senior AI Inference Engineer—covering transformer internals, KV-cache math, roofline analysis, Nsight Systems traces, async FastAPI lifecycles, and Prometheus instrumentation. However, the December 2026 market audit of 38 active infrastructure job postings and 22 live freelance listings proves a stark market reality: **pure "AI Inference Engineer" roles require 3–12+ years of systems, C++/CUDA, and Kubernetes experience, whereas active freelance spending concentrates one layer higher in production deployment plumbing.**

Starting **Day 61 (December 7, 2026)**, we reverse your learning priority without discarding a single useful day from your first 60 days:

| Allocation | Focus Area | Concrete Purpose (Dec 7–31, 2026) |
|---|---|---|
| **70%** | **Immediate Commercial Skills (P0)** | Master the exact production plumbing clients pay for right now: Docker Compose private LLMs (Ollama/vLLM), LiteLLM fallback routing + Redis caching + spend caps, self-hosted Langfuse tracing, Nginx TLS/Bearer auth, and project-driven systems Python debugging. |
| **20%** | **Portfolio, Productization & Client Acquisition (P0/P1)** | Ship one client-grade GitHub deployment kit with a 2.5-minute Loom demo, publish clear service offers on Contra/Upwork, run ethical direct technical outreach, and execute a fast-clearing paid micro-project. |
| **10%** | **Long-Term Engineering Foundations (P2)** | Preserve and reinforce core inference engineering literacy (vLLM single-GPU flags, KV-cache/VRAM sizing, Prometheus metrics continuity) so every paid gig compounds toward AI Inference Engineering. |

**Priority Taxonomy Used Throughout This Curriculum:**
- **`[P0 — Monetization-Critical]`**: Required to package, pitch, deliver, and get paid for your primary service in December 2026 – January 2027.
- **`[P1 — Portfolio-Critical]`**: Required to build, test, document, and credibly demonstrate working proof to skeptical buyers.
- **`[P2 — Career-Critical]`**: Production MLOps/infrastructure foundations (benchmarking, SGLang, quantization eval CI, Kubernetes basics) scheduled for January–August 2027.
- **`[P3 — Advanced Specialization]`**: C/C++, CUDA/Triton kernels, TensorRT-LLM deep tuning, multi-GPU distributed inference, and NVIDIA Dynamo—preserved and deferred cleanly to late 2027–2029.

---

### 3B.1 First-60-Days Audit (What You Know vs. Commercial Gaps)

An audit of `AI_INFERENCE_ENGINEERING_CURRICULUM.md` (Days 1–60), `attention_reference.py`, and `PYTHON_MASTERY_CURRICULUM.md` shows you are **far closer to paid delivery than a typical beginner**, provided you close five specific commercialization gaps.

### 1.1 What You Already Know (Preserve & Reuse Immediately)

| Completed Window | Verified Capabilities Built (Days 1–60) | Direct Commercial Value Today |
|---|---|---|
| **Weeks 1–2 (Days 1–14)** | Python virtualenvs/`pyproject.toml`, `asyncio` tasks/cancellation/timeouts, streaming async HTTP clients, Linux shell (`/proc`, `ps`, `top`, sockets, signals), Dockerfiles, NVIDIA Container Toolkit (`nvidia-ctk`), container troubleshooting. | **Very High.** Directly underpins 90% of Dockerized AI deployment and container debugging gigs. |
| **Weeks 3–4 (Days 15–28)** | PyTorch tensor shapes/dtypes, Q/K/V scaled dot-product attention & causal masking (`attention_reference.py`), logits/sampling, prefill vs. decode mechanics, KV-cache memory formula & capacity calculator. | **Differentiator.** Lets you accurately size GPU VRAM and explain *why* a client's 32B model OOMs—separating you from no-code wrappers. |
| **Weeks 5–6 (Days 29–42)** | Single-GPU vLLM OpenAI-compatible server, streaming compatibility, Triton/SGLang conceptual awareness, TTFT/ITL/p50/p95/p99 benchmarking harness, concurrency sweeps, reproducible run manifests. | **High.** Enables credible vLLM deployment now and high-margin latency/cost audits in Feb 2027. |
| **Week 7 (Days 43–49)** | Weight + KV memory accounting, arithmetic intensity & roofline hypotheses, introductory Nsight Systems CLI traces, bounded tuning experiments. | **Preserve (P2/P3).** Do not spend December on Nsight traces; retain the memory budgeting intuition for hardware sizing. |
| **Weeks 8–9 partial (Days 50–60)** | Production-style async **FastAPI** skeleton (`/healthz`, `/readyz`, `/generate`), SSE token streaming + client cancellation, deadlines/timeouts, bounded admission (`429`/`503`), graceful draining, structured JSON logs, Prometheus `/metrics` counters/gauges/TTFT+ITL histograms, and `docker-compose.monitoring.yml` scraping. | **Core Commercial Asset.** You already built the hardest backend half of a paid AI Inference API wrapper. |

### 1.2 What Remains Weak or Missing for Earning by January 1, 2027

1. **Missing the 2026 Commercial Middleware Stack:** Days 1–60 never covered **Ollama + Open WebUI** (the #1 entry SMB private-LLM request), **LiteLLM Proxy** (multi-provider failover, Redis prompt caching, hard daily spend caps), **self-hosted Langfuse** (LLM tracing & token FinOps—note: avoid Helicone, which entered maintenance mode after Mintlify acquired it in March 2026), or **Nginx reverse-proxy TLS/Bearer authentication**.
2. **Lab Code vs. Turnkey Client Product:** Your Days 50–60 FastAPI + Prometheus work exists as study exercises (`service/`, `artifacts/dayXX/`), not a hardened, single-command (`docker compose up`) repository with `.env.example`, pinned image tags, non-root hygiene, smoke tests, and a 2.5-minute Loom demo that a non-infrastructure founder understands in 60 seconds.
3. **Zero Production Cloud GPU Ops Outside Notebooks:** Using Google Colab Pro builds model literacy, but paying clients deploy on Linux VPS instances, RunPod Serverless, Modal, and Vast.ai over SSH/Docker/SDKs—not Colab notebooks.
4. **Standalone Python Course Fatigue:** `PYTHON_MASTERY_CURRICULUM.md` (224 days, 9 books, "build before you import", `mypy --strict`, CPython bytecode internals) created heavy academic drag disconnected from shipping real services.
5. **Zero Commercial & Payment Infrastructure:** No productized service offer, no scope boundaries/SOW, no Contra/Upwork profiles, no outreach system, and unverified Pakistan international payment rails.

### 1.3 Programming Methodology Change (From Day 61 Onward)

**Retire `PYTHON_MASTERY_CURRICULUM.md` immediately during the commercialization phase.** Replace it with **Just-in-Time Systems Python**:

- **Learn Python strictly while solving live delivery problems:** writing async FastAPI middleware (`httpx.AsyncClient`, SSE streaming, Pydantic schemas), configuring LiteLLM/Langfuse SDK callbacks, automating Modal/RunPod/Vast.ai deployments, writing `pytest` smoke tests, parsing benchmark JSONs, and diagnosing container stack traces/OOMs.
- **Accountability Rule with AI Coding Assistants:** Use AI assistants (Copilot Student, Claude, Gemini) to accelerate FastAPI boilerplate, Docker Compose YAML, Pydantic models, and `pytest` scaffolding—exactly as 73% of developers do in Stack Overflow's 2026 survey. **Never deliver code you cannot trace, debug, secure, and explain line-by-line.** You must independently own: (1) container crash & OOM triage, (2) auth/secret security audits (no open port `8000` or leaked API keys), (3) fallback/retry loop bounds (so bugs never burn a client's API budget), and (4) latency/cost math verification.
- **C/C++ Status:** Deferred to Q4 2027–2028 (P3). Zero C/C++ is required to earn your first dollar or win Junior MLOps / Model Deployment roles.

---

## 3C. Commercial Opportunity Ranking & Service Selection

Based on the audited late-2026 market dataset (22 active freelance listings across Upwork, Freelancer.com, Contra, and Reddit; 11 verified talent profiles; 38 infrastructure job postings) and your exact 60-day baseline, here are **8 candidate services** evaluated across all 9 required commercial criteria.

### 2.1 Candidate Service Evaluation Matrix

| Rank | Candidate Service | 1. Client Demand (Late 2026) | 2. Required Technical Skills | 3. Time to Deliverable-Ready (From Day 60) | 4. Client Acquisition Difficulty | 5. Competition | 6. Typical Project Scope | 7. Publicly Available Pricing Evidence | 8. Independent Delivery (Weak Laptop + Colab/Micro-Cloud)? | 9. Long-Term AI Inference Career Contribution |
|---|---|---|---|---|---|---|---|---|---|---|
| **1 (PRIMARY)** | **Dockerized Self-Hosted LLM & Resilient AI Gateway Setup** *(Ollama/vLLM + FastAPI + LiteLLM + Langfuse + Nginx Auth)* + **48-Hr Deployment Fix Wedge** | **Very High.** Active weekly Upwork/Freelancer demand from privacy-sensitive SMBs, agencies, and startups replacing fragile notebooks or single-API setups. | Linux, Docker Compose, Async FastAPI (already built!), Ollama, single-GPU vLLM, LiteLLM, Redis, Langfuse, Nginx auth. | **6 Days (Dec 7–12).** Reuses ~80% of Days 1–60 directly. | **Moderate** for full builds; **Low–Moderate** for $50–$200 urgent Docker/Ollama/FastAPI fixes. | **Moderate–High** on generic Ollama; **Low–Moderate** when differentiated by LiteLLM failover, spend caps, Langfuse, & security hygiene. | **Wedge:** 1–3 days (fix broken stack). **Core:** 3–10 days (turnkey gateway + private LLM + docs). | Verified $500 completed Upwork Ollama+n8n job; $1,500 advertised OpenClaw+Ollama budget; Faisalabad Contra FastAPI/LLM dev lists $50/hr; UAE Langfuse consultancy starts AED 15,000 (~$4,080); solo starter builds $250–$1,500 (micro-fixes $50–$200). | **Yes — 100%.** Runs locally via tiny Ollama model + free Groq/Gemini APIs; vLLM GPU path verified for ~$1 on Vast.ai or Colab Pro. | **Very High.** Directly builds Layer 1 & Layer 2 of production inference serving, observability, and API reliability. |
| **2 (BACKUP)** | **Scale-to-Zero Serverless Cloud GPU API Deployment & Ephemeral Batch Scripts** *(Modal & RunPod Serverless for vLLM / ComfyUI)* | **High & Growing.** Startups & creative agencies bleeding $1K–$5K/mo on idle GPUs; active Upwork & `r/comfyui` hiring threads. | Dockerfiles, RunPod Serverless (`worker-comfyui`/vLLM), Modal Python SDK, Network Volumes, S3/R2, async webhooks, Vast.ai scripts. | **2–3 Weeks** *(requires NayaPay card verification, Modal $0.50 check, $10 RunPod deposit, & ComfyUI node debugging)*. | **Low–Moderate** once live templates & cold-start Loom demos exist. | **Low–Moderate.** CUDA/PyTorch/symlink friction filters out no-code sellers. | 2–10 days (package model/workflow, mount volume, eliminate idle burn, webhook API). | $100 fixed quick ComfyUI tweak (Nov 29, 2026); Upwork ComfyUI specialist lists $50/hr; estimated $500–$3,000 for full serverless GPU endpoints. | **Yes.** Modal gives $30/mo recurring credits (with card verify + $30 hard cap); RunPod/Vast.ai need $5–$10 deposit (~PKR 2,870). | **Very High.** Teaches Docker slimming, GPU cold-start profiling, VRAM budgeting, and vLLM serverless serving. |
| **3** | **AI Application & Docker/Inference Troubleshooting Micro-Gigs** *(Standalone positioning)* | **High (Reactive).** Founders routinely get stuck on broken `docker-compose.yml`, CUDA OOMs, CORS/streaming bugs, and exposed ports. | Linux logs, Docker debugging, FastAPI async/SSE, Ollama/vLLM flags, `nvidia-smi`. | **3–5 Days** (already practiced in Days 13, 50–60). | **Low** in Reddit/Discord/Upwork urgent posts, **Hard** to scale alone without a core productized build offer. | **Moderate.** | 2–12 hours (diagnose, patch, test, document). | $50–$250 fixed micro-projects or $20–$40/hr (e.g., Upwork DevOps Docker/FastAPI audit listing). | **Yes.** | **High.** Sharpens real incident debugging—best used as the **fast-cash wedge inside Rank 1**, not a standalone identity. |
| **4** | **AI API Integration & Document/Data Processing Automation** *(Python + Pydantic + LLM APIs)* | **Very High.** Broad SMB demand for PDF/invoice/email extraction & structured JSON pipelines. | Python, FastAPI, Pydantic, OpenAI/Gemini/Groq APIs, webhooks, PDF/CSV parsing. | **5–7 Days.** | **Moderate–High** due to extreme crowding. | **Very High.** Flooded with no-code n8n/Zapier/Make agencies & cheap Fiverr gigs. | 2–7 days (ingestion script + validated JSON API + webhook). | $150–$1,000 fixed (Fiverr/Upwork commoditized at $100–$500; $15–$40/hr offshore). | **Yes ($0 compute via free APIs).** | **Low–Moderate.** Useful Python/Pydantic practice, but drifts away from AI Inference Engineering if done purely with closed APIs. |
| **5** | **LLM Evaluation Harnesses & Latency Benchmarking Audits** *(GuideLLM / Inspect / DeepEval / CI Gates)* | **High.** Companies switching from closed APIs to open-weight or quantized models need accuracy + p99 proof. | Python, `pytest`, GuideLLM / `vllm bench serve`, LLM-as-judge, GitHub Actions CI, FinOps math. | **4–6 Weeks** to reach high-trust audit depth (already have Day 36–42 benchmark basics). | **Moderate.** Buyers expect published benchmark evidence before trusting an auditor. | **Low–Moderate** (combined accuracy + latency). | 1–4 weeks (golden eval set, concurrency sweep, quantization report, CI gate). | Upwork $32/hr (Intermediate LLM eval, 6+ mos) up to $6,000 fixed (Dec 2, 2026: 60-record Inspect eval + 3-model baseline + LoRA + 2-page report). | **Yes.** Kaggle free 30 hrs/wk Dual T4 (32 GB) + ~$3–$5 Vast.ai sweep. | **Very High.** Directly matches Path B retainers and 2026 AI Inference hiring portfolio standards. |
| **6** | **vLLM / SGLang Throughput, Quantization & Cost Optimization Audits** | **High** (Series A–B startups & SaaS teams exiting prototype). | Deep vLLM & SGLang flags, prefix caching, chunked prefill, FP8/AWQ tradeoffs, GuideLLM, FinOps break-even models. | **2–4 Months** (needs empirical GPU sweeps & prior delivery reviews). | **High** as a zero-review beginner; **Moderate** after publishing Project 2 benchmarks. | **Low.** | 1–3 weeks or ongoing retainer. | $50–$120/hr (verified Top Rated Plus infra freelancers at $90/hr; ongoing applied LLM retainers). | **Partial.** Requires $10–$30/mo rented L4/4090/A100 testing budget. | **Direct Core Skill.** Primary Path B income engine starting Q2 2027. |
| **7** | **Production MLOps & Kubernetes GPU Serving** *(KServe / Helm / Terraform)* | **High** (Scale-ups & enterprises). | Kubernetes, Helm, KServe/KEDA, Terraform, ArgoCD, AWS/GCP IAM, Prometheus/Grafana. | **6–12 Months.** | **Very High** without production cluster ownership. | **Moderate.** | 1–6 months. | $50–$120/hr (avoid underpriced $270 outliers); full-time Junior MLOps $82K US / PKR 60K–120K PK. | **No** (high downtime/cloud-bill liability for a solo beginner). | **Direct Core Skill** for full-time MLOps/AI Infra roles (scheduled Q2–Q3 2027). |
| **8** | **Custom CUDA / Triton Kernels & TensorRT Edge Optimization** | **Specialized / Niche.** | C++17/20, CUDA, CUTLASS, Triton, TensorRT, Nsight Compute. | **18–36+ Months.** | **Extremely High** (5–15+ yr gate). | **Very Low.** | Specialized contracts / buyouts. | $100–$250+/hr or full-time $175K–$546K US. | **No.** | **Long-Term Destination (2028+ Track 2).** |

---

### 3C.2 Primary & Backup Service Selection

### 3.1 Primary Service (Execute Dec 7–31, 2026)

**Service Name:** **Production Self-Hosted LLM & Resilient AI Gateway Deployment**
*(Delivered with a fast-cash entry wedge: **48-Hour Docker / Ollama / FastAPI AI Deployment Fix**)*

**Why This Wins for Your December 7–31 Sprint:**
1. **Fastest Realistic Path from Day 60:** You *already* built async FastAPI SSE streaming, cancellation, bounded admission, structured JSON logs, Dockerfiles, single-GPU vLLM, and Prometheus `/metrics` in Days 1–60. You only need **6 focused days (Dec 7–12)** to add Ollama/Open WebUI, LiteLLM failover + Redis caching + daily spend caps, self-hosted Langfuse tracing, and Nginx Bearer/TLS auth.
2. **Zero Hardware / Card Bottleneck on Day 1:** Unlike RunPod/Modal serverless—which depends on NayaPay card verification and deposits before your first real run—you can build and test 95% of this stack **locally on your laptop tomorrow morning** using a small quantized Ollama model (`qwen2.5:1.5b` or `llama3.2:1b`) plus free Groq/Gemini API keys, then validate the drop-in GPU vLLM container for **~$1 on Vast.ai** or via **Google Colab Pro**.
3. **High-Probability First-Dollar Entry Wedge:** Pitching a cold buyer on a $1,500 full architecture on December 27 is tough with zero reviews. Pitching a **$50–$200 fixed-scope 48-hour fix or starter deployment** (fixing broken Docker Compose LLM stacks, wiring authenticated FastAPI streaming over Ollama/vLLM, adding LiteLLM fallback + spend caps so their app stops crashing or overspending) is low-risk for the buyer, fast to deliver, and settles quickly.
4. **Compounds Directly into AI Inference Engineering:** Every engagement deepens your real-world fluency in Linux container networking, async Python serving, vLLM/Ollama runtime tradeoffs, latency/cost observability, and failure diagnosis.

### 3.2 Backup Service (Prime Dec 25, Launch Full Force Jan 1–14, 2027)

**Service Name:** **Scale-to-Zero Serverless Cloud GPU API Deployment (Modal & RunPod Serverless for vLLM & ComfyUI)**

**Why This Is Your Backup & January Expansion:**
- Directly matches the Market Analysis report's #1 earning-to-competition ratio over a 4–6 week horizon.
- Low competition because CUDA/PyTorch dependency conflicts, persistent volume symlinks, and cold-start optimization filter out generalist no-code sellers.
- Generates direct fee-free leads via `r/comfyui` and Upwork while costing **$0 on Modal** ($30/mo Starter credit with $30 hard cap) and **~$2–$5 on RunPod** (out of a $10 deposit).
- **Activation Trigger:** Even if your Primary Service closes your first dollar in December, you still launch this Backup Service in **January 1–14 (Days 86–99)** so you enter mid-January with *two* tightly coupled, complementary infrastructure offers. If Primary Service outreach stalls during Dec 26–28, you immediately activate a lightweight Modal vLLM scale-to-zero demo (built on Day 79) to pitch serverless GPU micro-tasks as well.

### 3.3 Explicit Anti-Scope Filter (What You MUST Decline)

To protect your time, reputation, and long-term AI Inference trajectory, **politely decline**:
- Multi-page React, Next.js, Flutter, or WordPress frontend builds.
- Generic Zapier/Make marketing funnels or scraping bots unrelated to AI serving/backends.
- Custom LLM pre-training, full-parameter fine-tuning, or custom CUDA kernel work.
- Multi-node Kubernetes production clusters or HIPAA/SOC2 compliance sign-offs.
- Underpriced exploitative listings (e.g., "$270 fixed for Senior MLOps + full CI/CD + K8s").

---

## 3D. First-Dollar Execution Strategy, Pakistan Rails & Outreach Playbook

### 4.1 Honest Reality Check on the January 1, 2027 Deadline

> [!WARNING]
> **Brutally Honest Assessment (No Fabricated Certainty):**
> Becoming **technically deliverable-ready** by December 19 is **~95% realistic** because you are starting from Day 60, not Day 1.
> However, having **at least USD 1 legitimately earned AND settled into your bank account by 11:59 PM on January 1, 2027** faces **two real external obstacles** that pure technical skill cannot erase:
> 1. **Western Holiday Freeze (Dec 23 – Jan 2):** Phase 4 runs Dec 26–31—literally the slowest hiring week of the calendar year for US, UK, and EU startups and agencies.
> 2. **Marketplace Settlement Delays in Pakistan:** Even if you win and complete an Upwork fixed-price contract on December 28, Upwork enforces a **5-day security clearing period** after milestone approval plus **~4 business days** for Direct-to-Local-Bank PKR transfer (funds land ~January 6–9, 2027). Fiverr enforces a **14-day clearing period** plus a 20% fee.

**How We Engineer the Highest Realistic Probability of >= $1 Cleared by Jan 1, 2027:**
1. **Pull Soft Outreach Forward by 6 Days:** Start helpful, non-spammy community troubleshooting on **Day 78 (Dec 24)**—answering live broken Docker/Ollama/vLLM/LiteLLM threads—so conversations are already warm entering Dec 26.
2. **Target Non-Holiday Buyers + Fast-Clearing Rails First (Dec 26–31):** Alongside Upwork sniper bids, actively pitch **Pakistani software houses/startups, UAE/MENA & APAC builders, indie SaaS founders, and technical Discord/Reddit builders** who work through late December and can settle a **$25–$200 micro-project within 24–72 hours** via **Wise-to-Pakistan-IBAN** (client sends PKR straight to your 24-character Pakistani bank IBAN; you do not need a Wise account) or **local Raast/IBAN** (for Pakistani tech clients—completely legitimate technical work!).
3. **Define the Closest Achievable Fallback Milestone Transparently:**
   - **Target Milestone (Stretch-Achievable by Jan 1, 2027):** Paid micro-project ($25–$250) delivered + >= $1 received directly via Wise-to-IBAN, local Raast/IBAN, Contra, or Upwork milestone release.
   - **Minimum Acceptable Year-End Gate (High-Confidence by Dec 31, 2026):** Live portfolio repo + 2.5-min Loom demo + Contra/Upwork live + 20+ personalized diagnostic pitches + >= 2 active technical scoping threads (or a funded escrow milestone clearing in Week 1 of January).
   - **Closest High-Confidence Cleared-Payment Milestone (If Holiday/Escrow Lag Hits):** **January 15–31, 2027**—first cleared international payment ($150–$600) in your Pakistani bank account + first verified platform review.

### 4.2 The 8-Stage First-Dollar Funnel (Never Confuse Activity with Earnings)

Track every single stage separately. **Only Stage 8 counts as achieving your first dollar.**

| Stage | Milestone | Counts as Earnings? | Objective Verification Proof |
|---|---|---|---|
| **1. Skill Acquired** | You can deploy & debug the full Primary stack cleanly | No | Phase 1 Gate passed (local + GPU smoke tests green) |
| **2. Project Built** | Working `private-llm-gateway-kit` passes chaos failover & auth tests | No | Green `pytest` output + recorded failover logs |
| **3. Portfolio Published** | Public GitHub repo + 2.5-min Loom + Contra/Upwork profiles live | No | Public URLs accessible in incognito browser |
| **4. Proposals / Pitches Sent** | Personalized diagnostic bids & direct technical outreach sent | No | Logged in Outreach Tracker (target: 20–30 quality pitches) |
| **5. Client Response Received** | Buyer replies asking technical/pricing/timeline questions | No | Screenshot/link to real two-way thread |
| **6. Paid Agreement Secured** | Written scope + fixed price + funded escrow or signed milestone | No (Pending) | Funded Upwork/Contra milestone or written deposit confirmation |
| **7. Paid Work Delivered** | Client receives working code, docs, Loom handover & approves | No (Earned, Unsettled) | Client approval message / milestone release |
| **8. Payment Received (>= $1)** | **Actual legitimate funds credited to your bank / payout rail** | **YES — FIRST DOLLAR ACHIEVED** | Bank credit receipt / Raast / Wise-to-IBAN / Upwork payout confirmation |

*Excluded forever from Stage 8:* GitHub stars, unpaid internships, free favors, fake test transfers, or hypothetical estimates.

### 4.3 Pakistan Payment, Card & Tax Reality (Verified Late-2026 Rules)

Do **not** follow outdated 2023–2024 Pakistani freelance blogs. Operate strictly on verified December 2026 rules from your market research:

| Function | Recommended Rail (Dec 2026) | Fees, Limits & Critical Caveats |
|---|---|---|
| **Receiving Upwork Payouts** | **Upwork Direct to Local Bank** (CNIC-matched personal account: Bank Alfalah, Meezan, HBL, or BOP) | **$0.99 flat fee** per withdrawal ($100–$8,999 limit; ~4 business days in PKR). Bank name MUST exactly match verified CNIC/Upwork ID. |
| **Receiving Direct International Micro-Payments (Fastest for Dec 26–31!)** | **Client Wise → Your 24-char Pakistani Bank IBAN** | Wise still does **not** allow Pakistani residents to open multi-currency USD balances/cards—**never pay third parties claiming Wise access**. Foreign clients *can* send PKR from *their* Wise directly into your PK IBAN (often settles in 1–2 business days!). |
| **Receiving Direct US Business ACH (Longer-Term)** | **Elevate Pay** *(initiate verification early on Day 76)* | Free incoming US ACH from **business** accounts (personal transfers rejected), **$1.50 flat PKR withdrawal**, SBP PRC code `9186` supported. Verify live FX rate in-app before withdrawing; onboarding can take 48 hrs to several weeks. |
| **Receiving Local Pakistani Tech Client Payments** | **Raast / Direct Bank IBAN** | Instant, $0 fee, 100% legitimate for paid micro-fixes delivered to Pakistani software houses, agencies, or startups during the Dec 24–31 Western holiday week. |
| **Backup Marketplace Rail** | **Payoneer** | Required only if you ever use Fiverr or a client insists on Payoneer; expect **~4.5–5% all-in drag** (fees + FX spread). Avoid crypto rails (bank account freeze risk + zero PRC compliance). |
| **Paying for Cloud GPUs & Upwork Connects** | **NayaPay Visa Virtual/Debit Card** | Cheaper than SadaPay (~6.96% non-PKR fee) on international SaaS/cloud charges ($0.25 flat + Visa settlement). Under **Finance Act 2026 (Sec 236Y)**, international card withholding tax dropped 90% to **0.5% (ATL filer) / 1% (non-filer)**. |
| **Tax & Export Compliance (Once Recurring USD Starts)** | **FBR NTN + PSEB Freelancer Registration** | **0.25% Final Tax Regime (Sec 154A)** extended through June 30, 2029—requires bank-issued **Proceeds Realization Certificate (PRC)** for every foreign remittance. Do not spend December on paperwork before earning; register in March 2027 once consistent USD inflows begin. |

### 4.4 Ethical, Non-Spam Client Acquisition Channels (Ranked for Dec 26–31)

1. **Channel 1 — Direct Technical Communities & Value-First Troubleshooting (Best for Fast Dec 26–31 Cash):**
   - Monitor `r/LocalLLaMA`, `r/Ollama`, `r/selfhosted`, `r/FastAPI`, `r/comfyui`, and official LiteLLM / vLLM / Open WebUI Discord servers daily.
   - **Rule:** Post a genuinely helpful diagnostic answer publicly first (never drop spam links). When a founder/operator replies "Can I pay you to just set this up / fix our Docker stack?", transition smoothly to a **$50–$200 fixed-scope 48-hour micro-engagement**.
2. **Channel 2 — Local Pakistani & MENA/UAE Agencies & Indie Founders (Zero Christmas Shutdown):**
   - Target small AI/software agencies in Lahore, Islamabad, Karachi, Faisalabad, and Dubai via LinkedIn and developer communities. Many agencies build chatbots/RAG apps for clients using fragile local setups or unmanaged OpenAI keys and gladly outsource a **$50–$250 Dockerized FastAPI + LiteLLM + Langfuse gateway** setup.
3. **Channel 3 — Sniper Upwork Bidding (Strict Discipline — Never Burn Connects):**
   - **Hard Budget Cap:** Maximum **$15–$20 total Connects** in late December (100–133 Connects; ~6–10 hyper-targeted bids). **Never boost bids** as a new profile.
   - **Strict 4-Filter Gate before spending a single Connect:**
     1. Client payment method is **Verified**.
     2. Job posted **< 6 hours ago** (or actively interviewing with < 15 proposals).
     3. Explicit mention of **Ollama, vLLM, Open WebUI, LiteLLM, Langfuse, Docker Compose, FastAPI LLM API, or RunPod/Modal**.
     4. Scope is **100% independently deliverable** by you within the client's timeline.
4. **Channel 4 — Contra (Zero-Commission Storefront):**
   - Publish a crisp portfolio-first profile (`0%` freelancer commission) embedding your GitHub repo and 2.5-min Loom walkthrough so direct leads see professional proof immediately.
5. **Deprioritize Fiverr** for December: 20% flat fee + 14-day clearing delay + race-to-the-bottom gig ranking makes it poor ROI for a 25-day sprint.

### 4.5 Honest Proposal & Outreach Structure (Zero Fake Experience)

Never fabricate years of enterprise experience or claim you built things you didn't. Instead, **lead with verifiable competence and risk reversal**:

> **Template A — Upwork Sniper Proposal (Under 140 Words)**
>
> Hi [Client Name],
>
> I read your post about [specific technical issue, e.g., deploying a private Ollama + Open WebUI stack / adding LiteLLM failover and cost tracking to your FastAPI backend]. The two failure points that usually bite teams here are [specific technical diagnosis #1, e.g., exposing port 11434/8000 without Nginx Bearer auth] and [diagnosis #2, e.g., unpinned container tags or missing Redis/spend caps].
>
> I just packaged and stress-tested this exact Docker Compose stack (FastAPI SSE streaming + Ollama/vLLM + LiteLLM fallback + Redis cache + self-hosted Langfuse + Nginx auth). Here is a 2-minute walkthrough showing live failover when the primary LLM container is killed: **[Loom Link]** | Repo: **[GitHub Link]**.
>
> To keep this zero-risk for you, I am happy to start with a small fixed milestone ([e.g., $75–$150]) to get the core authenticated container stack running and verified with automated smoke tests on your server within 48 hours.
>
> Quick question: are you deploying on a CPU-only Ubuntu VPS or an NVIDIA GPU host?
>
> Best,
> [Your Name]

> **Template B — Honest Technical Boundary Script (When a Client Asks for Out-of-Scope Work)**
>
> "I can reliably own the backend infrastructure side—Docker Compose packaging, async FastAPI streaming, Ollama/vLLM serving, LiteLLM failover/spend caps, Langfuse tracing, and Nginx security—and deliver automated smoke tests plus a handover runbook. I don't build custom React/WordPress UIs [or multi-node Kubernetes clusters], so I'd rather be upfront than waste your time. If you'd like, I can deliver the clean OpenAI-compatible API layer your frontend developer can plug straight into."

---
## 3E. Primary Portfolio Project Specification (private-llm-gateway-kit)

Do **not** build an academic toy or a generic ChatGPT wrapper. Build **one primary commercial-grade repository** during Dec 13–19 (Days 67–73) that directly sells your Primary Service, plus **one optional lightweight supporting micro-project** on Day 79 if you are ahead of schedule.

### 5.1 Primary Portfolio Project: `private-llm-gateway-kit`
**Tagline:** *One-Command Self-Hosted LLM & Resilient AI Gateway (Ollama / vLLM + Async FastAPI + LiteLLM Failover + Redis Cache + Self-Hosted Langfuse + Nginx Auth)*

#### 1. Real Client Problem It Solves
Small businesses, agencies, and early-stage AI startups face four immediate operational failures when putting LLMs into production:
1. **Data Privacy & Vendor Lock-In:** Sending sensitive documents to external APIs or paying $20–$30/seat/month across teams.
2. **Silent Downtime:** A single local runtime or commercial API crashes/rate-limits and takes down the entire product.
3. **Runaway Agent Spend & Blind Operations:** Buggy loops burn hundreds of dollars in tokens overnight because there are no hard daily budget caps or per-request traces.
4. **Insecure Prototype Plumbing:** Engineers expose port `8000` or `11434` directly to the internet without Bearer auth, rate limits, pinned Docker tags, or reproducible `.env` configs.

#### 2. Working Solution & Architecture
A single-command (`docker compose up -d`) production starter stack that runs locally on a modest laptop (`docker-compose.yml` using Ollama `qwen2.5:1.5b` / `llama3.2:1b`) and swaps cleanly to a single NVIDIA GPU (`docker-compose.gpu.yml` using pinned vLLM V1) without changing a single line of client application code.

```text
Client / Web App / curl / Open WebUI
            │  (HTTPS / Bearer Token + Rate Limit)
            ▼
    ┌───────────────┐
    │  Nginx Proxy  │  (Port 80/443 — ONLY public port)
    └───────┬───────┘
            │  (Internal Docker Network)
            ▼
    ┌─────────────────────────────────────────┐
    │  FastAPI Inference Gateway (Port 8000)  │  ← Reuses Days 50-60!
    │  • Bearer Auth & Request ID middleware  │
    │  • /v1/chat/completions (SSE Streaming) │
    │  • /v1/extract (Pydantic JSON schema)   │
    │  • /healthz, /readyz, /metrics (Prom)   │
    │  • Bounded admission & graceful drain   │
    └───────┬─────────────────────────┬───────┘
            │                         │
            ▼                         ▼
    ┌───────────────────┐     ┌────────────────────┐
    │  LiteLLM Proxy    │◄───►│   Redis Cache &    │
    │  • Primary: Local │     │   Spend State      │
    │    Ollama / vLLM  │     │   (Prompt cache +  │
    │  • Fallback 1:    │     │   Hard daily cap)  │
    │    Groq Free API  │     └────────────────────┘
    │  • Fallback 2:    │
    │    Gemini Free API│
    └───────┬───────────┘
            │  (OpenTelemetry / Async Callbacks)
            ▼
    ┌───────────────────┐     ┌────────────────────┐
    │ Self-Hosted       │     │ Prometheus Scrape  │
    │ Langfuse UI       │     │ (Day 60 Continuity)│
    │ (Traces + $ Cost) │     │ (TTFT/ITL/Errors)  │
    └───────────────────┘     └────────────────────┘
```

#### 3. Clean Repository Structure (Do Not Overengineer)
```text
private-llm-gateway-kit/
├── docker-compose.yml            # Laptop/CPU profile (Ollama + FastAPI + LiteLLM + Redis + Langfuse + Nginx)
├── docker-compose.gpu.yml        # Drop-in GPU override (pinned vLLM V1 container)
├── docker-compose.monitoring.yml # Optional Prometheus scrape overlay (from Day 60)
├── .env.example                  # Documented env vars (ZERO real keys ever committed)
├── Makefile                      # make up / make down / make test / make chaos / make clean
├── nginx/
│   └── nginx.conf                # Reverse proxy, rate limiting, SSE buffering off, Bearer check
├── litellm/
│   └── config.yaml               # Primary Ollama/vLLM -> Fallback Groq/Gemini + Redis cache + budget
├── gateway/
│   ├── Dockerfile                # Slim non-root Python 3.11/3.12 image
│   ├── requirements.txt          # Pinned dependencies
│   ├── app.py                    # Async FastAPI SSE proxy + /v1/extract + /healthz /readyz /metrics
│   ├── schemas.py                # Pydantic strict request/response & extraction schemas
│   └── auth.py                   # Bearer token validation + request ID injection
├── tests/
│   ├── test_smoke.py             # Health, auth rejection (401), streaming SSE, JSON extraction
│   └── test_chaos_failover.py    # Kills primary Ollama container -> proves 0% dropped requests
├── docs/
│   ├── ARCHITECTURE.md           # System diagram + VRAM/CPU sizing notes
│   ├── FAILURE_MODES.md          # 3 real bugs encountered & resolved with exact logs/fixes
│   └── CLIENT_RUNBOOK.md         # 10-min deploy, key rotation, rollback & troubleshooting guide
└── README.md                     # Executive summary, Loom embed, quickstart, benchmark table
```

#### 4. Mandatory Tests & Quantitative Proof (Zero Fake Numbers)
| Verification Test | Pass Condition | Commercial Proof Demonstrated |
|---|---|---|
| **Auth Security Test** | Requests without `Authorization: Bearer <KEY>` return `401`; direct port `11434`/`4000` unreachable externally. | Proves basic production security hygiene. |
| **SSE Streaming & Cancel Test** | Tokens stream incrementally (`X-Accel-Buffering: no` in Nginx); mid-stream client cancel cleans up backend task cleanly. | Proves real async Python & Nginx SSE competence. |
| **Chaos Failover Test** | Stop `ollama` container mid-test (`docker compose stop ollama`); LiteLLM routes seamlessly to Groq/Gemini fallback with **0% failed client requests**; record failover latency in ms. | Proves resilience against model/provider outages. |
| **Redis Cache Speedup Test** | Send identical prompt twice; measure TTFT before vs. after Redis cache hit (target **>80% TTFT reduction**). | Proves immediate cost & latency savings. |
| **Hard Spend Circuit Breaker Test** | Set virtual key budget to `$0.001` or tiny request cap; verify LiteLLM returns deterministic budget-exceeded error instead of letting a loop run wild. | Proves protection against runaway agent bills. |
| **GPU vLLM Swap Proof** | Run 15–30 min validation on **Vast.ai (~$0.20–$1.00)** or **Google Colab Pro** confirming `docker-compose.gpu.yml` serves vLLM through the exact same FastAPI contract. | Proves readiness for GPU-hosted production workloads. |

#### 5. Demonstration Asset (2.5-Minute Loom Video Script)
- **0:00–0:25:** State the business problem (privacy, downtime, runaway token costs, exposed ports) and show `make up` launching the clean stack.
- **0:25–0:55:** Send an authenticated streaming request (show 401 without token → 200 streaming with token) and a structured `/v1/extract` JSON request.
- **0:55–1:35:** **The Money Shot (Live Chaos Failover):** Run `docker compose stop ollama` on screen, resend the request, show it succeed automatically via Groq/Gemini fallback with zero code change.
- **1:35–2:05:** Open self-hosted **Langfuse** showing the exact trace span, fallback metadata, latency, and token cost; trigger the budget cap to show runaway spend blocked.
- **2:05–2:30:** Show `FAILURE_MODES.md` + `CLIENT_RUNBOOK.md` and end with a clear call to action ("I deploy and customize this stack for startups and agencies in 2–5 days").

#### 6. Resource & Cost Budget (Fits Your Constraints)
- **Local Laptop:** Runs Ollama (`qwen2.5:1.5b` or `llama3.2:1b` quantized Q4 — needs only ~1.5–2 GB RAM), FastAPI, LiteLLM, Redis, Nginx, and Langfuse (or lightweight Langfuse cloud free tier fallback if laptop RAM is < 8 GB—document clearly!).
- **External Fallback APIs:** Groq Free Tier + Google AI Studio (Gemini) Free Tier = **$0**.
- **GPU vLLM Verification:** Google Colab Pro (already owned) or **~$0.50–$1.00** on Vast.ai RTX 3090 ($0.20/hr).

### 5.2 Optional Supporting Micro-Project (Day 79 — Only If Primary Is 100% Published)
**Name:** `modal-vllm-zero-idle-starter`
- **Scope:** A single clean `modal_vllm.py` (~120 lines) + `client_smoke.py` deploying a small open-weight model (`Qwen/Qwen2.5-3B-Instruct`) on **Modal Starter** ($30/mo free credit with $30 hard cap), using a Modal Volume for weight caching, printing exact cold-start vs. warm-start seconds, and scaling back to `$0` idle spend.
- **Why Optional & Small:** Takes only 2–3 hours on Day 79, stays tightly scoped, and lets you credibly respond if a serverless GPU lead appears during Dec 26–31 before your full January serverless build (Days 86–99).

---

## 3F. December 7–31 First-Dollar Sprint (Days 61–85)

**Time Contract:** Designed for a Pakistani CS student balancing university obligations (**3–4 focused hours/day**; compressed minimum **2.5 hours/day** on exam/class-heavy days).
**No Video/Doc Dump Rule:** Every single day ends with a verifiable file, live container, passing test, published link, or real commercial action.

### Sprint Overview Map

| Phase | Dates (2026) | Curriculum Days | Primary Objective | Dominant Tier |
|---|---|---|---|---|
| **Phase 1: Skill Acquisition** | Mon Dec 7 – Sat Dec 12 | **Days 61–66** | Learn only the missing commercial stack pieces (Ollama, LiteLLM, Redis caps, Langfuse, Nginx auth, GPU swap) + activate free/micro infra | `P0` (70% skill / 20% setup / 10% vLLM continuity) |
| **Phase 2: Build Demonstrable Proof** | Sun Dec 13 – Sat Dec 19 | **Days 67–73** | Build, chaos-test, document, and publish `private-llm-gateway-kit` + record 2.5-min Loom walkthrough | `P1` (Build + Test + Docs + Video) |
| **Phase 3: Productize the Skill** | Sun Dec 20 – Fri Dec 25 | **Days 74–79** | Define clear offers, scoping/SOW, Pakistan payment rails, launch Contra & Upwork, start non-spam community value seeding | `P0` (Commercial packaging + soft launch) |
| **Phase 4: Client Acquisition & Paid Delivery** | Sat Dec 26 – Thu Dec 31 | **Days 80–85** | Execute direct + agency + Upwork sniper outreach, close a paid micro-project, deliver cleanly, collect first dollar | `P0` (Pipeline -> Paid Delivery -> Settlement) |

---

### 3F.0 Learn-and-Earn Execution Playbook (Exact Accounts, URLs & Client-Getting Steps)

> [!IMPORTANT]
> **This Is a Learn-and-Earn Pathway, Not a Traditional Course:** Every single day from **Day 61 to Day 85** pairs **Technical Execution** with a concrete **`[EARN ACTION]`** (creating accounts, inspecting live paid jobs, building in public, setting up storefronts, sending real outreach, and collecting payment). Never wait until "everything is learned" before touching the market.

#### A. Exact Account Creation Checklist (Where to Sign Up, What to Set Up & When)

| # | Platform / Tool | Exact URL | Purpose in Your Earning Pathway | Exact Setup Action (Pakistan-Verified Late 2026) | Target Day |
|---|---|---|---|---|---|
| 1 | **GitHub + Student Pack** | `https://education.github.com/pack` | Free GitHub Pro, Copilot Student, $100 Azure credit (no card), portfolio storefront | Sign up/verify with Pakistani university email or student ID photo. Update bio: *"AI Deployment & Backend Engineer — Docker, FastAPI, Private LLMs (Ollama/vLLM), LiteLLM, Langfuse."* | Day 61 |
| 2 | **Groq Cloud (Free Tier)** | `https://console.groq.com` | Free fast LLM fallback API for your gateway demo | Create account with Google/GitHub -> API Keys -> Create Key -> save in `.env` only (never Git). | Day 61 |
| 3 | **Google AI Studio (Free Tier)** | `https://aistudio.google.com` | Free Gemini fallback API #2 | Sign in -> Get API Key -> save in `.env`. | Day 61 |
| 4 | **Kaggle Notebooks (Free GPU)** | `https://www.kaggle.com` | Free 30 hrs/wk Dual T4 GPU (32 GB VRAM) for March evals & backup testing | Account Settings -> Phone Verification (Pakistani mobile works) -> enable GPU accelerator. | Day 61 |
| 5 | **NayaPay Visa + PK Bank IBAN** | `https://www.nayapay.com` | Lowest-fee international card for Upwork Connects & cloud GPUs + receiving payouts | Enable International Online Transactions on NayaPay Visa. Copy your CNIC-matched 24-char Bank IBAN (Alfalah/Meezan/HBL/BOP) + SWIFT + Raast ID into an offline note. | Day 61 & 76 |
| 6 | **Loom (Free Screen Recorder)** | `https://www.loom.com` | Recording 2–2.5 min live technical demos that win clients with zero reviews | Create free account (supports 5-min videos), install Chrome extension or desktop app, test mic clarity. | Day 62 |
| 7 | **Upwork (Primary Paid Marketplace)** | `https://www.upwork.com` | Deepest weekly stream of paid Ollama, vLLM, Docker, FastAPI & LiteLLM jobs | Create account with real CNIC name -> complete Tax Form **W-8BEN** -> add **Direct to Local Bank** payout ($0.99 flat) -> save sniper search filters -> keep Connects cap <= $15–$20. | Day 63 (recon) / Day 77 (live) |
| 8 | **Contra (0% Fee Storefront)** | `https://contra.com` | Commission-free portfolio & fixed-service storefront (proven traction in PK) | Create Independent profile -> add `private-llm-gateway-kit` + Loom -> publish Tier 1 ($50–$200 fix) & Tier 2 ($250–$600 gateway) services. | Day 64 (draft) / Day 77 (live) |
| 9 | **LinkedIn (Agency & Inbound Engine)** | `https://www.linkedin.com` | Finding PK/UAE/APAC AI agency founders + posting build breakdowns | Update Headline, About, and Featured section (GitHub + Loom). Search People: *"Founder" OR "CTO" "AI agency"* filtered by Pakistan / UAE / UK / US. | Day 66 & 77 |
| 10 | **Reddit & Builder Discords** | `r/LocalLLaMA`, `r/Ollama`, `r/selfhosted`, `r/FastAPI`, `r/comfyui` + LiteLLM/Open WebUI Discords | Fastest Dec 26–31 direct leads (zero platform fee, fast settlement) | Sort feeds by **New** daily; answer real broken Docker/Ollama/FastAPI/ComfyUI threads accurately before ever mentioning paid help. | Day 65 onward |
| 11 | **Vast.ai (Micro Cloud GPU)** | `https://vast.ai` | ~$0.20/hr RTX 3090 to validate vLLM GPU container (~$1 total Dec spend) | Fund $5 minimum via NayaPay Visa; ALWAYS click **Destroy** on the instance the minute logs are saved. | Day 66 |
| 12 | **Modal Starter (Backup Service)** | `https://modal.com` | $30/month recurring free serverless GPU credits (Backup Service) | Verify card ($0.50 check via NayaPay) -> **IMMEDIATELY set $30 hard monthly spending cap** in Billing Settings. | Day 79 / Day 86 |
| 13 | **Elevate Pay (US Business ACH)** | `https://www.elevatepay.co` | Future direct US business client payments ($1.50 PKR withdrawal + PRC 9186) | Submit CNIC/verification early on Day 76 so any multi-week review completes passively before Q1 2027. | Day 76 |
| 14 | **RunPod + Cloudflare R2** | `https://www.runpod.io` & `https://dash.cloudflare.com` | Backup Service serverless GPU workers & free S3-compatible asset storage | Activate in Week 1 of January (Days 90–91) with $10 RunPod deposit + R2 free tier. | Days 90–91 |

#### B. Exact How-To-Get-Clients Workflow (Copy-Paste Queries & Ethical Conversion Steps)

1. **Upwork Sniper Saved Searches (Run 3x Daily in Phase 4 — Morning, Afternoon, Evening PKT):**
   - **Search String 1:** `("ollama" OR "vllm" OR "litellm" OR "langfuse" OR "open webui")`
   - **Search String 2:** `("fastapi" AND "docker") AND ("llm" OR "openai" OR "ai" OR "rag")`
   - **Search String 3 (Backup):** `("runpod" OR "modal" OR "comfyui") AND ("docker" OR "api" OR "serverless")`
   - **Strict 4-Filter Gate:** Payment Verified = Yes | Posted < 6 hours | Proposals < 15 | Scope 100% deliverable by you. Never boost bids.
2. **Reddit & Discord Value-to-Paid-Micro-Gig Conversion (4 Ethical Steps):**
   - **Step 1:** Open `r/Ollama`, `r/LocalLLaMA`, `r/selfhosted`, `r/FastAPI`, and LiteLLM/Open WebUI Discords sorted by **New**.
   - **Step 2:** Spot a real deployment bug (e.g., *"Ollama in Docker can't connect to FastAPI"*, *"Nginx breaking SSE streaming"*, *"How to add API auth + fallback to Open WebUI"*).
   - **Step 3:** Reply publicly with the **exact root cause + fix command** (pure value, zero spam!). End with one low-pressure line: *"If you want me to hop in and package/harden this whole Docker setup cleanly with tests, happy to help—feel free to DM."*
   - **Step 4:** When they DM, ask your 6 Intake Questions, quote a tiny **$50–$150 24–48 hr fixed fix**, confirm Wise-to-PK-IBAN / Contra / Upwork Direct Contract, deliver + send 2-min Loom, and collect payment.
3. **Pakistani / MENA / APAC Agency Direct Outreach (Beats Dec 24–31 Western Holiday Slowdown):**
   - On LinkedIn, search `"AI agency" OR "AI automation" OR "software house"` in **Lahore, Islamabad, Karachi, Dubai, Singapore**; pick 10 small teams (2–25 people) actively posting chatbot/RAG demos.
   - Check 1 recent post or website detail, then send a short 4-line DM: *(1) Specific compliment/observation about their AI demo -> (2) Mention you packaged a hardened Docker Compose Private LLM + FastAPI + LiteLLM failover + Langfuse gateway -> (3) Share your 2-min Loom link -> (4) Offer a $75–$150 fixed 48-hour backend setup/hardening sprint if they ever need overflow infra help.*
4. **How to Actually Receive Your First Dollar in Pakistan (Exact Client Instructions):**
   - **Upwork Client:** Confirm milestone funded -> deliver -> click *Submit Work for Payment* -> withdraw via **Direct to Local Bank ($0.99 flat)**.
   - **Direct Foreign Client (Fastest for Dec 26–31!):** Send a simple 1-page invoice with your **Full CNIC Name, Bank Name, 24-character PK IBAN, SWIFT/BIC code, and city** and tell them: *"You can send directly from your Wise account (or bank) to my Pakistani IBAN in PKR—no Wise account needed on my side, usually clears in 1–2 business days."*
   - **Local Pakistani Tech Client:** Send your **Raast ID / IBAN** for instant, zero-fee settlement.

#### Phase 1: Skill Acquisition (December 7–12, 2026 — Days 61–66)

##### Day 61 (Mon, Dec 7) `[P0 — Monetization-Critical]`
- **Topic:** Free/Micro-Budget Infra Onboarding + Dockerized Ollama & Open WebUI Private Stack
- **Learning Objective:** Provision your zero-cost/micro-budget builder accounts and deploy a persistent, local private LLM workspace using Docker Compose (`ollama` + `open-webui`).
- **Why I Need It:** SMB private-LLM setups are the fastest beginner freelance wedge, and activating GitHub Student Pack, Groq/Gemini free keys, Kaggle, and NayaPay on Day 61 prevents verification delays from blocking you in Week 3.
- **Industry or Client Relevance:** Directly matches active Upwork/Freelancer listings requesting private internal ChatGPT workspaces without exposing company data to external APIs.
- **Prerequisites:** Days 1–14 Dockerfiles & Linux shell basics; Docker Desktop/WSL2 installed on laptop.
- **Practical Activity:**
  1. *(45m)* Submit/verify: **GitHub Student Developer Pack** (university email/ID for $100 Azure + Copilot Student), **Groq** & **Google AI Studio** free API keys, **Kaggle** phone verification (30 hrs/wk Dual T4), and confirm **NayaPay** Visa + CNIC-matched Pakistani bank IBAN status.
  2. *(2.5h)* Write a clean `docker-compose.yml` running pinned `ollama/ollama` (with a named volume so weights persist across restarts) + `ghcr.io/open-webui/open-webui`, pull a laptop-friendly quantized model (`qwen2.5:1.5b` or `llama3.2:1b`), and verify OpenAI-compatible streaming from `curl` and a 25-line Python `httpx` script.
- **[EARN ACTION — 30m]:** Create/submit accounts on `education.github.com/pack`, `console.groq.com`, `aistudio.google.com`, `kaggle.com`, and confirm your NayaPay Visa international toggle + 24-char PK Bank IBAN are ready.
- **Expected Output:** Working `labs/day61-ollama/docker-compose.yml`, `.env.example`, `test_ollama_stream.py`, and an account readiness checklist noting pending verifications.
- **Completion Criteria:** `docker compose down && docker compose up -d` restarts cleanly without re-downloading weights; Python script streams tokens from Ollama's `/v1/chat/completions` endpoint; free Groq and Gemini API keys return HTTP `200` on a test prompt.

##### Day 62 (Tue, Dec 8) `[P0 — Monetization-Critical]`
- **Topic:** LiteLLM Proxy & Multi-Provider Automatic Fallback Routing
- **Learning Objective:** Configure LiteLLM Proxy in Docker to present one unified OpenAI-compatible API that routes primary requests to local Ollama and automatically fails over to Groq and Gemini free tiers when Ollama is stopped or times out.
- **Why I Need It:** Clients pay significantly more for *reliability* than for a fragile single-model container; automatic failover eliminates single-provider downtime.
- **Industry or Client Relevance:** Active late-2026 Upwork contracts explicitly request LiteLLM gateways combining self-hosted models with third-party fallbacks.
- **Prerequisites:** Day 61 Docker Compose Ollama stack + Groq/Gemini free API keys.
- **Practical Activity:**
  1. Add `litellm` container to your Compose stack using a pinned image tag and `litellm/config.yaml` defining a `model_group` with `ollama/qwen2.5:1.5b` (priority 1), `groq/llama-3.1-8b-instant` (fallback 1), and `gemini/gemini-2.5-flash` (fallback 2), with strict short timeouts (`timeout: 15`) and bounded retries (`num_retries: 1`).
  2. Write a small Python `httpx` test script (`test_failover.py`) that sends 5 requests, pauses while you run `docker compose stop ollama`, and sends 5 more requests—logging which backend served each response and total failover latency.
- **[EARN ACTION — 20m]:** Create your free `loom.com` account, test a 30-second screen+voice clip to verify mic quality, and update your GitHub profile bio & pinned-repo layout for client credibility.
- **Expected Output:** `labs/day62-litellm/config.yaml`, updated `docker-compose.yml`, `test_failover.py`, and saved JSON log proving live failover.
- **Completion Criteria:** Stopping the Ollama container mid-session causes **0 failed client requests**; the Python test script automatically receives valid completions from Groq/Gemini and logs the fallback transition cleanly.

##### Day 63 (Wed, Dec 9) `[P0 — Monetization-Critical]`
- **Topic:** Redis Prompt Caching & Hard Daily Spend Circuit Breakers
- **Learning Objective:** Attach Redis to LiteLLM Proxy to cache repeated prompts and enforce per-key rate limits (`rpm`/`tpm`) and hard daily dollar budget caps (`max_budget`).
- **Why I Need It:** Standard monitoring only tells a client *after* a runaway agent loop drains their API card; hard proxy spend caps and caching create tangible ROI you can pitch directly.
- **Industry or Client Relevance:** Directly solves one of late-2026's top production pain points—runaway agentic spend and redundant prompt token bills.
- **Prerequisites:** Day 62 LiteLLM Proxy running in Docker Compose.
- **Practical Activity:**
  1. Add a pinned `redis:7-alpine` service with persistence enabled and wire LiteLLM's `cache_params` to Redis.
  2. Generate two virtual API keys with LiteLLM (or configure Postgres-backed key budgets / proxy middleware guard): one normal key and one restricted test key (`max_budget: 0.001` or strict `rpm_limit: 2`).
  3. Write a Python timing script (`bench_cache_and_cap.py`) that sends the same prompt 5 times to measure cold vs. cached TTFT, then deliberately triggers the rate/budget cap and asserts a deterministic HTTP `429`/budget-exceeded response.
- **[EARN ACTION — 25m]:** Open `upwork.com` and `freelancer.com` (do NOT bid yet), run Search Strings 1 & 2 from Section 3F.0, and copy 3 real paid job descriptions into `commercial/market-notes.md` so you build *exact* client requirements.
- **Expected Output:** Updated `config.yaml`, `docker-compose.yml` with Redis, `bench_cache_and_cap.py`, and a Markdown measurement table showing cold vs. cached TTFT.
- **Completion Criteria:** Cached repeat prompts show **>80% lower TTFT** than uncached calls; exceeding the configured rate or budget cap returns a clean, deterministic error without forwarding extra calls to the upstream LLM.

##### Day 64 (Thu, Dec 10) `[P0 — Monetization-Critical]`
- **Topic:** Self-Hosted Langfuse Observability & Token Cost Tracing
- **Learning Objective:** Deploy Langfuse (self-hosted via Docker Compose, or document low-RAM fallback to Langfuse Free Cloud if laptop has <=8 GB RAM) and wire LiteLLM + Python calls to stream traces, latency, and token/cost telemetry automatically.
- **Why I Need It:** Visual Langfuse dashboards are the single easiest artifact for non-technical founders to understand during a 2-minute Loom demo—far more persuasive than raw JSON logs. *(Note: Use Langfuse, NOT Helicone, which went into maintenance mode in March 2026.)*
- **Industry or Client Relevance:** High late-2026 demand across Upwork and consultancies (e.g., AED 15,000 / ~$4,080 UAE Langfuse assessment benchmarks) for LLM observability and token FinOps.
- **Prerequisites:** Days 62–63 LiteLLM Proxy + Days 57–60 telemetry fundamentals.
- **Practical Activity:**
  1. Add Langfuse (or connect LiteLLM `success_callback: ["langfuse"]` / `failure_callback: ["langfuse"]` with `.env` keys) and verify zero secret hardcoding.
  2. Run 10 mixed requests (normal, cached, fallback-triggered, and intentionally malformed) and inspect every trace in the Langfuse UI—verifying input/output tokens, model name, latency, and fallback error capture.
  3. Export 2 clean screenshots of the trace view and latency/cost dashboard for future portfolio docs.
- **[EARN ACTION — 25m]:** Create your free `contra.com` account (keep draft until Day 77) and study 3 live Pakistani FastAPI/AI Contra profiles to benchmark clear headlines, visuals, and fixed-price service cards.
- **Expected Output:** Working Langfuse tracing integration, `notes/day64-langfuse-ram-budget.md` (documenting RAM footprint on your laptop vs. a 16 GB client VPS), and 2 trace screenshots.
- **Completion Criteria:** Every request sent through the gateway appears in Langfuse within 5 seconds with accurate model tag, token count, latency, and error status (for the forced failure case).

##### Day 65 (Fri, Dec 11) `[P0 — Monetization-Critical]`
- **Topic:** Nginx Reverse Proxy, Bearer Authentication, Rate Limiting & `.env` Security Hardening
- **Learning Objective:** Lock down all internal inference/proxy ports so only Nginx is publicly exposed, enforcing Bearer authentication, request rate limits, proper SSE streaming headers (`proxy_buffering off`), and non-root container hygiene.
- **Why I Need It:** Auditing AI-generated code and securing exposed port `8000`/`11434` deployments is a top skill separating paid engineers from amateurs—and a direct Upwork job category (Docker/FastAPI security audits).
- **Industry or Client Relevance:** Real client servers routinely get scraped or abused when Ollama/vLLM ports are bound to `0.0.0.0` without authentication.
- **Prerequisites:** Days 50–56 FastAPI service + Day 61–64 Compose network.
- **Practical Activity:**
  1. Write `nginx/nginx.conf` proxying `/v1/` and `/healthz` to your FastAPI gateway with `proxy_buffering off;`, `proxy_http_version 1.1;`, `Connection "";`, `limit_req_zone` rate limiting, and TLS-ready config (plus self-signed local TLS cert test or Caddy option).
  2. Remove host `ports:` bindings from `ollama`, `litellm`, and `redis` in `docker-compose.yml` so they exist strictly on an internal Docker bridge network.
  3. Audit your FastAPI `Dockerfile` to run as a non-root user (`USER appuser`) and verify `.gitignore` blocks `.env` completely.
- **[EARN ACTION — 25m]:** Join `r/LocalLLaMA`, `r/Ollama`, `r/selfhosted`, `r/FastAPI`, `r/comfyui`, and the official LiteLLM + Open WebUI Discord servers; read 10 recent "help/error" posts and log 3 recurring deployment bugs people struggle with.
- **Expected Output:** `nginx/nginx.conf`, hardened `docker-compose.yml`, non-root `Dockerfile`, and `tests/test_security_headers.py`.
- **Completion Criteria:** Unauthenticated requests return `401`; bursting past the Nginx rate limit returns `429`; `ollama`/`redis`/`litellm` ports are unreachable from host `localhost`; SSE streaming still delivers token-by-token without Nginx buffering delays.

##### Day 66 (Sat, Dec 12) `[P0/P2 — Phase 1 Gate & 10% Inference Continuity]`
- **Topic:** Integrating Your Day 50–60 FastAPI Wrapper + Single-GPU vLLM Drop-In Validation
- **Learning Objective:** Connect your existing async FastAPI streaming service (from Days 50–60) to the LiteLLM/Ollama/Langfuse stack and prove that swapping the backend to a real GPU vLLM V1 container requires zero code changes.
- **Why I Need It:** Closes Phase 1 by proving you can deliver *both* CPU/local Ollama stacks AND real cloud GPU vLLM stacks while preserving your Day 29–60 inference engineering foundation.
- **Industry or Client Relevance:** Directly proves readiness for startups that prototype on Ollama and migrate to vLLM when concurrency rises (recall Winder.AI's Sep 2026 finding: vLLM beats Ollama by ~52× at 50 concurrent requests).
- **Prerequisites:** Days 29–35 vLLM basics, Days 50–60 FastAPI + Prometheus, Days 61–65 middleware stack.
- **Practical Activity:**
  1. *(2h — Core)* Wire your Day 50–60 FastAPI service (`/v1/chat/completions` SSE proxy + `/healthz` + `/readyz` + `/metrics`) cleanly in front of LiteLLM and run an end-to-end local test.
  2. *(1.5h — 10% Inference Continuity)* Launch a 20–30 minute single-GPU vLLM V1 container (`vllm/vllm-openai:<pinned-tag>` with `--api-key`, `--gpu-memory-utilization 0.85`, `--max-model-len 4096`, `--enable-prefix-caching`) on **Google Colab Pro** or a **~$0.20–$0.50 Vast.ai RTX 3090** instance, point LiteLLM to that vLLM URL, and verify streaming + KV-cache/VRAM numbers with `nvidia-smi`. Terminate the GPU instance immediately after capturing logs!
- **[EARN ACTION — 25m]:** Create your `vast.ai` account (fund $5 via NayaPay if validating vLLM there — destroy pod right after!) and post 1 short "building in public" technical update on LinkedIn showing your secured Ollama/vLLM + failover stack.
- **Expected Output:** `docker-compose.gpu.yml`, captured `nvidia-smi` + vLLM startup/streaming log (`logs/day66-vllm-proof.txt`), and a clean Phase 1 Gate checklist.
- **Completion Criteria (Phase 1 Gate):** You can bring up the entire secured stack locally in <2 minutes, stream tokens, trigger live failover, view Langfuse traces, and prove a working GPU vLLM swap log with zero idle GPU left running.

---

#### Phase 2: Build Something Demonstrable (December 13–19, 2026 — Days 67–73)

##### Day 67 (Sun, Dec 13) `[P1 — Portfolio-Critical]`
- **Topic:** Clean Portfolio Repository Architecture & One-Command Scaffold (`private-llm-gateway-kit`)
- **Learning Objective:** Create a brand-new, client-ready GitHub repository with clean separation between laptop/CPU (`docker-compose.yml`), GPU (`docker-compose.gpu.yml`), and monitoring (`docker-compose.monitoring.yml`) profiles.
- **Why I Need It:** Clients inspect repo cleanliness within 15 seconds; messy study folders (`artifacts/day42/`) scream "student exercise," while a crisp `Makefile` + `.env.example` signals professional delivery.
- **Industry or Client Relevance:** Mirrors production handover repositories expected in freelance contracts and Junior Model Deployment engineering interviews.
- **Prerequisites:** Phase 1 Gate passed (Day 66).
- **Practical Activity:** Initialize `private-llm-gateway-kit` (Git + `.gitignore` + MIT License), create the exact directory layout from Section 5.1, write `.env.example` with clear comments, pin every Docker image tag (zero `:latest` tags!), and create a `Makefile` (`up`, `down`, `logs`, `test`, `chaos`).
- **[EARN ACTION — 20m]:** Post 1 genuinely helpful answer to a real Docker/Ollama/FastAPI question on Reddit or Discord (zero self-promo; build visible credibility and spot real buyer pain points).
- **Expected Output:** Clean initialized Git repo with `Makefile`, `.env.example`, Compose profiles, and an ASCII/Mermaid architecture diagram in `docs/ARCHITECTURE.md`.
- **Completion Criteria:** Running `cp .env.example .env && make up` brings up the base infrastructure cleanly on a fresh checkout with zero hardcoded paths or secrets.

##### Day 68 (Mon, Dec 14) `[P1 — Portfolio-Critical]`
- **Topic:** Production FastAPI Gateway — Auth, SSE Streaming & Structured Extraction Endpoint (`/v1/extract`)
- **Learning Objective:** Implement the clean, minimal FastAPI service inside `gateway/` combining your Day 50–56 async streaming, cancellation, bounded admission, and a high-demand structured JSON extraction endpoint (`/v1/extract`) validated by Pydantic.
- **Why I Need It:** Adding `/v1/extract` (e.g., extracting structured invoice/lead/resume JSON with strict Pydantic validation and retry-on-invalid-JSON) makes your gateway immediately useful to business/agency buyers who need document/data automation, not just chat.
- **Industry or Client Relevance:** Directly bridges self-hosted LLM infrastructure with the #1 SMB business use case (structured document/email extraction).
- **Prerequisites:** Day 67 repo scaffold + Days 50–56 FastAPI async/SSE code.
- **Practical Activity:** Implement `gateway/auth.py` (Bearer token + `X-Request-ID`), `gateway/schemas.py` (Pydantic request/response + structured extraction schema), and `gateway/app.py` (`/v1/chat/completions` streaming SSE with cancellation cleanup, `/v1/extract` with schema validation + 1 bounded repair retry, `/healthz`, `/readyz`).
- **[EARN ACTION — 20m]:** Save 2 live Upwork/Reddit posts asking for FastAPI LLM streaming or structured JSON extraction (`/v1/extract`) and double-check that your endpoint schema directly matches real business payloads (e.g., invoice/lead/resume JSON).
- **Expected Output:** `gateway/app.py`, `gateway/schemas.py`, `gateway/auth.py`, `gateway/Dockerfile`, `gateway/requirements.txt`.
- **Completion Criteria:** Container builds cleanly as non-root; `/v1/chat/completions` streams SSE smoothly and cleans up cancelled clients; `/v1/extract` returns guaranteed valid JSON matching the Pydantic schema (and clean HTTP `422` on malformed input).

##### Day 69 (Tue, Dec 15) `[P1 — Portfolio-Critical]`
- **Topic:** Failover State Machine, Redis Prompt Caching & Spend Circuit Breakers Inside the Kit
- **Learning Objective:** Integrate Day 62–63 LiteLLM routing, Redis caching, and hard budget/rate circuit breakers cleanly into `private-llm-gateway-kit`, driven strictly by `.env` variables.
- **Why I Need It:** Turns individual Phase 1 lab experiments into an integrated, client-configurable system where a buyer can swap API keys or model names in 60 seconds without editing Python code.
- **Industry or Client Relevance:** Directly matches freelance gateway specs requiring multi-provider failover, caching, and spend protection out of the box.
- **Prerequisites:** Day 68 working FastAPI gateway inside the repo.
- **Practical Activity:** Wire `litellm/config.yaml` and Redis into `docker-compose.yml`; add a `/v1/status/routing` (authenticated) or documented verification command showing active primary/fallback health; test all three paths (local Ollama primary, Groq fallback, Gemini secondary fallback) plus Redis hit and budget-cap trip.
- **[EARN ACTION — 20m]:** Take 1 clean screenshot of your live LiteLLM failover + Redis cache speedup terminal output and save it in `commercial/assets/` for your future Contra service card & LinkedIn launch post.
- **Expected Output:** Integrated `litellm/config.yaml`, `docker-compose.yml`, and verified test output showing primary + fallback + cache + cap behavior.
- **Completion Criteria:** All four resilience controls (primary inference, automatic fallback on primary stop, Redis cache hit, and spend/rate cap enforcement) work reproducibly from `make up`.

##### Day 70 (Wed, Dec 16) `[P1/P2 — Portfolio + 10% Observability Continuity]`
- **Topic:** Dual Observability — Self-Hosted Langfuse Tracing + Prometheus `/metrics` Overlay
- **Learning Objective:** Combine client-friendly LLM tracing (Langfuse) with infrastructure-grade metrics (your Day 57–60 Prometheus `/metrics` TTFT/ITL histograms and scrape config) in one clean kit.
- **Why I Need It:** Langfuse closes freelance founders (cost & prompt visibility); Prometheus closes technical CTOs and MLOps hiring managers (p95/p99 latency & saturation visibility).
- **Industry or Client Relevance:** Real late-2026 Upwork listings explicitly pair LiteLLM + Langfuse + Prometheus/Grafana in the same project.
- **Prerequisites:** Day 64 Langfuse + Days 57–60 Prometheus instrumentation.
- **Practical Activity:** Add `gateway/metrics.py` (cleanly lifted from Days 58–59: request counter, active gauge, TTFT/ITL histograms with bounded labels only—no prompt/request-ID label cardinality bugs!), wire `docker-compose.monitoring.yml`, and verify both Langfuse trace capture and Prometheus target `UP` status simultaneously.
- **[EARN ACTION — 20m]:** Capture 2 crisp Langfuse trace + cost dashboard screenshots and write 3 plain-English business ROI bullets (*"cuts repeat-prompt latency >80%"*, *"0% dropped requests on outage"*, *"blocks runaway API bills"*) for non-technical founders.
- **Expected Output:** `gateway/metrics.py`, `docker-compose.monitoring.yml`, `monitoring/prometheus.yml`, and verified trace + metrics snapshots.
- **Completion Criteria:** Running a 10-request test batch populates both Langfuse traces (with latency & token usage) AND Prometheus `/metrics` histograms with zero service degradation.

##### Day 71 (Thu, Dec 17) `[P1 — Portfolio-Critical]`
- **Topic:** Automated `pytest` Smoke Suite, Chaos Failover Script & Real GPU Benchmark Proof
- **Learning Objective:** Build automated tests that prove auth security, streaming, structured extraction, Redis cache speedup, budget-cap blocking, and live container-kill failover in one command (`make test` & `make chaos`).
- **Why I Need It:** Automated verification is what transforms a hobby repo into a trustworthy client deliverable and protects you from embarrassing live bugs.
- **Industry or Client Relevance:** Proves production QA discipline; also feeds real measured numbers into your README and Loom video.
- **Prerequisites:** Days 67–70 complete integrated stack.
- **Practical Activity:**
  1. Write `tests/test_smoke.py` (pytest + `httpx`) verifying `401` without Bearer key, `200` `/healthz` & `/readyz`, SSE streaming chunks, `/v1/extract` JSON validity, Redis cache TTFT reduction (>80%), and budget/rate-cap rejection.
  2. Write `tests/test_chaos_failover.py` (or `scripts/chaos_test.py`) that sends traffic, kills `ollama` container via Docker CLI, asserts 0% failed requests via fallback, restores `ollama`, and outputs a clean JSON + Markdown evidence table.
  3. Re-verify `docker-compose.gpu.yml` against your Day 66 GPU proof (or run a 15-min Colab/Vast.ai confirmation if anything changed) and record exact numbers honestly (never claim GPU speed from a CPU run!).
- **[EARN ACTION — 20m]:** Post 1 helpful public troubleshooting reply on Reddit/Discord and build a list of 15 small Pakistani, UAE, and APAC AI agencies/founders on LinkedIn in `commercial/target-agencies.md` for Phase 4 outreach.
- **Expected Output:** `tests/test_smoke.py`, `tests/test_chaos_failover.py`, and saved `docs/BENCHMARK_EVIDENCE.md` with honest CPU-local + GPU-validated tables.
- **Completion Criteria:** `make test` and `make chaos` pass 100% deterministically on a fresh `docker compose up` with real, unedited numbers recorded.

##### Day 72 (Fri, Dec 18) `[P1 — Portfolio-Critical]`
- **Topic:** Client-Grade Documentation, `FAILURE_MODES.md` & Handover Runbook
- **Learning Objective:** Write crisp, business-oriented documentation that lets both a non-technical founder and a senior DevOps engineer evaluate and deploy your kit in under 10 minutes.
- **Why I Need It:** Buyers judge your professionalism by your README and runbook before ever replying to your proposal. Documenting real bugs you diagnosed proves authentic hands-on engineering.
- **Industry or Client Relevance:** Directly addresses the #1 freelance handover complaint: "The developer got it working once, then disappeared with zero docs or rollback instructions."
- **Prerequisites:** Day 71 green tests and benchmark evidence.
- **Practical Activity:**
  1. Write `README.md` leading with: Business Problem Solved → Architecture Diagram → Measured Proof Table (Failover 0% drops, Cache TTFT drop, Auth & Spend Cap) → 3-Step Quickstart → Placeholder slot for tomorrow's Loom video.
  2. Write `docs/FAILURE_MODES.md` documenting **3 real container, Nginx SSE buffering, timeout, OOM, or networking bugs** you hit during Days 61–71 (Symptom → Root Cause → Exact Fix → Prevention Check).
  3. Write `docs/CLIENT_RUNBOOK.md` covering initial Ubuntu VPS setup, `.env` secret rotation, container updates, and safe rollback.
- **[EARN ACTION — 20m]:** Write the exact 150-word "About This Project" business summary you will paste into Contra, Upwork Portfolio, and LinkedIn Featured tomorrow so clients understand the ROI in 15 seconds.
- **Expected Output:** Completed `README.md`, `docs/FAILURE_MODES.md`, `docs/CLIENT_RUNBOOK.md`, and `docs/ARCHITECTURE.md`.
- **Completion Criteria:** A clean fresh clone in a separate temporary directory builds and passes `make test` by following *only* your `README.md` instructions with zero undocumented steps.

##### Day 73 (Sat, Dec 19) `[P1 — Phase 2 Gate]`
- **Topic:** Record 2.5-Minute Loom Demo & Publish Public GitHub Portfolio
- **Learning Objective:** Record a crisp, no-fluff technical demonstration video showing live streaming, auth protection, live container-kill failover, Langfuse traces, and spend-cap enforcement, then publish everything live on GitHub.
- **Why I Need It:** Embedding a 2–3 minute Loom walkthrough of a working system is the highest-converting differentiator for a zero-review freelancer on Upwork, Contra, and direct outreach.
- **Industry or Client Relevance:** Lets busy founders verify in 150 seconds that you actually ship working infrastructure rather than buzzwords.
- **Prerequisites:** Day 72 clean repo and fresh-clone test pass.
- **Practical Activity:**
  1. Rehearse once using the 5-beat script in Section 5.1, then record a crisp **2–2.5 minute Loom** (clean terminal font size, zero background clutter, clear calm voice—re-record at most twice; aim for clarity, not Hollywood polish).
  2. Push `private-llm-gateway-kit` publicly to GitHub (double-check `git log -p` to guarantee **zero** leaked API keys or `.env` files!), embed the Loom link and a quick screenshot/GIF at the top of `README.md`, and pin the repository on your GitHub profile.
- **[EARN ACTION — 30m]:** Publish `private-llm-gateway-kit` + your 2.5-min Loom link publicly on GitHub, pin the repo, and verify both links open cleanly in an incognito browser tab.
- **Expected Output:** Public GitHub repository URL, public Loom video URL, and pinned GitHub profile with crisp bio ("AI Deployment & Infrastructure Engineer — Docker, FastAPI, Ollama/vLLM, LiteLLM, Langfuse").
- **Completion Criteria (Phase 2 Gate):** Opening both your GitHub repo URL and Loom link in an incognito browser shows a clean, secret-free, tested, client-ready production showcase.

---

#### Phase 3: Productize the Skill (December 20–25, 2026 — Days 74–79)

##### Day 74 (Sun, Dec 20) `[P0 — Monetization-Critical]`
- **Topic:** Define Your Productized Two-Tier Service Offer (Core Stack + 48-Hour Fast-Cash Wedge)
- **Learning Objective:** Package your technical capability into two crystal-clear fixed-scope service offers with explicit deliverables, turnaround times, pricing bands, and strict exclusions.
- **Why I Need It:** Clients hesitate to hire vague "AI engineers" by the hour; they quickly buy a bounded outcome ("Fix my broken Docker/Ollama/FastAPI setup in 48 hours for $75–$150").
- **Industry or Client Relevance:** Productized fixed-scope offers neutralize zero-review friction and prevent scope creep.
- **Prerequisites:** Phase 2 Gate passed (live repo + Loom demo).
- **Practical Activity:** Create `commercial/SERVICE_OFFERS.md` defining:
  - **Tier 1 (Fast-Cash First-Dollar Wedge — $50–$200 Fixed, 24–48 hrs):** *"Docker / Ollama / vLLM / FastAPI AI Stack Fix & Hardening"* — Fix broken Compose/CUDA/streaming bugs, lock down exposed ports behind Nginx Bearer auth, add automated smoke test + handover note.
  - **Tier 2 (Core Starter Build — $250–$600 Fixed, 3–5 days):** *"Production Private LLM & Resilient AI Gateway Deployment"* — Deploy Ollama or single-GPU vLLM + async FastAPI + LiteLLM multi-provider failover + Redis caching + daily spend cap + Langfuse tracing + Nginx auth + runbook & Loom handover.
  - **Explicit Exclusions Table:** No React/WordPress UIs, no custom model training, no multi-node K8s, no client cloud-bill liability (client owns accounts/keys).
- **[EARN ACTION — 30m]:** Turn `commercial/SERVICE_OFFERS.md` into two ready-to-paste storefront service descriptions (Tier 1: *$50–$200 48-Hr Docker/Ollama/FastAPI Fix*; Tier 2: *$250–$600 Private LLM & Resilient AI Gateway Setup*).
- **Expected Output:** `commercial/SERVICE_OFFERS.md` (1-page client-readable offer sheet you can share as PDF/Notion/GitHub Gist).
- **Completion Criteria:** Every offer clearly specifies: Problem Solved, Exact Deliverables, Included vs. Excluded, Delivery Timeline, Tools Used, Client Prerequisites, and Starter Price Range.

##### Day 75 (Mon, Dec 21) `[P0 — Monetization-Critical]`
- **Topic:** Client Intake Questionnaire, Lightweight SOW & Honest Scoping Scripts
- **Learning Objective:** Build reusable operational templates for scoping a micro-project safely, communicating limitations honestly, and protecting yourself from unpaid scope creep.
- **Why I Need It:** Your first client interaction can collapse if you quote blindly without checking their server specs, OS, RAM/VRAM, or payment terms.
- **Industry or Client Relevance:** Professional scoping immediately distinguishes reliable independent engineers from chaotic beginners.
- **Prerequisites:** Day 74 `SERVICE_OFFERS.md`.
- **Practical Activity:** Write `commercial/SCOPING_AND_SOW.md` containing:
  1. **6-Question Technical Intake Form** (Host OS & RAM/GPU? CPU vs. NVIDIA? Expected concurrent users? Desired models/APIs? Auth/domain ready? Target deadline?).
  2. **1-Page Plain-English Micro-SOW Template** (Fixed deliverable list, acceptance smoke test definition, 50% upfront / escrow milestone structure, 7-day bug-fix warranty on delivered scope only, client owns infrastructure keys).
  3. **3 Honest Communication Scripts** (declining out-of-scope UI work, disclosing when a client's 8 GB RAM VPS cannot fit a 32B model, and proposing a small paid discovery/fix milestone first).
- **[EARN ACTION — 20m]:** Save your 6-Question Intake Form and 1-page Micro-SOW as quick-copy snippets (Notion/Google Doc/text file) so you can reply to any live client lead within 10 minutes.
- **Expected Output:** `commercial/SCOPING_AND_SOW.md`.
- **Completion Criteria:** You can take any real Upwork/Reddit post and generate a complete, honest scoping reply + milestone breakdown in under 10 minutes.

##### Day 76 (Tue, Dec 22) `[P0 — Monetization-Critical]`
- **Topic:** Pakistan Payment Rails, Cloud Card Setup & Settlement Verification
- **Learning Objective:** Verify every financial rail needed to receive legitimate international or local payments cleanly in Pakistan—without getting blindsided by Wise/Fiverr myths or banking mismatches.
- **Why I Need It:** You cannot hit Stage 8 ("Payment Received") if a client wants to pay on Dec 29 and you have no verified IBAN, Upwork payout method, or card for Connects.
- **Industry or Client Relevance:** Uses verified late-2026 Pakistan rules (Finance Act 2026 Sec 236Y 0.5%/1%, Upwork $0.99 Direct-to-Bank, Wise-to-PK-IBAN, Elevate Pay, Raast).
- **Prerequisites:** CNIC + personal Pakistani bank account + NayaPay account (checked on Day 61).
- **Practical Activity:**
  1. Confirm your exact **24-character Pakistani Bank IBAN**, SWIFT/BIC code, and CNIC-matching account title (save in a private offline note for fast client invoicing).
  2. Verify your **NayaPay Visa card** is enabled for international e-commerce (allocate a strict micro-budget: max $15–$20 for Upwork Connects + $5–$10 cloud GPU testing if needed).
  3. Verify **Upwork Direct to Local Bank** readiness (and initiate **Elevate Pay** verification early so any multi-week onboarding runs passively in the background for Q1 2027).
  4. Write a 1-page `commercial/PAYMENT_PLAYBOOK_PK.md` specifying which rail to offer each buyer type (Upwork Escrow → Direct-to-Bank; Direct Foreign Client → Client Wise-to-PK-IBAN or Contra; Local PK Client → Instant Raast/IBAN).
- **[EARN ACTION — 45m]:** Complete all Pakistan payment rails live: verify Upwork **W-8BEN + Direct to Local Bank** IBAN, test NayaPay Visa balance for $15–$20 Connects cap, submit **Elevate Pay** onboarding, and save a clean 1-page Invoice template with your PK IBAN + Raast ID.
- **Expected Output:** Private verified IBAN/rail checklist + `commercial/PAYMENT_PLAYBOOK_PK.md`.
- **Completion Criteria:** You have at least **two verified, zero-blocker ways** to legally receive >= $1 immediately (one international rail + one instant local Raast/IBAN rail) and a verified NayaPay card for controlled Connects/cloud spend.

##### Day 77 (Wed, Dec 23) `[P0 — Monetization-Critical]`
- **Topic:** Launch Zero-Commission Contra Storefront & Focused Upwork Profile
- **Learning Objective:** Publish credible, honest, portfolio-first freelancer profiles on **Contra** and **Upwork** anchored by `private-llm-gateway-kit` and your Loom walkthrough.
- **Why I Need It:** Gives every direct lead and marketplace buyer a verified, professional storefront showing focused infrastructure competence rather than generic "I do everything" desperation.
- **Industry or Client Relevance:** Contra charges 0% commission and already has Pakistani FastAPI/AI engineers active; Upwork holds the deepest weekly stream of self-hosted LLM and deployment jobs.
- **Prerequisites:** Day 73 public GitHub + Loom; Day 74 offers; Day 76 payment readiness.
- **Practical Activity:**
  1. Publish **Contra** profile: Headline *"AI Deployment & Infrastructure Engineer — Docker, FastAPI, Private LLMs (Ollama/vLLM), LiteLLM & Langfuse"*, add `private-llm-gateway-kit` as a portfolio project with Loom link, list your Tier 1 & Tier 2 fixed services.
  2. Publish/optimize **Upwork** profile (strictly honest—no fake job titles or inflated years! Frame clearly as an AI Systems & Deployment Developer backed by reproducible open-source production kits & automated tests). Complete identity/tax W-8BEN form cleanly so payouts are never frozen.
  3. Update your **LinkedIn** headline & Featured section with your GitHub repo and Loom demo.
- **[EARN ACTION — 60m]:** Publish your live **Contra** storefront (2 fixed-price service cards + GitHub/Loom project), publish your live **Upwork** profile (save all 3 Sniper Search Strings), and pin GitHub + Loom to your **LinkedIn Featured** section.
- **Expected Output:** Live Contra URL, live Upwork URL (W-8BEN completed), updated LinkedIn profile.
- **Completion Criteria:** All three profiles are publicly viewable, free of typos/exaggerations, and prominently feature your live GitHub repo + 2.5-minute Loom walkthrough within the first scroll.

##### Day 78 (Thu, Dec 24) `[P0 — Monetization-Critical]`
- **Topic:** Proposal Playbook + Soft-Launch Value-First Community Troubleshooting
- **Learning Objective:** Build your non-spam diagnostic outreach templates and begin answering real technical deployment problems publicly—seeding warm leads *before* the Dec 26–31 sprint begins.
- **Why I Need It:** Waiting until Dec 26 to send your very first message leaves almost zero time for multi-day reply cycles before January 1. Starting value-first troubleshooting on Dec 24 buys you 48 extra hours of lead momentum.
- **Industry or Client Relevance:** Real buyers actively post broken Ollama/vLLM/Docker/FastAPI/ComfyUI threads on Reddit and Discord even during holiday week.
- **Prerequisites:** Day 77 live profiles + Day 73 Loom demo.
- **Practical Activity:**
  1. Finalize 3 short, tailored outreach templates in `commercial/PROPOSAL_PLAYBOOK.md`: (a) Upwork Sniper Bid (<140 words), (b) Direct Founder/Agency LinkedIn/Email Diagnostic Note (<90 words), (c) Helpful Reddit/Discord Public Fix Reply (zero spam, offer DM only if they want hands-on help).
  2. Create `commercial/LEAD_TRACKER.md` (columns: Date, Channel, Client/Handle, Problem, Pitch/Help Sent, Stage 4–8 Status, Next Follow-Up).
  3. Spend 90 minutes finding **5 real, recent broken deployment threads** across `r/LocalLLaMA`, `r/Ollama`, `r/selfhosted`, `r/FastAPI`, and LiteLLM/Open WebUI Discords, and post genuinely helpful, accurate technical diagnoses (linking your repo *only* when directly relevant).
- **[EARN ACTION — 60m]:** Execute Soft-Launch Outreach: post **5 genuinely helpful diagnostic answers** on fresh Reddit/Discord deployment threads (ending with the low-pressure DM invite) and log every thread in `commercial/LEAD_TRACKER.md`.
- **Expected Output:** `commercial/PROPOSAL_PLAYBOOK.md`, `commercial/LEAD_TRACKER.md`, and 5 logged public technical troubleshooting replies.
- **Completion Criteria:** At least 5 genuinely helpful technical answers posted with zero spam warnings, plus your tracking spreadsheet ready for Phase 4.

##### Day 79 (Fri, Dec 25) `[P0/P1 — Phase 3 Gate + Optional Backup Teaser]`
- **Topic:** Full Client Handover Dry-Run + Optional Modal Serverless Micro-Asset (Backup Service Primer)
- **Learning Objective:** Rehearse an end-to-end client delivery under time pressure so you can deliver your first paid gig calmly in 24–48 hours—and optionally ship a tiny Modal scale-to-zero vLLM script to unlock Backup Service leads.
- **Why I Need It:** Rehearsing deployment on a clean environment exposes hidden assumptions before a paying client ever sees them.
- **Industry or Client Relevance:** Proves operational repeatability and optionally widens your Phase 4 target pool to serverless GPU inquiries.
- **Prerequisites:** Days 67–78 complete.
- **Practical Activity:**
  1. *(90m — Mandatory Phase 3 Gate)* Spin up a fresh Ubuntu environment (Azure $100 Student VM or fresh WSL2 distro), clone `private-llm-gateway-kit` from GitHub, configure `.env` from scratch, run `make up && make test && make chaos`, and record the exact minutes elapsed + any hiccup fixed in `docs/CLIENT_RUNBOOK.md`.
  2. *(90m — Optional Backup Primer, ONLY if Primary dry-run passed cleanly)* Verify Modal Starter ($0.50 card check via NayaPay + **immediately set $30 hard spending cap**!) and deploy `modal-vllm-zero-idle-starter` (Section 5.2) logging cold vs. warm latency and `$0` idle billing.
- **[EARN ACTION — 45m]:** Finish your <45-min clean-room deploy dry-run, finalize your list of 15 target PK/UAE/APAC AI agencies, and (if ahead of schedule) verify `modal.com` ($0.50 check + **$30 hard cap**) for your Backup Service teaser.
- **Expected Output:** Timed clean-room dry-run log (`commercial/dryrun-day79.md`), updated runbook, and (optional) `modal-vllm-zero-idle-starter` repo/gist.
- **Completion Criteria (Phase 3 Gate):** Clean-room deploy + full test suite passes in **< 45 minutes**; Contra, Upwork, payment rails, offers, SOW, and lead tracker are 100% live and verified.

---

#### Phase 4: Client Acquisition & Paid Delivery (December 26–31, 2026 — Days 80–85)

> [!IMPORTANT]
> **Phase 4 Operating Rule:** Every single day from Dec 26 to Dec 31 must prioritize **Stage 4 → Stage 8 revenue actions** (diagnosing real buyer problems, sending tailored proposals, jumping on scoping chats, delivering paid micro-work, and requesting payment). Do **not** hide behind "refactoring code" or "learning one more tool" during Phase 4!

##### Day 80 (Sat, Dec 26) `[P0 — Monetization-Critical]`
- **Topic:** Acquisition Blitz 1 — Non-Holiday Markets (Pakistani/MENA/APAC Agencies & Live Technical Communities)
- **Learning Objective:** Execute your first focused direct-outreach wave targeting builders and agencies who are actively working during Western Christmas week and can settle fast.
- **Why I Need It:** Maximizes your realistic probability of landing AND clearing >= $1 before Jan 1 by bypassing the US/EU holiday slowdown and 9-day Upwork clearing lag.
- **Industry or Client Relevance:** Pakistani software houses, UAE/MENA agencies, and indie AI builders actively ship AI integrations in late December and value reliable Docker/FastAPI/LLM gateway help.
- **Prerequisites:** Phase 3 Gate passed (Day 79).
- **Practical Activity:**
  1. Identify **10 small AI/software agencies or indie SaaS founders** (Pakistan, UAE, APAC, or active indie builders on LinkedIn/X) building chatbots, RAG, or LLM apps. Send **10 hyper-personalized, short diagnostic messages** offering your **$50–$150 48-hour Docker/LLM Gateway Fix or Setup** with your Loom link (zero copy-paste spam—mention one real detail from their product/post).
  2. Post **3–5 helpful public troubleshooting fixes** on Reddit (`r/LocalLLaMA`, `r/Ollama`, `r/selfhosted`, `r/comfyui`) and AI builder Discords; follow up politely on any Day 78 threads.
  3. Publish one crisp technical LinkedIn post (*"Why exposed Ollama/FastAPI prototypes crash in production—and how I built a single-command Docker gateway with automatic Groq/Gemini failover, Redis caching & Langfuse tracing"*) embedding your Loom demo.
- **[EARN ACTION — 120m]:** Execute Blitz 1: send **10 personalized 4-line DMs** to PK/UAE/APAC agency founders & indie builders, post **3–5 fresh Reddit/Discord fixes**, and publish your **LinkedIn technical demo post** with Loom link.
- **Expected Output:** 10 logged personalized outreach notes, 3–5 community fixes, 1 published LinkedIn technical post, updated `LEAD_TRACKER.md`.
- **Completion Criteria:** >= 13 total high-quality, non-spam touchpoints sent and logged before day's end.

##### Day 81 (Sun, Dec 27) `[P0 — Monetization-Critical]`
- **Topic:** Acquisition Blitz 2 — Sniper Upwork Bidding & Warm-Lead Follow-Up
- **Learning Objective:** Execute disciplined sniper bidding on Upwork without burning Connects, while actively converting any responses from Days 78–80 into scoped micro-project calls.
- **Why I Need It:** Upwork holds active verified buyers posting Ollama, vLLM, FastAPI, Docker, and LiteLLM specs even between Christmas and New Year.
- **Industry or Client Relevance:** Directly practices real marketplace qualification, technical diagnosis under pressure, and risk-reversed fixed-milestone pitching.
- **Prerequisites:** Verified Upwork profile + hard $15–$20 Dec Connects budget + Day 78 Proposal Playbook.
- **Practical Activity:**
  1. Run 3 timed Upwork feed sweeps (morning, afternoon, late evening PKT to catch US/EU/UAE posts within <6 hours) filtering strictly for: **Payment Verified + <15 proposals + keywords (`ollama`, `vllm`, `litellm`, `langfuse`, `open webui`, `fastapi llm`, `docker ai`, `runpod`, `modal`)**.
  2. Send **3–5 sniper proposals** (only if listings pass all 4 filters! Never force bad bids just to hit a quota). Every proposal opens with a 2-sentence architectural diagnosis, includes your Loom link, and offers a low-risk **$50–$150 initial milestone**.
  3. Send **5 more targeted direct pitches** to agencies/founders and reply within <30 minutes to every incoming reply from Day 80.
- **[EARN ACTION — 120m]:** Execute Blitz 2: run 3 timed Upwork sniper sweeps (morning/afternoon/evening PKT), send **3–5 strict-filter proposals** (<= $20 Connects cap, 0 boosts, opening with a 2-line fix + Loom link) + **5 more direct pitches**.
- **Expected Output:** 3–5 qualifying Upwork sniper bids + 5 direct pitches logged in `LEAD_TRACKER.md`, with exact Connects spent recorded.
- **Completion Criteria:** Total Connects spent stays <= $15–$20 cap; zero boosted bids; 100% of warm replies answered within 1 hour.

##### Day 82 (Mon, Dec 28) `[P0 — Monetization-Critical]`
- **Topic:** Scoping Conversations, Micro-Milestone Negotiation & Locking In a Paid Agreement
- **Learning Objective:** Convert warm technical responses into a written, fixed-scope paid micro-agreement ($25–$250) with clear acceptance criteria and a fast-clearing payment rail.
- **Why I Need It:** Dec 28 is the critical cutoff to start a 24–48 hour paid delivery so you can hand it over on Dec 29–30 and have payment received by Dec 31 / Jan 1!
- **Industry or Client Relevance:** Real client negotiation—aligning expectations, refusing unsafe scope, and agreeing on verifiable "done" conditions before writing code.
- **Prerequisites:** Active Stage 4–5 outreach pipeline from Days 78–81.
- **Practical Activity:**
  1. Follow up politely (1 short message, zero pushiness) with every non-responder from Dec 24–26 who viewed your profile/Loom or engaged publicly.
  2. For every Stage 5 lead: run your 6-Question Intake Form (Day 75), state technical limitations honestly, propose a crisp **24–48 hour fixed micro-project** (e.g., fix their Docker Compose stack, configure Nginx auth + LiteLLM fallback, or set up private Ollama + FastAPI wrapper), and send your 1-page Micro-SOW.
  3. **Payment Rail Lock:** For direct clients, confirm **Wise-to-PK-IBAN** or **local Raast/IBAN** (50% upfront or upon verified live demo); for Upwork/Contra, ensure the **milestone is funded in escrow** before starting work!
  4. If zero leads have reached Stage 5 by midday Dec 28, pivot hard to **5 urgent micro-fix offers** on active Reddit/Discord/local Pakistani tech groups (*"I will fix your broken Docker/Ollama/FastAPI/Python AI script today for $25–$50—pay only once the smoke test passes"*).
- **[EARN ACTION — 150m]:** Convert warm Stage 5 replies into a **Stage 6 Paid Agreement**: run intake questions, send 1-page Micro-SOW, lock funded Upwork/Contra escrow OR Wise-to-PK-IBAN / Raast deposit; if 0 replies by midday, post 5 targeted $25–$50 same-day micro-fix offers in active tech communities.
- **Expected Output:** Signed/funded micro-project agreement (Stage 6) OR updated active pipeline with >= 25 cumulative personalized pitches logged.
- **Completion Criteria:** At least one active scoping thread negotiated cleanly using your SOW/honest-boundary standards, with zero unpaid speculative builds.

##### Day 83 (Tue, Dec 29) `[P0 — Monetization-Critical]`
- **Topic:** Paid Micro-Project Execution — Build, Secure & Verify Client Deliverable
- **Learning Objective:** Execute your won paid micro-project to production hygiene standards—or, if still converting warm leads, deliver high-trust 90-second custom diagnostic Loom audits to your top 3 prospects while continuing sniper outreach.
- **Why I Need It:** Clean, fast, bug-free first delivery earns your first review, testimonial, and repeat business—far more valuable than the dollar amount itself.
- **Industry or Client Relevance:** Real production client delivery under a real deadline.
- **Prerequisites:** Stage 6 funded/confirmed agreement (or active Stage 5 leads).
- **Practical Activity:**
  - **If Stage 6 Won (Top Priority):** Clone/inspect client setup on a clean branch; implement the exact agreed fix/deployment; run `pytest`/curl smoke tests verifying auth, streaming, failover, and restart resilience; audit for zero leaked keys or open debug ports; prepare concise handover notes.
  - **If Still in Stage 4–5:** Send 5 more sniper pitches + record 2–3 ultra-short (60–90 sec) personalized diagnostic Looms addressing specific live public job specs or founder problems—never doing full free work, only demonstrating clear root-cause diagnosis.
- **[EARN ACTION — 150m]:** Execute & smoke-test the won paid micro-project (or send 5 fresh sniper bids + 3 custom 60–90 sec diagnostic Looms to your top warm leads).
- **Expected Output:** Tested client deliverable ready for handover (or 3 custom diagnostic outreach assets + updated `LEAD_TRACKER.md`).
- **Completion Criteria:** Client solution passes every agreed acceptance criterion on a clean restart with zero security regressions; client receives a crisp end-of-day progress update.

##### Day 84 (Wed, Dec 30) `[P0 — Monetization-Critical]`
- **Topic:** Client Handover, Walkthrough Video & Professional Payment Request
- **Learning Objective:** Deliver the finished work cleanly with a short handover walkthrough, confirm client approval, and professionally request milestone release / invoice settlement.
- **Why I Need It:** Smooth handover and clear, confident payment requests close Stage 7 → Stage 8 cleanly and earn glowing reviews.
- **Industry or Client Relevance:** Professional engineering delivery & invoicing workflow.
- **Prerequisites:** Day 83 verified deliverable.
- **Practical Activity:**
  1. Deliver the client's repository/PR/deployment along with a **2-minute custom Loom handover** showing: what was fixed/built, how to run smoke tests, how to rotate keys, and how to roll back safely.
  2. Once the client confirms acceptance:
     - **Upwork/Contra:** Submit work formally through the milestone button and politely ask them to approve & release.
     - **Direct International / Local Client:** Send a crisp 1-page PDF/text invoice showing deliverable summary, agreed amount, and your verified **PK IBAN / Raast details**, requesting settlement before Dec 31.
  3. Ask honestly: *"If this saved you time, a short 2-sentence testimonial I can quote (or a platform review) would mean a lot."*
  4. Continue 3–5 sniper bids for January pipeline momentum so you never go dry after Project #1.
- **[EARN ACTION — 120m]:** Deliver client handover + 2-min custom walkthrough Loom, submit milestone / send PK IBAN or Raast invoice immediately upon client approval, request a 2-sentence honest testimonial, and send 3 pipeline bids for January.
- **Expected Output:** Delivered handover package, client acceptance confirmation (Stage 7), and formal payment/milestone release request sent.
- **Completion Criteria:** Work formally approved by client and payment initiated—or active warm pipeline ready to close on Dec 31 / early January.

##### Day 85 (Thu, Dec 31) `[P0 — Year-End First-Dollar Audit & Jan 1 Gate]`
- **Topic:** First-Dollar Settlement Verification, Honest Retrospective & January Launch Lock-In
- **Learning Objective:** Audit your exact position across all 8 Funnel Stages with zero self-deception, verify actual received funds, extract concrete lessons, and lock in Day 86 (Jan 1) execution.
- **Why I Need It:** Prevents false optimism or discouragement. Whether you hit Stage 8 today or have a funded Stage 6–7 escrow clearing in Week 1 of January, honest data tells you exactly what to adjust on Jan 1.
- **Industry or Client Relevance:** Real founder/freelancer pipeline discipline.
- **Prerequisites:** Days 61–84 completed.
- **Practical Activity:**
  1. Reconcile `FIRST_DOLLAR_PROGRESS_TRACKER.md` across all 8 stages:
     - **Outcome A (Stage 8 Achieved — >= $1 Received):** Archive payment proof/receipt (and bank PRC if international!), record exact channel & winning pitch in `commercial/RETROSPECTIVE_DEC2026.md`, and raise starter target to $150–$600 for January.
     - **Outcome B (Stage 6–7 Achieved — Funded Escrow / Pending Clearing):** Record exact expected settlement date (e.g., Jan 5–9), celebrate real commercial traction without mislabeling pending funds as cleared, and stay focused on delivery.
     - **Outcome C (Stage 4–5 Only — Zero Paid Close Yet):** Run a ruthless bottleneck audit (Low reply rate <10% → sharpen opening diagnosis & Loom thumbnail; Replies but no close → lower initial wedge milestone to $50–$100 & tighten scoping speed; Low leads → immediately activate Backup Service Serverless GPU build on Jan 1!).
  2. Prepare your workspace for **Day 86 (Jan 1, 2027)**: confirm Modal Starter ($30/mo credit) + RunPod ($10 deposit) readiness.
- **[EARN ACTION — 60m]:** Reconcile all 8 Funnel Stages honestly in `FIRST_DOLLAR_PROGRESS_TRACKER.md`, archive payment receipt/PRC if Stage 8 cleared, diagnose any Stage 4->6 bottleneck, and prep Day 86 Modal Serverless launch.
- **Expected Output:** Completed `commercial/RETROSPECTIVE_DEC2026.md`, reconciled `FIRST_DOLLAR_PROGRESS_TRACKER.md`, and locked Day 86 kickoff plan.
- **Completion Criteria (Dec 31 Sprint Gate):** Complete, truthful 8-stage funnel report finalized; zero active unpaid cloud GPUs running; ready to start Day 86 on Jan 1 without losing a single day of momentum.

---
## 3G. January–March 2027 Continuation & Expansion (Days 86–175)

Starting **January 1, 2027 (Day 86)**, your curriculum compounds your commercial momentum while **systematically absorbing every valuable remaining competency from your original Track 1 (Days 61–112)**—re-sequenced so every technical module either expands your billable services or directly prepares you for Path B retainers and Summer 2027 MLOps / Model Deployment roles.

### Priority Balance Shift Across Q1 2027

| Month (2027) | Days | Commercial / Portfolio / Inference Split | Commercial Objective | Original V1 Track 1 Modules Absorbed |
|---|---|---|---|---|
| **January** | **Days 86–116** | **60% Commercial Skills & Delivery / 30% Acquisition & Serverless Portfolio / 10% Inference Continuity** | Launch **Backup Service (Serverless GPU APIs on Modal & RunPod)** + close 1–2 starter contracts ($150–$600) + first verified reviews | Original Days 61–63 (Grafana/PromQL & slow-request log correlation) embedded in real gateways |
| **February** | **Days 117–144** | **50% Client Delivery & Path B Positioning / 20% Benchmark Authority / 30% Inference Systems** | Ship **Empirical vLLM vs. SGLang vs. Ollama Benchmark & FinOps Audit** (Project 3) + convert starter clients into optimization/retainer work | Original Days 71–91 (Batching/scheduling flags, backpressure, fault injection, post-mortems, capacity & token-cost modeling) |
| **March** | **Days 145–175** | **40% Higher-Margin Delivery ($25–$40/hr) / 20% Internship & Compliance / 40% Quantization & Eval Systems** | Ship **Automated Quantization & Model Migration Eval CI Gate** (Project 4 on free Kaggle Dual T4s) + raise rate floor + apply for Summer 2027 PK/remote internships | Original Days 64–70 (Quantization math, AWQ/FP8/GGUF comparison, quality regression & Pareto frontier) + Days 92–112 (replaced by 4 commercial repos + application packet) |

---

#### Month 1: January 2027 — Serverless GPU Expansion & Consistent Paid Delivery (Days 86–116)

#### Week 13 (Days 86–92 | Jan 1–7) — Modal Serverless GPU Deployment `[P0/P1]`
*Every day below maintains the 9-field execution discipline; compressed into structured daily build cards.*

- **Day 86 (Jan 1) `[P0]` — Modal SDK Setup, Volumes & Spending Guardrails:**
  - *Objective:* Configure Modal Starter ($30/mo credit, $30 hard cap), create a persistent Modal Volume, and cache a Hugging Face model (`Qwen/Qwen2.5-3B-Instruct` or `7B-AWQ`) without re-downloading on cold boot.
  - *Why / Client Relevance:* Eliminates 40–90s weight download delays on scale-to-zero GPUs.
  - *Prereqs:* Day 66 vLLM basics + NayaPay card verified ($0.50 check).
  - *Activity → Output → Criteria:* Run `modal setup`, write `modal_volume_download.py`, verify cached files in Modal dashboard; Criteria: model weights persist in Modal Volume and billing cap is locked at $30.
- **Day 87 (Jan 2) `[P0]` — Scale-to-Zero vLLM Endpoint on Modal (`@app.function`):**
  - *Objective:* Deploy an OpenAI-compatible vLLM endpoint on a Modal T4/L4 GPU that scales to zero after 60s idle.
  - *Why / Client Relevance:* Directly solves the #1 SaaS complaint: paying $1,000–$5,000/mo for 23%-utilized always-on GPUs.
  - *Prereqs:* Day 86 Modal Volume + Day 66 vLLM launch flags.
  - *Activity → Output → Criteria:* Ship `modal_vllm_server.py` + `test_modal_vllm.py`; Criteria: endpoint serves valid SSE tokens, scales down to 0 containers after idle window, and confirms $0 idle spend in Modal logs.
- **Day 88 (Jan 3) `[P1]` — Cold-Start Phase Profiling & Memory Snapshots on Modal:**
  - *Objective:* Instrument exact seconds across cold-start phases (container boot → imports → weight load → CUDA warmup → first token) and compare before vs. after Modal Memory Snapshots / volume tuning.
  - *Why / Client Relevance:* Gives concrete before/after cold-start reduction tables clients pay for.
  - *Prereqs:* Day 87 live Modal vLLM server.
  - *Activity → Output → Criteria:* Write `bench_cold_start.py` and save `docs/modal-coldstart-table.md`; Criteria: 3 cold-start trials before and after optimization logged honestly with per-1,000-request cost estimate.
- **Day 89 (Jan 4) `[P0]` — Async FastAPI Client Gateway & Webhook Pattern for Serverless GPUs:**
  - *Objective:* Build a lightweight FastAPI client proxy that calls serverless GPU endpoints asynchronously (`httpx`), handles cold-start timeouts cleanly, and exposes polling/webhook status.
  - *Why / Client Relevance:* Client web apps time out on 30-second cold starts unless wrapped in async job submission/polling.
  - *Prereqs:* Day 68 FastAPI gateway + Day 87 Modal endpoint.
  - *Activity → Output → Criteria:* Ship `client_proxy/app.py` + `tests/test_async_jobs.py`; Criteria: cold-start request returns job ID immediately, polls to completion cleanly, and retries transient 503s with bounded backoff.
- **Day 90 (Jan 5) `[P0]` — RunPod Serverless Architecture & Slim Custom Dockerfile (vLLM / ComfyUI):**
  - *Objective:* Fund $10 on RunPod (or start with RunPod CLI/Docker local build), understand `runpod/worker-comfyui` and vLLM serverless handlers, and slim a custom Dockerfile using multi-stage builds + `.dockerignore`.
  - *Why / Client Relevance:* Low-competition freelance niche on Upwork and `r/comfyui` ($100 quick tweaks to $1,500+ full pipelines).
  - *Prereqs:* Days 10–13 Docker + Day 65 image hygiene.
  - *Activity → Output → Criteria:* Build `runpod/Dockerfile` + handler script, verify image size reduction vs. naive build; Criteria: slim image builds cleanly and passes local handler unit test.
- **Day 91 (Jan 6) `[P0]` — RunPod Network Volumes, Flashboot & Cloudflare R2 / S3 Output Upload:**
  - *Objective:* Mount a RunPod Network Volume with symlinked model weights, enable Flashboot, invoke `/run` asynchronously, and upload generated output assets (or structured inference outputs) to Cloudflare R2 free tier / S3.
  - *Why / Client Relevance:* Returning large media/JSON payloads directly over HTTP fails in production; S3/R2 signed URLs are the standard freelance deliverable.
  - *Prereqs:* Day 90 RunPod Dockerfile + free Cloudflare R2 account.
  - *Activity → Output → Criteria:* Deploy live RunPod Serverless test endpoint (~$1–$2 test spend), run `test_runpod_async.py`, verify asset uploaded to R2 + endpoint scaled to 0; Criteria: end-to-end `/run` → `/status` → R2 URL succeeds with zero idle workers left active.
- **Day 92 (Jan 7) `[P0]` — Ephemeral Batch GPU Auto-Shutdown Script (Vast.ai / RunPod API):**
  - *Objective:* Write a Python CLI script that provisions an ephemeral Vast.ai or RunPod pod via API, runs a batch inference queue, uploads outputs to R2/S3, and **auto-terminates the pod** in a `try/finally` block (with safety timeout!).
  - *Why / Client Relevance:* Directly matches active Upwork listings ("Connect to GPU, run batch queue, auto-shutdown for zero idle spend").
  - *Prereqs:* Day 91 R2 upload + Days 1–4 Python error/lifecycle hygiene.
  - *Activity → Output → Criteria:* Ship `batch_runner/ephemeral_gpu.py` + dry-run/live test log; Criteria: simulated error inside batch loop still triggers guaranteed pod destruction in `finally`.

#### Week 14 (Days 93–99 | Jan 8–14) — Publish Portfolio Project 2 (Serverless GPU Kit) & Client Outreach `[P0/P1/P2]`
- **Days 93–95 (Jan 8–10) `[P1]`:** Assemble **Portfolio Project 2 (`serverless-gpu-inference-kit`)** with `/modal`, `/runpod`, `/batch_runner`, before/after cold-start timing table, per-1,000-request unit economics, `pytest` smoke tests, and `FAILURE_MODES.md`.
- **Day 96 (Jan 11) `[P1]`:** Record **2-minute Loom Demo #2** showing live Modal + RunPod scale `0 → active → 0` with zero idle GPU spend; publish publicly on GitHub and add to Contra, Upwork, and LinkedIn.
- **Days 97–98 (Jan 12–13) `[P2 — 10% Inference Continuity, Absorbing V1 Days 61–63]`:** Add Grafana dashboard JSON + 5 PromQL queries (request rate, error ratio, active requests, p95 TTFT, p95 ITL) and a documented slow-request log correlation drill to `private-llm-gateway-kit`.
- **Day 99 (Jan 14) `[P0 — Week 14 Gate]`:** Update Upwork & Contra profiles with **both** services (Private LLM/AI Gateways + Serverless Cloud GPU APIs). Audit pipeline: every client message answered, Loom #1 & #2 linked cleanly.

#### Weeks 15–16 (Days 100–116 | Jan 15–31) — Full-Throttle Dual-Service Client Acquisition & First Starter Contracts `[P0]`
- **Daily Operating Rhythm (Jan 15–31):**
  - **90 min/day — Client Acquisition:** 8–12 sniper Upwork bids/month (hard $20–$30/mo Connects cap, never boost, strict 4-filter gate), daily helpful answers in `r/comfyui`, `r/LocalLLaMA`, `r/Ollama`, and `r/mlops`, 5 tailored agency/startup outreach notes/week, and 1 technical LinkedIn breakdown post/week.
  - **90–150 min/day — Paid Client Delivery (Top Priority once won!)** OR **Controlled Productized Skill Hardening** (building reusable starter templates for Open WebUI + RAG document ingestion or ComfyUI API wrappers based on the *exact* patterns appearing in real client job posts).
- **January 31 Commercial Gate:** Target **1–2 completed paid starter contracts ($150–$600 fixed or $20–$30/hr)**, **first verified client review/testimonial**, and **100% cleared payment proof** in your Pakistani bank account.

---

#### Month 2: February 2027 — Empirical Benchmarking, SGLang & Path B Authority (Days 117–144)

*Directly absorbs Original V1 Track 1 Days 71–91 (Batching, Scheduling, Backpressure, Fault Injection, Post-Mortems, Capacity & Token Economics) while building **Portfolio Project 3** to unlock higher-margin Path B consulting.*

#### Weeks 17–18 (Days 117–130 | Feb 1–14) — vLLM vs. SGLang vs. Ollama Empirical Benchmark & Scheduling Tuning `[P2/P1]`
- **Days 117–120 (Feb 1–4) `[P2]`:** Deploy **SGLang** alongside **vLLM (V1)** and **Ollama** on an identical rented 24 GB cloud GPU (Vast.ai RTX 4090 at ~$0.47/hr or RunPod L4 at ~$0.69/hr; total February compute budget **~$4–$5**). Practice tuning `--max-num-seqs`, `--max-num-batched-tokens`, `--enable-prefix-caching`, `--max-model-len`, and SGLang state-cache sizing *(absorbs V1 Days 71–72)*.
- **Days 121–125 (Feb 5–9) `[P2/P1]`:** Run reproducible **GuideLLM** and `vllm bench serve` concurrency sweeps (`c = 1, 4, 16, 32, 64`) on `Qwen3 8B` / `Llama 3.1 8B` across short-chat and long-prompt RAG workloads; measure joint SLA goodput (max RPS holding `TTFT p99 < 500ms` AND `ITL p99 < 50ms`), queue wait vs. execution time, and saturation knees *(absorbs V1 Days 73–76)*.
- **Days 126–128 (Feb 10–12) `[P2/P1]`:** Build an honest **API-vs-Self-Hosting Break-Even Model** plotting effective `$/1M tokens` across 10%–100% GPU utilization (proving why 23% utilization loses to hosted APIs while >60% or high-volume batch wins) *(absorbs V1 Days 89–90)*.
- **Days 129–130 (Feb 13–14) `[P1]`:** Publish **Portfolio Project 3 (`llm-inference-benchmark-finops`)** with PNG Pareto charts (Throughput vs. TTFT p99; Utilization vs. `$/1M tokens`), pinned engine Docker tags, raw JSON logs, and a 1-command reproduction script. Cross-post an engineering write-up on **LinkedIn and Dev.to/Medium** to drive inbound Path B leads.

#### Weeks 19–20 (Days 131–144 | Feb 15–28) — Fault Injection, Runbooks & Paid Delivery `[P0/P2]`
- **Days 131–136 (Feb 15–20) `[P2]`:** Run controlled fault-injection drills on your vLLM/FastAPI gateway (CUDA OOM injection, worker crash & auto-restart, upstream network delay & client disconnect, disk/cache exhaustion) and write **3 crisp production post-mortems** + startup/liveness/readiness probes *(absorbs V1 Days 78–88)*.
- **Days 137–144 (Feb 21–28) `[P0]`:** Deliver active Path A client contracts; pitch existing clients and warm leads on **Ollama-to-vLLM migration** or **LiteLLM + Langfuse cost/latency audits** using your newly published Project 3 charts.

---

#### Month 3: March 2027 — Quantization Eval CI Gate, Rate Raise & Summer Internship Pipeline (Days 145–175)

*Directly absorbs Original V1 Track 1 Days 64–70 (Quantization & Pareto Quality Gates) + transforms Days 92–112 into a commercial-grade 4-repo application packet.*

#### Weeks 21–22 (Days 145–158 | Mar 1–14) — Quantization Accuracy & Automated Eval CI Gate on Free Kaggle Dual T4s `[P2/P1]`
- **Days 145–148 (Mar 1–4) `[P2]`:** Quantization mechanics & applied deployment on **Kaggle Free Dual T4 (30 hrs/wk, 32 GB VRAM, $0 compute)**: compare BF16/FP16 baseline vs. **AWQ INT4** and **GGUF Q4_K_M / Q8_0** (`llama.cpp` CLI + vLLM), verifying Hopper FP8 vs. Ampere INT4 hardware compatibility rules *(absorbs V1 Days 64–66)*.
- **Days 149–153 (Mar 5–9) `[P2/P1]`:** Build a **60-case golden evaluation suite** (structured JSON extraction, multi-step numerical reasoning, refusal/edge inputs) using deterministic Pydantic validators + calibrated LLM-as-judge (zero train/test leakage, repeated-run variance) and measure actual INT4 accuracy regression vs. VRAM/cost savings *(absorbs V1 Days 67–69)*.
- **Days 154–158 (Mar 10–14) `[P1]`:** Wire the evaluation harness into a **GitHub Actions CI PR gate** that automatically blocks a degraded 4-bit candidate while approving a compliant config; write a 2-page executive decision memo (`MIGRATION_REPORT.md`) and publish **Portfolio Project 4 (`quantization-eval-ci-gate`)**.

#### Weeks 23–24 (Days 159–175 | Mar 15–31) — Path B Rate Step-Up, Pakistan Tax Formalization & Summer 2027 Internship Applications `[P0/P2]`
- **Days 159–164 (Mar 15–20) `[P0]`:** Add Projects 3 & 4 plus client testimonials to Upwork, Contra, and LinkedIn. **Raise your floor rate to $25–$40/hr (or $800–$2,000 fixed audits)** for LiteLLM/Langfuse stacks, vLLM migrations, and eval harnesses.
- **Days 165–169 (Mar 21–25) `[P0]`:** Once recurring USD inflows are active: register **FBR NTN**, apply for **PSEB Freelancer Registration** (locking in the **0.25% Final Tax Regime** under Sec 154A through June 30, 2029), archive bank **PRCs** for every international credit, and verify Elevate Pay onboarding status.
- **Days 170–175 (Mar 26–31) `[P2]`:** Assemble your **4-Repository Engineering Packet** (Projects 1–4 + real client delivery metrics + 3 fault post-mortems) and submit tailored applications for **Summer 2027 Pakistani remote/hybrid internships & Junior MLOps / Model Deployment roles** (e.g., CyferSoft, Tether Islamabad/Remote, ImagineArt, Arbisoft, Devsinc, 10Pearls, plus global remote Junior MLOps / LLMOps contracts).

---

## 3H. Long-Term Transition Roadmap (Q2 2027 – 2029)

You will **never** abandon the commercial skills earned in Dec 2026 – Mar 2027. Instead, you reinvest a modest slice of freelance income ($20–$30/month for rented cloud GPUs) and stack deeper systems layers directly beneath your working production services:

| Horizon | Stage & Priority | Target Competencies (Preserving Every Required Domain) | Concrete Milestone & Commercial Leverage |
|---|---|---|---|
| **Q2 – Q3 2027** *(Apr – Sep 2027)* | **Layer 2: Competitive AI Infrastructure & MLOps `[P2]`** | • **Linux & OS Foundations:** cgroups, namespaces, virtual memory, process scheduling, I/O bottlenecks.<br>• **Networking:** VPC routing, reverse proxies, load balancing, gRPC/HTTP2, TLS.<br>• **AI Infrastructure & Orchestration:** Kubernetes + Helm + KServe + KEDA queue-depth autoscaling, Terraform/ArgoCD basics, 1 hyperscaler (Azure via Student Pack or AWS).<br>• **Model Serving & Local Runtimes:** Deep vLLM V1 + SGLang tuning, `llama.cpp` GGUF CPU/GPU layer offloading (`-ngl`), Prometheus/Grafana production alerting.<br>• **Open-Source Proof:** Submit first 2–3 merged PRs (docs, recipes, benchmark scripts, or bugfixes) to `vllm`, `sglang`, `guidellm`, or `litellm`. | Deliver $1,000–$5,000 Path B optimization/eval/gateway contracts **AND** land a Summer 2027 internship or Junior MLOps / Model Deployment Engineer role. |
| **Q4 2027 – Q2 2028** *(Oct 2027 – Jun 2028)* | **Layer 3: Core Systems, GPU Architecture & Inference Optimization `[P3]`** | • **Computer Architecture & C/C++ (Original Track 2 Modules 2A & 2B):** Cache hierarchy, SIMD, pointers/ownership, sanitizer-clean C, Modern C++ RAII/concurrency/CMake.<br>• **GPU Architecture & CUDA (Module 2C):** Streaming multiprocessors, warps, HBM bandwidth vs. tensor-core FLOPS, shared-memory tiled matmul, streams/events, CUDA error/race checks.<br>• **Triton & PyTorch Profiling (Module 2D):** Custom fused Triton kernels (LayerNorm/Softmax/pointwise fusion), `torch.compile`, PyTorch Profiler, **NVIDIA Nsight Systems & Nsight Compute** deep profiling.<br>• **Inference Optimization & Engine Internals (Module 2E):** TensorRT-LLM (PyTorch backend), speculative decoding, multi-LoRA serving, KV-cache quantization/eviction, reading and patching vLLM/llama.cpp execution paths. | Transition from MLOps/Deployment into **Applied AI Inference Engineer** roles and high-margin ($60–$120/hr) performance engineering consulting. |
| **H2 2028 – 2029+** | **Layer 4: Distributed Multi-GPU Inference & Systems Mastery `[P3]`** | • **Distributed Systems & Multi-GPU Serving (Module 2F):** Tensor Parallelism (TP), Pipeline Parallelism (PP), Expert Parallelism (EP), NCCL collectives, RDMA/InfiniBand awareness, **NVIDIA Dynamo** disaggregated prefill/decode & KV-aware routing.<br>• **Performance Engineering & Research Reproduction (Module 2G):** Reproducing serving/scheduling/quantization papers with rigorous controlled baselines and published profiling write-ups. | Full **AI Inference Engineer / AI Systems Engineer** readiness targeting global remote EMEA/US/international infrastructure teams. |

---

## 3I. Dual Progress Tracking & V1-to-V2 Change Log

Never measure commercial progress by how many hours you studied, and never measure engineering growth by how many proposals you sent. Track **Technical Readiness** and **Commercial Readiness** independently every week using the companion file [`FIRST_DOLLAR_PROGRESS_TRACKER.md`](file:///D:/AI%20Inference%20Engineering/Resources/FIRST_DOLLAR_PROGRESS_TRACKER.md).

### 9.1 Dual Scorecard Summary

| Track | What It Measures (Weekly 0–100 Score) | Pass Threshold (Ready to Pitch / Deliver) | Red-Flag Diagnostic Trigger |
|---|---|---|---|
| **Track A: Technical Readiness** | Can you deploy, secure, stress-test, debug, and hand over the service independently? (5 concrete benchmarks: FastAPI SSE+Auth, Docker Compose+LiteLLM+Langfuse, Chaos Failover 0% drops, GPU vLLM swap, 30-min crash/OOM triage). | **>= 80 / 100** by **Dec 19 (Day 73)** | Score < 70 on Dec 19 → Pause outreach for 24h max, fix the exact broken component, do **not** pitch broken tech. |
| **Track B: Commercial Readiness** | Are you converting skill into legitimate paid work? (Live Repo + Loom + Profiles + Verified Pakistan Payment Rail + Personalized Pitches Sent + Reply Rate + Stage 6–8 Conversions). | **>= 75 / 100** by **Dec 25 (Day 79)**; **Stage 8 (>= $1 Received)** target by **Jan 1, 2027** | >15 pitches with <10% reply rate → Rewrite opening 2 lines & Loom thumbnail immediately. Replies with 0 closes → Offer smaller $50–$100 fixed 48-hr wedge milestone. |

### 9.2 Original Curriculum (V1) → Commercialization Curriculum (V2) Change Log

| Original V1 Element | V2 Action | Exact Placement & Rationale |
|---|---|---|
| **Days 1–60 (Weeks 1–9 partial)** | **PRESERVE 100%** | Retained as completed foundation; FastAPI (Days 50–56), Docker (Days 10–13), vLLM (Days 29–35), and Prometheus (Days 57–60) directly power your Primary Service. |
| **Standalone `PYTHON_MASTERY_CURRICULUM.md` (224 days)** | **RETIRE / REPLACE** | Replaced with Just-in-Time Systems Python inside FastAPI, `httpx`, Pydantic, LiteLLM, Modal/RunPod SDKs, and `pytest`. |
| **Days 61–63 (Grafana/PromQL & slow-request logs)** | **MOVE SLIGHTLY LATER** | Moved to **Days 97–98 (Jan 12–13)** as an upgrade to your live commercial gateway, freeing Dec 7–12 for Ollama/LiteLLM/Langfuse/Nginx. |
| **Days 64–70 (Quantization & Pareto quality gates)** | **MOVE TO MARCH (P2)** | Executed on **Days 145–158 (Mar 1–14)** on free Kaggle Dual T4s as **Portfolio Project 4** with GitHub Actions CI. |
| **Days 71–91 (Batching, backpressure, fault injection, capacity/cost)** | **MOVE TO FEBRUARY (P2)** | Executed on **Days 117–136 (Feb 1–20)** alongside SGLang & GuideLLM as **Portfolio Project 3** to drive Path B consulting authority. |
| **Days 92–112 (Isolated Academic Capstone)** | **REPLACE WITH 4 COMMERCIAL REPOS** | Replaced by 4 revenue-aligned production repositories (Projects 1–4) + real freelance delivery evidence + Summer 2027 internship packet. |
| **Track 2 (Modules 2A–2G: C, C++, CUDA, Triton, Engine Internals, Distributed, Papers)** | **PRESERVE & DEFER (P3)** | Preserved intact for **Q4 2027 – 2029** after commercial cashflow and Layer 2 MLOps/Kubernetes foundations are secured. |
| **NEW Commercial Modules (Ollama, LiteLLM, Langfuse, Nginx Auth, Modal/RunPod Serverless, Sales/Pakistan Rails)** | **INJECT AT P0 (DAYS 61–116)** | Added directly from late-2026 market evidence to unlock legitimate earnings starting Dec 2026 – Jan 2027. |

---

## 4. Track 1 Topic Boundary Cards

### Topic: Python for inference systems
- Career purpose: Path A tooling, clients, service configuration, benchmarks, and automation are commonly Python-first.
- Required depth: Level 3 (Implementation).
- Must learn: functions and modules, typing, dataclasses, exceptions, virtual environments, `pyproject.toml`, packaging, JSON, logging, `asyncio`, async HTTP, cancellation, timeouts, and tests.
- Must demonstrate: A typed package with an async streaming client, CLI, tests, and reproducible installation.
- Do not learn yet: C extensions, metaclasses, framework internals, advanced event-loop implementation, and Python performance archaeology.
- STOP WHEN: A clean environment installs the package, tests pass, a timeout cancels correctly, and a streamed request is recorded with request ID and timings.
- Expected time: 28 beginner hours including debugging.
- Next step: Linux operations and containerized serving.

### Topic: Linux operations and troubleshooting
- Career purpose: Servers, GPU jobs, logs, processes, memory, and signals are inspected from Linux shells.
- Required depth: Level 2 (Working knowledge).
- Must learn: shell pipelines, environment variables, permissions, exit codes, `ps`, `top`, `/proc/<pid>/status`, `/proc/<pid>/smaps_rollup`, file descriptors, signals, `grep`, `ss`, `df`, and `du`.
- Must demonstrate: A troubleshooting notebook identifying CPU, RSS, open files, sockets, and shutdown state for a running server.
- Do not learn yet: kernel development, eBPF internals, NUMA tuning, filesystem implementation, and scheduler source code.
- STOP WHEN: The learner can explain a server's process, memory, file, socket, and signal state and safely stop it.
- Expected time: 20 beginner hours.
- Next step: Docker and GPU runtime reproducibility.

### Topic: Docker and NVIDIA GPU environments
- Career purpose: Reproducible environments prevent dependency and driver/runtime drift in serving teams.
- Required depth: Level 2 (Working knowledge).
- Must learn: image layers, Dockerfile, volumes, ports, environment variables, health checks, model caching, GPU visibility, NVIDIA Container Toolkit, and `nvidia-ctk runtime configure`.
- Must demonstrate: A pinned image that runs `nvidia-smi` and vLLM with a documented host prerequisite and model cache.
- Do not learn yet: Kubernetes operators, image-build internals, cluster scheduling, and multi-node networking.
- STOP WHEN: The image rebuilds from an empty cache, the GPU is visible, the service starts, and a second shell reproduces the request.
- Expected time: 24 beginner hours.
- Next step: transformer mechanics and a serving baseline.

### Topic: Transformer inference mechanics
- Career purpose: Shape and attention mistakes become production latency, quality, and memory incidents.
- Required depth: Level 3 (Implementation).
- Must learn: token IDs, embeddings, tensor ranks/shapes, Q/K/V, head dimensions, causal masking, residuals, normalization, logits, softmax, greedy/top-k sampling, and dtype effects.
- Must demonstrate: Shape-annotated attention code and a reference output test against PyTorch.
- Do not learn yet: training optimization, every positional encoding, novel architectures, or full model-family surveys.
- STOP WHEN: The implementation passes shape, causal-mask, dtype, and numerical-tolerance tests and the learner can trace one token.
- Expected time: 32 beginner hours.
- Next step: prefill, decode, and KV cache.

### Topic: Prefill, decode, and KV cache
- Career purpose: These phases determine TTFT, ITL, memory capacity, and concurrency for LLM serving.
- Required depth: Level 3 (Implementation).
- Must learn: prompt prefill, autoregressive decode, token loop, KV layout, cache reuse, per-token memory growth, fragmentation, context limits, and the formula `layers * 2 * KV_heads * head_dim * bytes_per_element * tokens`.
- Must demonstrate: Cached generation matching uncached generation, a KV-capacity calculator, and TTFT/ITL measurements.
- Do not learn yet: FlashAttention internals, novel positional encodings, disaggregated prefill, and research scheduling policies.
- STOP WHEN: Calculator and experiment agree within a stated tolerance, and the learner can explain why prefill and decode have different bottlenecks.
- Expected time: 32 beginner hours.
- Next step: vLLM configuration and benchmarking.

### Topic: Established inference engines
- Career purpose: Path A engineers deploy and tune existing engines more often than they implement one.
- Required depth: Level 2 (Working knowledge) for vLLM; Level 1 (Awareness) for Triton and SGLang.
- Must learn: vLLM OpenAI-compatible server, model and dtype settings, batching limits, streaming, metrics, engine logs, Triton inference-server concepts, and SGLang's comparative role.
- Must demonstrate: A vLLM configuration matrix with correctness, memory, latency, and throughput results plus a short alternative-engine comparison.
- Do not learn yet: modifying scheduler source, custom backends, compiler codegen, and exhaustive API memorization.
- STOP WHEN: The learner can select and justify settings for a stated SLO and diagnose one startup or unsupported-model failure.
- Expected time: 28 beginner hours.
- Next step: benchmark design and performance diagnosis.

### Topic: Benchmarking and roofline reasoning
- Career purpose: Hiring and production decisions require defensible measurements rather than a single tokens/sec number.
- Required depth: Level 4 (Systems tuning).
- Must learn: warm-up, steady state, controlled variables, TTFT, ITL, p50/p95/p99, throughput, concurrency, utilization, failure rate, arithmetic intensity, bandwidth ceilings, and queue time.
- Must demonstrate: Reproducible harness and report separating request, queue, prefill, decode, and end-to-end metrics where possible.
- Do not learn yet: formal performance-model proofs, every profiler, and fleet-wide econometric modeling.
- STOP WHEN: Five repeated runs produce interpretable distributions and one bottleneck hypothesis is supported or rejected by a changed condition.
- Expected time: 32 beginner hours.
- Next step: profiling and one measured tuning change.

### Topic: Introductory GPU profiling
- Career purpose: GPU services fail or slow down through launch stalls, copies, synchronization, or underused kernels.
- Required depth: Level 2 (Working knowledge).
- Must learn: host/device memory, CPU launch stalls, host-device copies, synchronization, Nsight Systems CLI capture, timeline lanes, and correlation with request metrics.
- Must demonstrate: An `nsys profile` trace of the capstone or a representative CUDA/PyTorch workload with one annotated interval.
- Do not learn yet: SASS, occupancy micro-optimization, custom fused kernels, compiler internals, and Nsight Compute mastery.
- STOP WHEN: The learner can classify one CPU, transfer, synchronization, or GPU execution bottleneck and measure a bounded change.
- Expected time: 20 beginner hours.
- Next step: production HTTP lifecycle and observability.

### Topic: Production HTTP serving
- Career purpose: Real services need predictable behavior around streaming, overload, health, and shutdown.
- Required depth: Level 3 (Implementation).
- Must learn: request schema, streaming responses, readiness versus liveness, deadlines, cancellation, bounded queues, backpressure, draining, structured errors, and safe shutdown.
- Must demonstrate: Service and tests for valid/malformed requests, slow clients, timeout, cancellation, unavailable model, readiness transition, and drain.
- Do not learn yet: service mesh internals, global routing control planes, and hyperscale rollout systems.
- STOP WHEN: Failure tests are deterministic, in-flight work drains, and a second process can operate the service from the runbook.
- Expected time: 28 beginner hours.
- Next step: Prometheus observability and failure injection.

### Topic: Prometheus observability
- Career purpose: Metrics make latency, queueing, utilization, and reliability visible to operators.
- Required depth: Level 2 (Working knowledge).
- Must learn: counters, gauges, histograms, labels, cardinality, scrape endpoint, request/token metrics, queue depth, error rate, and alertable thresholds.
- Must demonstrate: `/metrics`, queries or dashboard panels, and a slow-request investigation using correlated logs.
- Do not learn yet: Prometheus storage internals, complex recording-rule architecture, and distributed tracing implementation.
- STOP WHEN: Every reported metric has a definition, unit, label policy, and one demonstrated operational use.
- Expected time: 16 beginner hours.
- Next step: quantization and service reliability.

### Topic: Quantized deployment and quality tradeoffs
- Career purpose: AWQ, GPTQ, and FP8 can change memory capacity and speed while affecting output quality.
- Required depth: Level 2 (Working knowledge).
- Must learn: FP16/BF16/FP8/INT8/INT4, weight-only quantization, scales, calibration, supported kernels, memory footprint, throughput, and a small fixed quality set.
- Must demonstrate: One supported quantized model deployment and a Pareto report of quality, peak memory, TTFT, ITL, throughput, and failures.
- Do not learn yet: inventing quantizers, training-aware quantization research, and hardware-specific code generation.
- STOP WHEN: The choice is justified for a stated workload and quality regression is measured rather than assumed.
- Expected time: 24 beginner hours.
- Next step: concurrency tuning and capstone.

### Topic: Failure injection and operational diagnosis
- Career purpose: Reliability evidence distinguishes a deployable engineer from a local-demo author.
- Required depth: Level 3 (Implementation).
- Must learn: failure hypotheses, controlled injection, OOM-like admission failure, process restart, slow backend/client, timeout, cache/disk fault, recovery, impact, root cause, and prevention.
- Must demonstrate: Three repeatable fault scenarios and post-mortems with timeline, evidence, mitigation, and follow-up test.
- Do not learn yet: chaos-platform internals, global disaster recovery, and formal incident-command training.
- STOP WHEN: Each fault has a bounded blast radius, a measurable recovery result, and a runbook action.
- Expected time: 20 beginner hours.
- Next step: capstone defense and Path A applications.

### Topic: Concurrency, batching, and admission
- Career purpose: Queueing and continuous batching determine whether a service meets tail-latency targets under mixed workloads.
- Required depth: Level 3 (Implementation).
- Must learn: concurrency, queue time, service time, continuous batching, token budgets, max sequences/tokens, bounded admission, backpressure, cancellation, fairness, and overload behavior.
- Must demonstrate: A workload matrix for short and long requests showing queue depth, p95, throughput, and rejection behavior across at least three configurations.
- Do not learn yet: scheduler source modification, optimal scheduling proofs, disaggregated prefill/decode, and fleet-wide admission control.
- STOP WHEN: One configuration meets a stated p95 target at a stated load and the learner can explain the throughput/latency tradeoff.
- Expected time: 24 beginner hours.
- Next step: quantization, reliability, and capstone capacity planning.

### Topic: End-to-end inference-serving capstone
- Career purpose: Path A interviews and real work require evidence that the learner can integrate model, runtime, service, measurement, and operations.
- Required depth: Level 4 (Systems tuning).
- Must learn: API contract, reproducible deployment, benchmark matrix, quality gate, quantization choice, observability, failure recovery, capacity, cost, documentation, and technical defense.
- Must demonstrate: A runnable vLLM service with streaming, readiness, Prometheus metrics, quantized comparison, Nsight trace, benchmark report, three post-mortems, runbook, and architecture explanation.
- Do not learn yet: multi-node orchestration, custom engine kernels, novel scheduling, and research claims.
- STOP WHEN: A clean rebuild reproduces the documented results, all acceptance thresholds are met or explained, and another engineer can operate the service from the runbook.
- Expected time: 64 beginner hours including debugging and writing.
- Next step: Path A applications or the relevant Track 2 specialization.

## 5. Track 2: Advanced Systems and GPU Specialization

These modules are optional and sequenced. A stopping condition means the learner has enough evidence to choose the next module or pause for work experience.

### Module 2A: Systems foundations in C and manual memory management
- Prerequisites: Track 1 Python, Linux, and basic debugging; no need to complete the whole module before Path A applications.
- Intended depth: Level 3 implementation, then Level 4 only where a measured inference component needs it.
- Practical exercises: pointers and ownership; dynamic vector; bounded queue; allocator experiment; sanitizer, debugger, and compiler-warning lab; `/proc` memory observation.
- STOP WHEN: A tested C library is sanitizer-clean, has documented ownership and invalidation rules, and a report connects one layout or allocation choice to a measurement.
- Defer: compiler construction, lock-free reclamation, custom allocators for production, kernel work, and obscure language rules.

### Module 2B: Modern C++ systems programming
- Prerequisites: 2A or equivalent C memory literacy, Track 1 concurrency concepts, and CMake basics.
- Intended depth: Level 3 implementation for RAII and concurrency; Level 4 for allocation or contention only when measured.
- Practical exercises: RAII wrapper; move/copy comparison; STL request metadata; CMake library; worker pool with cancellation; sanitizer and benchmark review.
- STOP WHEN: The learner can read and safely modify a production-style component, explain ownership, and defend one measured C++ design tradeoff.
- Defer: template metaprogramming, ABI archaeology, custom standard libraries, and advanced allocators.

### Module 2C: GPU architecture and CUDA kernel authoring
- Prerequisites: Track 1 profiling, C/C++ basics, linear algebra, and a CUDA-capable GPU.
- Intended depth: Level 3 kernels; Level 4 for one end-to-end optimization.
- Practical exercises: vector add; reduction; shared-memory tiled matrix multiply; streams and events; transfer overlap; error checking; Nsight Systems and a focused Nsight Compute session.
- STOP WHEN: Kernels match a reference, pass error/race checks, and one optimization has a before/after result that survives repeated runs.
- Defer: SASS, compiler/code generation, novel fused kernels, and architecture research.

### Module 2D: Triton language and operator fusion
- Prerequisites: 2C basic GPU execution and Track 1 transformer shapes/profiling.
- Intended depth: Level 3 for one bounded operator and Level 4 for fusion analysis.
- Practical exercises: vector add; tiled matmul; layer normalization or softmax; fuse two compatible pointwise operations; compare PyTorch, Triton, and end-to-end service behavior.
- STOP WHEN: A Triton kernel is correct across tested shapes and improves a measured target without hiding a regression elsewhere.
- Defer: compiler internals, autotuner design, and broad kernel libraries.

### Module 2E: Inference engine internals
- Prerequisites: Track 1 vLLM operation, KV cache, batching, profiling, and Python/C++ reading skills.
- Intended depth: Level 4 source comprehension; Level 3 modification of one bounded path.
- Practical exercises: trace one request through API, scheduler, KV allocation, worker, and sampler; write a source map; add a diagnostic counter or bounded scheduling change; regression benchmark.
- STOP WHEN: The change has tests, a measured effect, an explanation of memory/scheduling consequences, and no unexplained correctness regression.
- Defer: rewriting an engine, every backend, and research-grade scheduler changes.

### Module 2F: Distributed multi-GPU inference
- Prerequisites: Track 1 capacity and profiling, 2C, networking basics, and access to two or more GPUs; NCCL-capable hardware is strongly preferred.
- Intended depth: Level 2 awareness for pipeline/context parallelism; Level 3 for tensor parallelism and NCCL observation.
- Practical exercises: topology inventory; tensor-parallel deployment; NCCL collective timing; pipeline bubble calculation; failure and restart test; single versus multi-GPU capacity report.
- STOP WHEN: The learner can choose a parallelism strategy from model size, memory, interconnect, and latency evidence and reproduce one multi-GPU result.
- Defer: RDMA tuning, disaggregation, expert parallelism, and fleet orchestration.

### Module 2G: Systems research paper reproduction
- Prerequisites: completed Track 1 capstone, one relevant module above, statistics, and ability to obtain the paper's workload or a justified substitute.
- Intended depth: Level 4 reproduction, not novel research.
- Practical exercises: select one serving, caching, scheduling, quantization, or kernel paper; extract claims; implement or configure the minimum method; reproduce a baseline; report deviations and confidence.
- STOP WHEN: The artifact, environment, workload, baseline, result table, deviations, and limitations are published in a reproducible report.
- Defer: claiming novelty, reproducing every experiment, and treating unavailable hardware as a reason to block progress.

## 6. Curriculum Change Log

Every major subject or module from the prior 36-week curriculum receives an explicit action. `KEEP` means retained at the new boundary; `MOVE EARLIER` and `MOVE LATER` describe sequencing; `DEFER` means Track 2.

| Prior subject/module | Action | Rationale |
|---|---|---|
| Python, async I/O, typing, packaging | MOVE EARLIER / KEEP | Required for the first usable client, benchmark, and service; now Weeks 1-2. |
| Linux shell, processes, `/proc`, `ps`, `top`, signals | MOVE EARLIER / KEEP | Directly supports deployment troubleshooting; now Weeks 1-2. |
| Docker and NVIDIA runtime | MOVE EARLIER | Reproducibility is needed before engine comparison; now Week 2 with `nvidia-ctk`. |
| C pointers, ownership, dynamic arrays, queues | REDUCE | Preserve systems literacy as bounded labs; deep C moves to 2A. |
| C subject project and custom async executor | REPLACE | Replace the long C project with Python service lifecycle and benchmark artifacts; C executor remains a 2A exercise. |
| Modern C++ | DEFER | Valuable for runtime work, but not a prerequisite for Path A vLLM operation; move to 2B. |
| OS internals, filesystem implementation, memory reclamation | REDUCE / DEFER | Keep process, memory, I/O, and failure diagnosis; defer internals and reclamation rabbit holes. |
| Custom C socket framing | REPLACE | Use a typed HTTP service, streaming, timeouts, and health checks for the actual career target. |
| TCP/RPC and distributed systems | REDUCE / MOVE LATER | Keep HTTP, deadlines, retries, queues, and backpressure; defer RDMA, consensus, and fleet control planes. |
| Linear algebra and ML | KEEP / MOVE EARLIER | Keep inference math and model literacy; begin in Week 3 alongside the first service. |
| Transformer execution | KEEP | Require shapes, attention, sampling, and a reference test. |
| Prefill/decode and KV cache | MOVE EARLIER / KEEP | Central to serving capacity; now Weeks 3-4 rather than Month 4. |
| GPU architecture and CUDA | REDUCE / DEFER | Track 1 gets profiling awareness and one trace; kernel authoring moves to 2C. |
| Triton | DEFER / OPTIONAL | Comparative awareness in Track 1; hands-on fusion is 2D. |
| Inference engines | KEEP / NARROW | vLLM is the single mastery engine; Triton and SGLang are comparative alternatives. |
| ONNX, TensorRT, edge deployment | OPTIONAL | Retain as job-dependent material from Roadmap 4, outside the default Path A gate. |
| Batching, scheduling, paged KV | KEEP | Configure and measure established behavior; source modifications move to 2E. |
| Quantization | KEEP | Require one supported AWQ/GPTQ/FP8 path and quality/performance evidence. |
| Profiling and roofline | KEEP / MOVE EARLIER | Benchmarking begins Week 6 and Nsight Systems is introduced Week 7. |
| Production serving, observability, reliability | KEEP / MOVE EARLIER | Expanded to Weeks 8-13 with Prometheus, draining, and fault injection. |
| Multi-GPU inference | DEFER | Useful after the first job or with suitable hardware; becomes 2F. |
| Engine source reading/modification | DEFER | Not required before applying; becomes 2E with regression control. |
| Research reproduction | DEFER | Valuable advanced evidence, not minimum competency; becomes 2G. |
| 36-week day-by-day plan | REDUCE / REPLACE | Replace prerequisite-heavy 252-day sequence with 96 focused build days and six gates. |
| Capstone and job preparation | KEEP / MOVE EARLIER | Capstone design begins Week 14 and the application gate is Week 16. |

## 7. Core Resource Map

Each Track 1 lesson has an exact title, canonical chapter or official subsection, a bounded study scope, and a practical follow-up. A roadmap is never a sufficient core assignment by itself.

| Lesson | Exact resource and section | Study / skip | Activity |
|---|---|---|---|
| Python async | Python docs, **Coroutines and Tasks**, https://docs.python.org/3/library/asyncio-task.html | Study tasks, cancellation, and timeouts; skip event-loop implementation. | Build the cancellable streaming client. |
| Python packaging | Python Packaging User Guide, **Writing your pyproject.toml**, https://packaging.python.org/en/latest/guides/writing-pyproject-toml/ | Study metadata, dependencies, and console scripts; skip publishing. | Install from a clean virtual environment. |
| Linux process state | Linux man-pages, **proc_pid_status(5)**, https://man7.org/linux/man-pages/man5/proc_pid_status.5.html and **ps(1)**, https://man7.org/linux/man-pages/man1/ps.1.html | Study RSS, threads, signals, and process selection; skip kernel source. | Capture a running server report. |
| Docker | Docker Docs, **Dockerfile reference**, https://docs.docker.com/reference/dockerfile/ | Study `FROM`, `RUN`, `COPY`, `ENV`, ports, and health checks; skip BuildKit internals. | Build the pinned serving image. |
| NVIDIA runtime | NVIDIA Container Toolkit, **Installing the NVIDIA Container Toolkit**, https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html | Study runtime configuration and `nvidia-ctk`; skip Kubernetes integration. | Run `nvidia-smi` and vLLM in the container. |
| Tensor basics | PyTorch Tutorials, **Tensors**, https://pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html | Study shape, dtype, device, indexing, and broadcasting; skip training loops. | Produce a shape-annotated trace. |
| Attention | PyTorch docs, **scaled_dot_product_attention**, https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html | Study Q/K/V, scale, causal mask, and output shape; skip backend kernels. | Match a reference attention result. |
| Transformer model | Hugging Face Transformers docs, **Model outputs**, https://huggingface.co/docs/transformers/main/en/main_classes/output | Study logits, hidden states, cache concepts, and model inputs; skip fine-tuning. | Trace one model request. |
| vLLM | vLLM docs, **OpenAI-Compatible Server**, https://docs.vllm.ai/en/latest/serving/openai_compatible_server.html | Study launch options, dtype, limits, streaming, and API; skip source modifications. | Deploy and configure vLLM. |
| vLLM metrics | vLLM docs, **Production Metrics**, https://docs.vllm.ai/en/latest/serving/metrics.html | Study request, token, queue, and cache metrics; skip collector internals. | Correlate metrics with a benchmark. |
| Triton comparison | NVIDIA Triton Inference Server, **User Guide**, https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/ | Study server/model-repository concepts and metrics; skip custom backends. | Write a vLLM comparison. |
| SGLang comparison | SGLang docs, **Quick Start**, https://docs.sglang.ai/start/quickstart.html | Study deployment shape and intended use; skip internals. | Record an awareness comparison. |
| Benchmark metrics | vLLM docs, **Benchmarking**, https://docs.vllm.ai/en/latest/performance/benchmarking.html | Study workload controls, warm-up, and reported metrics. | Extend the harness and publish JSON. |
| Roofline | NVIDIA, **CUDA C Best Practices Guide: Performance Metrics**, https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/ | Study bandwidth, arithmetic intensity, and measurement caveats; skip architecture tuning. | Create one bottleneck hypothesis. |
| Nsight Systems | NVIDIA, **Nsight Systems User Guide: Command Line Options**, https://docs.nvidia.com/nsight-systems/UserGuide/index.html | Study CLI capture and timeline tracks; skip deep kernel analysis. | Capture and annotate a serving trace. |
| Quantization | vLLM docs, **Quantization**, https://docs.vllm.ai/en/latest/features/quantization/ | Study supported AWQ/GPTQ/FP8 modes and limitations. | Deploy one quantized model and test quality. |
| Prometheus | Prometheus docs, **Metric types**, https://prometheus.io/docs/concepts/metric_types/ and **Instrumentation**, https://prometheus.io/docs/practices/instrumentation/ | Study counters, gauges, histograms, labels, and cardinality; skip TSDB internals. | Add `/metrics` and queries. |
| HTTP service | FastAPI docs, **Concurrency and async / await**, https://fastapi.tiangolo.com/async/ | Study async endpoints, streaming, exceptions, and dependencies; skip framework internals. | Implement readiness, timeout, drain, and streaming tests. |
| Systems context | Bryant and O'Hallaron, *Computer Systems: A Programmer's Perspective*, 3rd ed., Chapters 2, 3, 8, and 12 | Study representation, machine execution, exceptional control flow, and concurrency; skip allocator and shell projects in Track 1. | Explain one observed memory or scheduling result. |
| CUDA context | Cheng, Grossman, and McKercher, *Professional CUDA C Programming*, Chapters 1-4 | Study execution model, memory, and basic performance; skip advanced optimization in Track 1. | Use the concepts to interpret an Nsight trace. |

## 8. Assessments, Evidence, and Application Gate

Every weekly gate requires a repository artifact, a measurement, a failure or edge-case test, and a five-minute explanation without notes. A smaller model or CPU fallback is acceptable when GPU hardware is unavailable if the limitation and expected GPU difference are documented. Do not report GPU performance from a CPU run.

The Week 16 application packet contains the repository, pinned setup, tests, architecture diagram, request lifecycle explanation, benchmark table, vLLM rationale, alternative-engine comparison, quantization Pareto decision, Nsight trace, Prometheus metrics, runbook, three fault-injection post-mortems, capacity/cost estimate, and a two-page technical summary.

### Final competency checklist

- [ ] I can install and run the typed client from a clean environment.
- [ ] I can inspect a service with `/proc`, `ps`, `top`, logs, and signals.
- [ ] I can rebuild and run the GPU container with `nvidia-ctk`.
- [ ] I can explain transformer shapes, prefill, decode, and KV memory.
- [ ] I can deploy and tune vLLM and compare alternatives.
- [ ] I can produce reproducible latency, throughput, utilization, and failure measurements.
- [ ] I can use an introductory Nsight Systems CLI trace to test a bottleneck hypothesis.
- [ ] I can deploy and evaluate a supported quantized model.
- [ ] I can operate streaming HTTP with health, timeout, drain, and metrics behavior.
- [ ] I can inject failures, recover, and write a useful post-mortem.
- [ ] I can defend the capstone's technical and operational tradeoffs.

### Honest readiness conclusion

Passing Track 1 demonstrates credible entry-level Path A competence; it does not claim mastery of CUDA kernels, engine internals, multi-node inference, or research. Those capabilities are deliberately staged in Track 2. Apply after the final gate, use interviews and real work to select a specialization, and return to the relevant advanced module with a concrete performance or reliability question.

---

### 9. Interactive First-Dollar Progress Tracker (Dec 7, 2026 – Mar 31, 2027)

> [!IMPORTANT]
> **Golden Measurement Rule:** Measure **Technical Readiness** and **Commercial Readiness** separately. Never count hours studied, GitHub stars, unpaid favors, or sent proposals as earned dollars. **Only Stage 8 (legitimate payment actually received >= $1) counts as achieving your first dollar.**

---

### 1. The 8-Stage First-Dollar Funnel (Live Status)

| Stage | Milestone | Counts as Earnings? | Target Date | Status (`[ ]` / `[x]`) | Concrete Proof / Link / Receipt ID |
|---|---|---|---|---|---|
| **Stage 1** | **Skill Acquired** (Phase 1 Gate: Ollama + LiteLLM + Redis + Langfuse + Nginx + vLLM swap) | No | Dec 12, 2026 | `[ ]` | |
| **Stage 2** | **Project Built** (`private-llm-gateway-kit` green `make test` & `make chaos`) | No | Dec 17, 2026 | `[ ]` | |
| **Stage 3** | **Portfolio Published** (Public GitHub + 2.5-min Loom + Contra + Upwork live) | No | Dec 23, 2026 | `[ ]` | |
| **Stage 4** | **Proposals / Pitches Sent** (>= 20–30 tailored, non-spam diagnostic pitches) | No | Dec 24–30, 2026 | `[ ]` | Count: `0 / 25` |
| **Stage 5** | **Client Response Received** (Real two-way technical/pricing conversation) | No | Dec 26–30, 2026 | `[ ]` | Replies: `0` |
| **Stage 6** | **Paid Agreement Secured** (Written Micro-SOW + funded escrow or deposit) | No (Pending) | Dec 28–30, 2026 | `[ ]` | Amount: `$0` |
| **Stage 7** | **Paid Work Delivered** (Client approves working solution & handover Loom) | No (Unsettled) | Dec 29–31, 2026 | `[ ]` | Approved: `No` |
| **Stage 8** | **Payment Received (>= USD 1)** (Cleared in PK Bank / Raast / Wise-to-IBAN / Upwork Payout) | **YES — GOAL MET** | **Target: Jan 1, 2027** *(Fallback: Jan 15–31)* | `[ ]` | Cleared USD/PKR: `$0` |

---

### 2. Track A: Technical Readiness Scorecard (0–100 Points)

Score each item honestly (`0` = cannot do, `10` = partial/needs hand-holding, `20` = can build & debug independently from scratch/docs). **Minimum to accept paid work: 80 / 100.**

| # | Competency Benchmark (Verified Independently) | Target By | Score (`0–20`) | Verification Evidence |
|---|---|---|---|---|
| 1 | **Async FastAPI Gateway:** SSE token streaming, client cancel cleanup, Bearer auth (`401`), Pydantic `/v1/extract`, `/healthz`, `/readyz`, `/metrics`. | Dec 14 (Day 68) | `/ 20` | |
| 2 | **Docker Compose + Middleware Stack:** Pinned tags, non-root Dockerfile, Ollama + LiteLLM failover (Groq/Gemini) + Redis prompt cache + daily spend cap + Langfuse tracing. | Dec 16 (Day 70) | `/ 20` | |
| 3 | **Security & Nginx Hardening:** Zero exposed internal ports (`11434`/`4000`/`6379`), Nginx `proxy_buffering off` + rate limiting, clean `.env.example`, zero leaked secrets. | Dec 15 (Day 69) | `/ 20` | |
| 4 | **Automated Verification & GPU Swap:** Green `make test` + `make chaos` (0% dropped requests on container kill) + verified GPU vLLM swap log (Colab Pro / Vast.ai). | Dec 17 (Day 71) | `/ 20` | |
| 5 | **30-Minute Triage Speed:** Independently diagnose & fix a broken container boot, port conflict, timeout, or CUDA/VRAM OOM using logs + `nvidia-smi` inside 30 minutes. | Dec 19 (Day 73) | `/ 20` | |
| | **TOTAL TECHNICAL READINESS** | **Pass >= 80** | **`/ 100`** | |

---

### 3. Track B: Commercial Readiness Scorecard (0–100 Points)

Score each item strictly on published, live assets and real buyer actions. **Minimum before Dec 26 Blitz: 75 / 100.**

| # | Commercial Readiness Asset / Execution Gate | Target By | Score (`0–20`) | Live URL / Proof |
|---|---|---|---|---|
| 1 | **Client-Ready Showcase:** Public `private-llm-gateway-kit` + executive README + `FAILURE_MODES.md` + `CLIENT_RUNBOOK.md` + **2.5-min Loom walkthrough**. | Dec 19 (Day 73) | `/ 20` | |
| 2 | **Productized Offers & SOW:** Clear Tier 1 ($50–$200 48-hr fix) & Tier 2 ($250–$600 starter build) offer sheet, 6-question intake, 1-page Micro-SOW, honest exclusion scripts. | Dec 21 (Day 75) | `/ 20` | |
| 3 | **Verified Pakistan Payment & Card Rails:** CNIC-matched 24-char PK IBAN (Wise-to-IBAN & Upwork Direct-to-Bank ready) + local Raast + NayaPay Visa verified + Elevate Pay initiated. | Dec 22 (Day 76) | `/ 20` | |
| 4 | **Live Storefronts:** Commission-free Contra profile + focused Upwork profile (W-8BEN done, zero fake claims) + updated LinkedIn with pinned Loom demo. | Dec 23 (Day 77) | `/ 20` | |
| 5 | **Active Outreach Execution:** Clean-room handover dry-run <45m + >= 20 personalized non-spam pitches/community fixes logged with <= $20 Connects spent. | Dec 28 (Day 82) | `/ 20` | |
| | **TOTAL COMMERCIAL READINESS** | **Pass >= 75** | **`/ 100`** | |

---

### 4. Budget & Spend Guardrail Tracker (Dec 2026 – Jan 2027)

Keep out-of-pocket costs tiny and strictly tracked. **Hard rule: Terminate every rented GPU immediately after capturing logs.**

| Item | Monthly Cap | Actual Spent | Notes / Safeguard |
|---|---|---|---|
| **Vast.ai GPU Testing** (vLLM swap + Feb benchmarks) | $5.00 | `$0.00` | Always destroy instance immediately; never leave idle |
| **Modal Starter** (Serverless vLLM) | $0.50 verify + $0 overage | `$0.00` | Lock **$30.00 hard monthly cap** immediately upon card verify |
| **RunPod Serverless** (Jan Backup Service) | $10.00 deposit (~$2–$3 used) | `$0.00` | Verify `0` active idle workers after every test |
| **Upwork Connects** (Dec 26–31 Sprint) | $15.00 – $20.00 max | `$0.00` | Never boost bids; enforce 4-filter sniper gate strictly |
| **Groq / Gemini / Kaggle / GitHub Student Pack** | $0.00 | `$0.00` | Free tiers only |

---

### 5. Daily Execution Checklist: December 7–31 Sprint (Days 61–85)

#### Phase 1: Skill Acquisition (Dec 7–12)
- [ ] **Day 61 (Mon, Dec 7):** Free/micro accounts submitted + Dockerized Ollama & Open WebUI working locally + Python streaming test passes.
- [ ] **Day 62 (Tue, Dec 8):** LiteLLM Proxy live with Ollama → Groq → Gemini automatic failover (0% dropped requests on container stop).
- [ ] **Day 63 (Wed, Dec 9):** Redis prompt caching (>80% cached TTFT drop) + hard rate/spend cap blocking cleanly.
- [ ] **Day 64 (Thu, Dec 10):** Langfuse tracing live (all 10 test requests logged with tokens, latency, fallback & error state).
- [ ] **Day 65 (Fri, Dec 11):** Nginx reverse proxy + Bearer auth (`401`) + rate limit (`429`) + internal ports locked + non-root Dockerfile.
- [ ] **Day 66 (Sat, Dec 12) — PHASE 1 GATE:** Day 50–60 FastAPI wrapper integrated + 20-min GPU vLLM drop-in validation logged (Colab Pro / Vast.ai) + GPU terminated.

#### Phase 2: Build Demonstrable Proof (Dec 13–19)
- [ ] **Day 67 (Sun, Dec 13):** `private-llm-gateway-kit` initialized with `Makefile`, `.env.example`, pinned Compose profiles, `ARCHITECTURE.md`.
- [ ] **Day 68 (Mon, Dec 14):** FastAPI `/v1/chat/completions` SSE streaming + `/v1/extract` Pydantic JSON endpoint working in non-root container.
- [ ] **Day 69 (Tue, Dec 15):** LiteLLM failover + Redis cache + spend cap wired via `.env` cleanly inside the kit.
- [ ] **Day 70 (Wed, Dec 16):** Dual observability active (Langfuse traces + Day 60 Prometheus `/metrics` overlay).
- [ ] **Day 71 (Thu, Dec 17):** `make test` (`pytest` smoke suite) + `make chaos` (live container-kill failover) passing 100% + `BENCHMARK_EVIDENCE.md`.
- [ ] **Day 72 (Fri, Dec 18):** Client-grade `README.md`, `FAILURE_MODES.md` (3 real bugs), `CLIENT_RUNBOOK.md` verified on a fresh clone.
- [ ] **Day 73 (Sat, Dec 19) — PHASE 2 GATE:** 2.5-min Loom walkthrough recorded + repo publicly pushed (zero secrets!) & pinned on GitHub.

#### Phase 3: Productize the Skill (Dec 20–25)
- [ ] **Day 74 (Sun, Dec 20):** Two-tier `SERVICE_OFFERS.md` written ($50–$200 48-hr fix wedge + $250–$600 core gateway + strict exclusions).
- [ ] **Day 75 (Mon, Dec 21):** 6-question intake, 1-page Micro-SOW & 3 honest boundary scripts written (`SCOPING_AND_SOW.md`).
- [ ] **Day 76 (Tue, Dec 22):** PK Bank 24-char IBAN, Raast, NayaPay Visa, Upwork Direct-to-Bank verified; Elevate Pay initiated.
- [ ] **Day 77 (Wed, Dec 23):** Contra storefront, Upwork profile (W-8BEN done), and LinkedIn updated with live repo + Loom link.
- [ ] **Day 78 (Thu, Dec 24):** `PROPOSAL_PLAYBOOK.md` + `LEAD_TRACKER.md` ready + 5 genuinely helpful community fixes posted (zero spam).
- [ ] **Day 79 (Fri, Dec 25) — PHASE 3 GATE:** Clean-room handover dry-run passed in <45 min (+ optional Modal scale-to-zero vLLM micro-demo).

#### Phase 4: Client Acquisition & Paid Delivery (Dec 26–31)
- [ ] **Day 80 (Sat, Dec 26):** 10 personalized pitches to PK/MENA/APAC agencies & indie founders + 3–5 Reddit/Discord fixes + LinkedIn technical post.
- [ ] **Day 81 (Sun, Dec 27):** 3–5 strict-filter Upwork sniper bids (<= $20 cap, no boosts) + 5 direct pitches + fast warm-lead replies.
- [ ] **Day 82 (Mon, Dec 28):** Run scoping chats, negotiate fixed 24–48 hr paid micro-milestone ($25–$250), lock fast-clearing payment rail / escrow.
- [ ] **Day 83 (Tue, Dec 29):** Deliver & test paid micro-project (or send 5 more sniper pitches + 3 custom 90-sec diagnostic Looms to hottest leads).
- [ ] **Day 84 (Wed, Dec 30):** Send handover package + 2-min custom Loom + formal milestone release / invoice request.
- [ ] **Day 85 (Thu, Dec 31) — FIRST-DOLLAR GATE:** Honest 8-Stage Funnel audit, archive payment receipt/PRC, write `RETROSPECTIVE_DEC2026.md`, lock Day 86 kickoff.

---

### 6. Outreach & Conversion Log (Weekly Rollup)

| Week | Direct Pitches Sent | Upwork Sniper Bids (Connects Used) | Helpful Community Replies | Stage 5 Replies (Reply %) | Stage 6 Paid Agreements | Stage 8 Cleared Revenue (USD) | Bottleneck Diagnosed & Next Fix |
|---|---|---|---|---|---|---|---|
| **Dec 24–31 (Days 78–85)** | | `0 (0 C)` | | | | `$0` | |
| **Jan 1–14 (Days 86–99)** | | | | | | `$0` | |
| **Jan 15–31 (Days 100–116)** | | | | | | `$0` | |
| **Feb 1–28 (Days 117–144)** | | | | | | `$0` | |
| **Mar 1–31 (Days 145–175)** | | | | | | `$0` | |

---

### 7. Q1 2027 Expansion Milestones (Jan–Mar 2027)

- [ ] **Jan 11 (Day 96):** Portfolio Project 2 (`serverless-gpu-inference-kit`: Modal + RunPod Serverless + Cold-Start Table + Loom #2) published.
- [ ] **Jan 13 (Day 98):** Grafana/PromQL dashboard + slow-request log correlation added to Project 1 (V1 Days 61–63 absorbed).
- [ ] **Jan 31 (Day 116):** 1–2 starter paid contracts completed ($150–$600) + first verified client review + cleared bank payout.
- [ ] **Feb 14 (Day 130):** Portfolio Project 3 (`llm-inference-benchmark-finops`: vLLM vs. SGLang vs. Ollama + GuideLLM + Break-Even Charts) published + Dev.to/LinkedIn article live.
- [ ] **Feb 20 (Day 136):** 3 fault-injection production post-mortems & runbooks published (V1 Days 78–88 absorbed).
- [ ] **Mar 14 (Day 158):** Portfolio Project 4 (`quantization-eval-ci-gate` on free Kaggle Dual T4s + GitHub Actions PR gate) published (V1 Days 64–70 absorbed).
- [ ] **Mar 25 (Day 169):** Rate floor raised to $25–$40/hr (or $800–$2,000 audits); FBR NTN + PSEB Freelancer Registration (0.25% tax) initiated once recurring USD inflows are steady.
- [ ] **Mar 31 (Day 175):** 4-repo engineering packet submitted to Summer 2027 Pakistani/remote MLOps & Model Deployment internships (CyferSoft, Tether, ImagineArt, Arbisoft, Devsinc, 10Pearls).
