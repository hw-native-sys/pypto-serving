# Environment Variables

This page lists the environment variables used by `pypto-serving`, `pypto-serving-router`, and their model and PD backends. Prefer CLI flags whenever an option is exposed on the command line (see [`pypto-serving`](pypto-serving.md) and [`pypto-serving-router`](pypto-serving-router.md)).

## Runtime, Compilation, and Build Paths

| Variable | Default | Description |
| --- | --- | --- |
| `PYPTO_LIB_ROOT` | Bundled `pypto-lib` | Path to a `pypto-lib` checkout providing model kernel sources. |
| `PYPTO_PROG_BUILD_DIR` | Runtime default | Explicit build-output directory. Setting this variable bypasses both levels of persistent JIT caching (`PYPTO_CACHE=1`) on every startup (workers namespace per-worker subdirectories under it automatically). Leave unset for normal [JIT cache](../developer-guide/jit-cache.md) reuse; set only when inspecting generated build artifacts. |
| `PYPTO_CACHE` | PyPTO default | Passed through to PyPTO; set to `1` to enable persistent JIT graph caching or `0` to rebuild. |
| `PYPTO_CACHE_DIR` | PyPTO default | Passed through to PyPTO; directory storing the persistent JIT cache. |
| `PYPTO_CACHE_READONLY` | PyPTO default | Passed through to PyPTO; set to `1` to read the JIT cache without writing new entries. |
| `ASCEND_HOME_PATH` | Required for native tiering build | Ascend CANN toolkit root used when building the native KV offload helper. |
| `CXX` | `g++` | C++17 compiler used to build the native HCCS (`_pd_hccs.so`) and KV-tiering host extensions. |

## Server Lifecycle, Router, and Logging

| Variable | Default | Description |
| --- | --- | --- |
| `PYPTO_ROUTER_ADMIN_TOKEN` | Unset | Bearer token for `pypto-serving-router` admin endpoints. Preferred over `--admin-token` so the token does not appear in process listings. |
| `PYPTO_WORKER_INIT_TIMEOUT` | `1800` s (`600` s for tiering worker) | Startup timeout in seconds while waiting for a worker process to initialize. |
| `SERVING_WORKER_STEP_TIMEOUT` | `1200` s | Timeout in seconds while waiting for a single worker execution step. |
| `PYPTO_GRACEFUL_SHUTDOWN_TIMEOUT` | `300` s | Maximum seconds uvicorn waits for in-flight requests on shutdown before cancelling them. |
| `PYPTO_SIMPLER_LOG_LEVEL` | `WARNING` | Log level for the `simpler` runtime logger (for example `INFO`, `DEBUG`, `WARNING`). |
| `PTO_LOG_LEVEL` | `error` during startup | PyPTO/PTO runtime log threshold. |
| `PYPTO_SERVING_ACCESS_LOG` | `0` | Set to `1` to enable uvicorn HTTP access logs on PD serving nodes. |
| `PYPTO_SERVING_GC_FREEZE` | `1` | Freeze long-lived KV-cache pool objects into the permanent GC generation; set to `0` to disable. |
| `PYPTO_SERVING_GC_DEBUG` | `0` | Set to `1` to enable worker idle garbage-collection debug logging. |
| `PYPTO_SERVING_GROUPED_DECODE_BURST` | Scheduler default | Positive integer overriding the grouped-cache consecutive decode burst limit. |
| `PYPTO_SERVING_GROUPED_PREFILL_BURST` | Scheduler default | Positive integer overriding the grouped-cache consecutive prefill burst limit. |
| `PYPTO_SERVING_PREFIX_AFFINITY_MAX_WAIT` | Scheduler default | Non-negative integer overriding maximum steps a request waits for prefix-cache partition affinity. |
| `PYPTO_SERVING_ALIGN_PREFILLED_FIRST_TOKEN` | `1` | Defer a non-terminal streaming prefilled request's first token on busy pipelines until the preceding in-flight decode step finishes (aligning TTST and coalescing detokenizer IPC); set to `0`, `false`, `no`, or `off` for immediate emission. |

## Prefill/Decode Disaggregation and Transport

See [Prefill/decode disaggregation](../user-guide/pd-disaggregation.md) for provider prerequisites and lifecycle rules.

| Variable | Default | Description |
| --- | --- | --- |
| `HCCL_INTRA_ROCE_ENABLE` | Unset | Set to `1` on RoCE hosts before starting Serving or loading the SDK for Mooncake PD. |
| `HCCL_HOST_SOCKET_PORT_RANGE` | `auto` (A3 transfer subprocesses); unset otherwise | HCCL host socket port range; `auto` allows the compute communicator to coexist with transfer processes. A3 PD sets this automatically inside spawned transfer child processes; on RoCE hosts and A5 `fabric_v2` compute nodes, export `auto` manually before starting `pypto-serving`. |
| `HCCL_NPU_SOCKET_PORT_RANGE` | `auto` (A3 transfer subprocesses); unset otherwise | HCCL NPU socket port range; `auto` allows the compute communicator to coexist with transfer processes. A3 PD sets this automatically inside spawned transfer child processes; on RoCE hosts and A5 `fabric_v2` compute nodes, export `auto` manually before starting `pypto-serving`. |
| `PYPTO_PD_HCCS_TLS_DIR` | Unset | Required for `"provider": "hccs"`. Private directory containing `ca.pem`, `cert.pem`, and `key.pem` for TLS 1.3 mutual authentication on HCCS control channels. |
| `PYPTO_PD_HCCS_LIBRARY` | Unset (built on startup) | Absolute path to a trusted prebuilt `_pd_hccs.so` built from the same Serving revision, Python ABI, and architecture. |
| `XDG_STATE_HOME` | `~/.local/state` | Base state directory where native HCCS stores unmap receipts under `$XDG_STATE_HOME/pypto-serving/hccs`. |
| `PYPTO_A5_PD_FABRIC_BUILD` | Unset | Required for `"provider": "fabric_v2"`. Build directory created by `examples/a5_pd/prepare_fabric.py`. |

## Observability and Profiling

| Variable | Default | Description |
| --- | --- | --- |
| `SA_PROFILE_OUTPUT` | `./profile_out` | Output directory for profiler traces. Deprecated for `pypto-serving` CLI and ignored without `--profile` (use `--profile` with `--profile-output` / `--profile-level` instead); applies only to direct Python library callers of `configure_profiler()` without an explicit `ProfileConfig`. |
| `SA_PROFILE_LEVEL` | `e2e,kernel` | Comma-separated profiler levels (`e2e`, `kernel`, `verbose`). Deprecated for `pypto-serving` CLI and ignored without `--profile`; applies only to direct Python library callers of `configure_profiler()`. |
| `PYPTO_SERVING_DECODE_METRICS_DIR` | Unset | Directory for lightweight per-decode-step JSONL metrics. Use a fresh directory per server run. |
| `PYPTO_SERVING_KV_OFFLOAD_TRACE_DIR` | Unset | Directory for KV cache offload trace records. |
| `PYPTO_SERVING_EPLB_TRACE_STEPS` | `0` | Set to `1` to log per-dispatch reclaim time and rank load for every sampled EPLB step. |
| `PYPTO_A3_TIMING_LOG` | Unset | Output path for DeepSeek V4.1 A3 timing logs. |

## Model-Specific Variables

### DeepSeek V4 DSpark

| Variable | Default | Description |
| --- | --- | --- |
| `PYPTO_DSPARK_PREPACKED_WEIGHTS` | Unset | Path to an optional prepacked target-weight `.safetensors` sidecar. |
| `PYPTO_DSPARK_SHARED_EXPERT_WEIGHTS` | `0` | Set to `1` to use shared host allocations for routed expert weight matrices when packing online. |
| `PYPTO_DSPARK_DECODE_RING_HEAP` | `1073741824,1073741824,1073741824,4294967296` | Override split target decode ring heap (one byte count or four comma-separated byte counts). |
| `PYPTO_DSPARK_DRAFTER_RING_HEAP` | `4294967296,4294967296,4294967296,4294967296` | Override drafter ring heap (four comma-separated byte counts). |

### DeepSeek V4.1 Flash

| Variable | Default | Description |
| --- | --- | --- |
| `PYPTO_V41_A3_FUSED_MOE` | `0` | Set to `1` (or pass `--fused-moe` with `--phase decode` to precompile) and set `1` on dedicated Decode serving to enable the V4.1 A3 W8A8 fused target MoE graph. |
| `PYPTO_V41_A3_TP2_REPLICATED_HISTORY` | `0` | Set to `1` on V4.1 A3 TP2 Decode to store one replicated DDR history copy across TP peers (only after verifying byte-identical C1A/C2A payloads, indices, and scales across peers). |
| `PYPTO_V41_PREPACKED_WEIGHTS` | Unset | Override path to prepacked V4.1 A5 weights. |
| `PYPTO_V41_SHARED_SHARD_DIR` | Unset | Shared shard directory for V4.1 A5 weight loading. |
| `PYPTO_V41_KV_HBM_SIZING` | `1` | Enable automatic HBM-budget KV cache sizing on V4.1 A5; set to `0` to disable and fall back to slot-based sizing. |
| `PYPTO_V41_KV_CACHE_HBM_BUDGET_GB` | Unset (derived from `--npu-memory-utilization`) | Explicit per-chip HBM budget in GiB for V4.1 A5 KV cache pools. |
| `PYPTO_V41_PREFILL_PIPELINE_DEPTH` | `2` | Prefill pipeline depth on V4.1 A5 (`1` or `2`). |
| `PYPTO_V41_ASYNC_TERMINAL_PREFILL` | `1` | Enable asynchronous terminal-prefill reclaim on V4.1 A5; set to `0` to disable. |
| `PYPTO_V41_PIPELINED_NEW_PREFILL` | `1` | Pipeline new prefill requests without device drains on V4.1 A5; set to `0` to disable. |
| `PYPTO_V41_PREFILL_CALENDAR_PGO_MODE` | `disabled` | V4.1 A5 prefill Calendar PGO mode (defaults to static outer + graph plan caching). |
| `PYPTO_V41_DECODE_CALENDAR_PGO_MODE` | `disabled` | V4.1 A5 decode Calendar PGO mode (supersedes legacy `PYPTO_V41_ENABLE_DECODE_PGO=1`). |
| `PYPTO_V41_PREFILL_SHAPE_BUCKETING` | Enabled unless prefill PGO is `off` | Set to `1` or `0` to control prefill shape bucketing on V4.1 A5. |
| `PYPTO_V41_DECODE_BUCKETING` | `0` | Decode bucketing mode on V4.1 A5. |
| `PYPTO_V41_DECODE_BATCH` | Unset (equals per-DP `--max-num-seqs`) | Per-DP active decode step batch cap on V4.1 A5 (`1 <= value <= --max-num-seqs`). When smaller than `--max-num-seqs`, extra resident state slots stage incoming PD transfers and fill tail-held bubbles while each decode step stays bounded under FIFO scheduling. |
| `PYPTO_V41_ALLOW_SMALL_DECODE_BATCH` | `0` | Set to `1` to allow V4.1 A5 decode/precompile topologies smaller than the default 16-request floor. |
| `PYPTO_V41_DSPARK_K` | Propagated from `--speculative-config` | V4.1 A5 DSpark draft width (`1` to `7`). Propagated automatically to spawned workers; setting a conflicting value manually raises `ValueError` at startup (target-only `K=0` resolves to ABI width `3`), so leave unset on CLI launches. |
| `PYPTO_V41_DECODE_SEQ` | `PYPTO_V41_DSPARK_K + 1` | V4.1 A5 decode sequence width (`2` to `8`); must equal `PYPTO_V41_DSPARK_K + 1` when set. Leave unset on CLI launches. |
| `PYPTO_DSV41_DP_SIZE` | `8` | Fallback DP size (`4` or `8`) for V4.1 A5 composite binding metadata or direct `ModelExecutor` callers that omit `kv_cache_groups`; CLI `--dp` takes precedence. |
| `PYPTO_DSV41_LM_HEAD_TP` | `dp_size` | Fallback LM-head TP size for V4.1 A5 when `--lm-head-tp` is omitted; CLI `--lm-head-tp` takes precedence. |
| `PYPTO_LIB_REVISION` | `archive` | Revision label recorded with V4.1 A5 composite bindings. |
| `PYPTO_V41_MOCK_SIM` | `0` | Set to `1` to run V4.1 A5 (`--platform a5`) with the CPU-only calibrated timed mock simulator (A3 stays on its NPU executor). See [V4.1 Timed Mock Simulator](../developer-guide/v41-timed-mock-simulator.md) for `PYPTO_V41_MOCK_CONFIG` and `PYPTO_V41_MOCK_*` options. |

### GLM-5.3-Flash and Qwen3-14B

| Variable | Default | Description |
| --- | --- | --- |
| `PYPTO_GLM_HOST_THREADS` | Runtime default | Host staging thread count for GLM-5.3-Flash. |
| `PYPTO_STAGING_THREADS` | `max(1, min(num_layers, cpu_count or 8, 32))` | Host weight-staging thread count for Qwen3-14B. |

Internal developer bring-up and debug toggles (such as `PYPTO_DSPARK_DEBUG_*` and `PYPTO_DSPARK_TRACE_*`) are not part of the stable operator surface and are omitted from this reference.
