# DeepSeek V4.1 Zero-NPU Timed Mock Simulator

`pypto-serving` includes a CPU-only, calibrated timed mock executor for DeepSeek
V4.1 on A5. It lets developers run end-to-end serving, 1P1D PD disaggregation,
scheduler/Router A/B comparisons, KV cache capacity analysis, and what-if
sensitivity sweeps on an ordinary CPU host **without allocating NPU cards,
compiling kernels, or loading model weights**.

## Architecture: What Is Real vs. What Is Mocked

When `PYPTO_V41_MOCK_SIM=1` is set, `ServingWorker` swaps only the device
execution backend for `V41TimedMockExecutor`
(`pypto_serving/model/deepseek_v41/mock_sim.py`). Everything above the device
boundary executes the real production code path:

| Layer | Behavior under `PYPTO_V41_MOCK_SIM=1` |
| --- | --- |
| HTTP API & streaming SSE | **Real** (`FastAPI`, chat/completions endpoints, usage accounting) |
| Tokenizer & detokenizer | **Real** (loads tokenizer from `--model`) |
| Router & PD admission control | **Real** (`pypto_serving.router`, capacity queue, Prefill/Decode routing) |
| Async engine & schedulers | **Real** (`AsyncEngine`, `PrefillScheduler`, `DecodeScheduler`) |
| Grouped prefix-cache & KV allocator | **Real** (`KvCacheManager`, `window`/`c2a`/`c1a` page allocation & LRU eviction) |
| 3-thread worker pipeline & ledger | **Real** (`prepare` / `submit` / `postprocess`, `RequestLedger`, Perfetto spans) |
| Weight loading & Host Engram | **Mocked** (skipped; only `config.json` and tokenizer metadata are read) |
| NPU Prefill / Decode execution | **Mocked** (FIFO `_MockDeviceQueue` sleeping for calibrated step latency) |
| PD Fabric V2 KV transfer | **Mocked** (`V41MockPDExtension` models transfer latency & state handoff over local HTTP) |

## Prerequisites (Before Running a Simulation)

You do **not** need Ascend NPUs, CANN runtime occupation, compiled PyPTO/Simpler
artifacts, or `.safetensors` weight shards. Prepare the following:

1. **Python environment**: A Python environment with `pypto-serving` installed
   (including CPU `torch`, `fastapi`, `httpx`, and tokenizer dependencies).
2. **Model config & tokenizer directory**: A directory passed to `--model`
   containing DeepSeek V4.1 `config.json` and tokenizer files
   (`tokenizer.json`, `tokenizer_config.json`, etc.). Weight `.safetensors`
   files are ignored and need not be present.
3. **Host CPU & memory**: A few GiB of RAM and free localhost ports. For 1P1D
   simulations (Prefill + Decode + Router = 3 local processes), allocate enough
   CPU cores to run real HTTP/JSON/tokenization traffic smoothly under high
   concurrency (for example `c128`–`c256`).
4. **Workload driver (optional)**:
   - For standalone synthetic benchmarks and Perfetto swimlanes, no external
     tool is required (`tools/v41_mock_sim_bench.py` is self-contained).
   - For realistic multi-turn AgentX 1P1D benchmarks, install `aiperf` and
     provide a local AgentX trace dataset path via `--aiperf-bin` and
     `--dataset-dir`.
5. **Calibration parameters (only when modeling a new stack/hardware)**:
   - To evaluate control-plane, Router, scheduler, KV capacity, or concurrency
     changes on the current A5 DP8 EP8 K=3 stack, **no extra calibration is
     needed** — the built-in defaults are pre-calibrated against real 16xA5
     runs.
   - To predict a new kernel optimization, speculative width (e.g., `K=5`),
     chunk size (e.g., `8192`), or hardware target, supply anchor timings via
     `PYPTO_V41_MOCK_CONFIG` (see [Calibrating New Configurations](#calibrating-new-configurations)).

## Quick Start

### 1. Drop-In Activation on Any V4.1 Serving Command

Prefix any standard V4.1 `pypto-serving` launch command with
`PYPTO_V41_MOCK_SIM=1`:

```bash
PYPTO_V41_MOCK_SIM=1 \
PYPTO_V41_MOCK_STATS_OUT=/tmp/v41_mock_stats.json \
python -m pypto_serving.cli \
  --model /path/to/deepseek-v41-config-dir \
  --served-model-name dsv41 \
  --platform a5 \
  --backend npu \
  --data-parallel-size 8 \
  --tensor-parallel-size 1 \
  --max-num-seqs 16 \
  --max-num-batched-tokens 4096 \
  --enable-prefix-caching \
  --host 127.0.0.1 --port 8000
```

### 2. Standalone Synthetic Benchmark & Swimlane

`tools/v41_mock_sim_bench.py` launches a single mocked V4.1 server, drives
concurrent streaming requests, and reports TTFT, Interactivity (`1000 / ITL`),
E2E, throughput, simulated NPU busy fraction, and exposed host gaps:

```bash
python tools/v41_mock_sim_bench.py \
  --model /path/to/deepseek-v41-config-dir \
  --suite single \
  --requests 64 \
  --concurrency 16 \
  --prompt-tokens 4096 \
  --max-tokens 64 \
  --time-scale 1.0 \
  --profile
```

### 3. Zero-NPU 1P1D (Prefill + Decode + Router) & AgentX Runner

`tools/v41_mock_sim_1p1d.py` starts a full local 1P1D cluster (Decode, Prefill,
and Router) on ephemeral `127.0.0.1` ports, runs a streaming handoff smoke
check, and optionally drives `aiperf` AgentX sweeps:

```bash
# Fast end-to-end 1P1D streaming handoff smoke test (no aiperf needed)
python tools/v41_mock_sim_1p1d.py \
  --model /path/to/deepseek-v41-config-dir \
  --mode current \
  --smoke-only

# 1P1D AgentX concurrency sweep (real-time time_scale=1.0)
python tools/v41_mock_sim_1p1d.py \
  --model /path/to/deepseek-v41-config-dir \
  --mode current \
  --concurrencies 64,128,256 \
  --duration 180 \
  --max-num-seqs-prefill 16 \
  --max-num-seqs-decode 16 \
  --spec-k 3 \
  --aiperf-bin /path/to/aiperf \
  --dataset-dir /path/to/agentx-traces \
  --out-dir /tmp/v41_mock_1p1d_out
```

To simulate a `K=5`, Decode `max-num-seqs=16` setup, pass `--spec-k 5`,
`--max-num-seqs-decode 16`, and a `PYPTO_V41_MOCK_CONFIG` JSON containing your
measured K=5 decode step timings and acceptance distribution.

## Timing Model & Configuration Reference

### Analytical Latency Model

Each simulated device step runs sequentially on `_MockDeviceQueue` while host
`prepare` and `bind` execute on their real worker threads (so host/device
pipelining overlap and exposed host bubbles behave realistically):

- **Prefill device step (ms)**:
  - Computes effective DP8 padded tokens (respecting
    `PYPTO_V41_PREFILL_SHAPE_BUCKETING`), then:
  - `prefill_base_ms + prefill_per_token_ms * eff_tokens + prefill_attn_quad_ms_per_m * (eff_tokens * avg_ctx_len / 1e6)`
  - Adds `prefill_calendar_miss_ms` when Calendar PGO misses (for example on a
    previously unseen bucket shape).
- **Decode device step (ms)**:
  - Uses the active DP8 max batch `b_max` (bucketed when decode bucketing is
    enabled):
  - `decode_base_ms + decode_per_req_ms * b_max + decode_kv_per_req_k_ms * b_max * avg_ctx_k`
  - Adds `decode_non_uniform_skew_ms` when DP partitions have uneven active
    request counts, `decode_lm_head_tp8_ms` when `lm_head_tp == 8`, and
    `decode_calendar_miss_ms` on Calendar miss.
  - Each active request advances by `1 .. K+1` tokens sampled deterministically
    from `dspark_accept_probs`.
- **PD KV transfer (ms)**:
  - `transfer_base_ms + (transfer_bytes / 1e9) / transfer_bw_gbps * 1000`
- **HBM KV cache sizing**:
  - When `window_pages`, `c2a_pages`, and `c1a_pages` are left at `-1`, pool
    sizes default to slot-based history sizing (`request_slots * max_blocks_per_seq`,
    capped by Simpler's uint32 stride ceiling). Setting `PYPTO_V41_KV_HBM_SIZING=1`
    derives history block capacity from a 96 GiB A5 HBM budget (minus
    weights/runtime reserve and `ring_heap`), optionally overridden by
    `PYPTO_V41_KV_CACHE_HBM_BUDGET_GB`.

### Configuration Keys & Environment Variables

All timing parameters can be set in a JSON file pointed to by
`PYPTO_V41_MOCK_CONFIG` and/or overridden individually via environment
variables (env vars take precedence over JSON):

| JSON Key | Environment Variable | Default | Description |
| --- | --- | ---: | --- |
| `time_scale` | `PYPTO_V41_MOCK_TIME_SCALE` | `1.0` | Multiplier for simulated sleeps (`1.0` = real-time; smaller values accelerate functional tests) |
| `prefill_base_ms` | `PYPTO_V41_MOCK_PREFILL_BASE_MS` | `10.0` | Fixed per-step Prefill device overhead (ms) |
| `prefill_per_token_ms` | `PYPTO_V41_MOCK_PREFILL_PER_TOK_MS` | `0.033` | Linear Prefill compute cost per effective token (ms) |
| `prefill_attn_quad_ms_per_m` | *(JSON only)* | `0.075` | DSA sparse attention/indexer scaling per `1e6` `(new_tokens * ctx_len)` |
| `prefill_host_prepare_ms` | `PYPTO_V41_MOCK_PREFILL_PREPARE_MS` | `12.0` | Simulated host metadata preparation time for Prefill (ms) |
| `prefill_host_bind_ms` | `PYPTO_V41_MOCK_PREFILL_BIND_MS` | `8.0` | Simulated host tensor/graph bind time for Prefill (ms) |
| `prefill_calendar_miss_ms` | *(JSON only)* | `55.0` | One-time penalty on a Prefill Calendar miss (ms) |
| `decode_base_ms` | `PYPTO_V41_MOCK_DECODE_BASE_MS` | `7.6` | Fixed per-step Decode device overhead (ms) |
| `decode_per_req_ms` | `PYPTO_V41_MOCK_DECODE_PER_REQ_MS` | `0.88` | Per-request Decode compute/MoE slope per step (ms) |
| `decode_kv_per_req_k_ms` | `PYPTO_V41_MOCK_DECODE_KV_MS` | `0.003` | Per-request, per-1K-context DSA KV/indexer cost (ms) |
| `decode_non_uniform_skew_ms` | `PYPTO_V41_MOCK_DECODE_SKEW_MS` | `2.7` | Extra DP8 sync penalty when partition batch sizes differ (ms) |
| `decode_lm_head_tp8_ms` | *(JSON only)* | `0.35` | Extra step latency when `lm_head_tp == 8` vs `1` (ms) |
| `decode_inter_step_gap_ms` | `PYPTO_V41_MOCK_DECODE_GAP_MS` | `0.15` | Device launch gap between back-to-back Decode steps (ms) |
| `decode_host_prepare_ms` | `PYPTO_V41_MOCK_DECODE_PREPARE_MS` | `0.85` | Simulated host preparation time for Decode (ms) |
| `decode_host_bind_ms` | `PYPTO_V41_MOCK_DECODE_BIND_MS` | `1.25` | Simulated host bind time for Decode (ms) |
| `decode_calendar_miss_ms` | *(JSON only)* | `35.0` | One-time penalty on a Decode Calendar miss (ms) |
| `transfer_base_ms` | `PYPTO_V41_MOCK_TRANSFER_BASE_MS` | `5.5` | Fixed PD Fabric V2 transfer setup latency (ms) |
| `transfer_bw_gbps` | `PYPTO_V41_MOCK_TRANSFER_BW_GBPS` | `4.0` | Effective per-request PD KV transfer bandwidth (GB/s) |
| `dspark_accept_probs` | *(JSON only)* | `(0.10, 0.20, 0.35, 0.35)` | Probabilities for accepting `1..K+1` tokens per Decode step (length must be `K+1`) |
| `window_pages` | `PYPTO_V41_MOCK_WINDOW_PAGES` | `-1` | Override SWA window page count (`-1` = auto) |
| `c2a_pages` | `PYPTO_V41_MOCK_C2A_PAGES` | `-1` | Override C2A history page count (`-1` = auto from HBM budget) |
| `c1a_pages` | `PYPTO_V41_MOCK_C1A_PAGES` | `-1` | Override C1A history page count (`-1` = auto from HBM budget) |
| `output_token_id` | `PYPTO_V41_MOCK_TOKEN_ID` | `-1` | Fixed printable non-EOS token ID (`-1` = auto-pick from tokenizer) |
| `stats_out_path` | `PYPTO_V41_MOCK_STATS_OUT` | `""` | Path to write shutdown telemetry JSON |

## Calibrating New Configurations

To simulate a new kernel build, speculative width, or chunk size:

1. Collect a few real-device step-time anchors (from server timing logs or
   standalone `prefill_fwd.py` / `decode_fwd_dspark.py` benchmarks):
   - **Prefill**: step times for 2–3 `(new_tokens, context_len)` pairs (e.g.,
     4K @ 8K ctx, 4K @ 128K ctx, 8K @ 128K ctx).
   - **Decode**: step times at 2–3 batch sizes (e.g., `B=4`, `B=8`, `B=16`) and
     the empirical average accepted tokens per step (`mean_accept`).
2. Fit linear intercepts/slopes and write a calibration JSON file. Example for
   a hypothetical `K=5` Decode build:

```json
{
  "decode_base_ms": 9.8,
  "decode_per_req_ms": 1.15,
  "decode_kv_per_req_k_ms": 0.004,
  "dspark_accept_probs": [0.06, 0.12, 0.18, 0.24, 0.22, 0.18]
}
```

3. Run with `PYPTO_V41_MOCK_CONFIG=/path/to/k5_cal.json` and compare against a
   single baseline concurrency point (such as `c64` or `c128`) to confirm TTFT,
   Interactivity (`1000 / ITL`), and `tok/s/chip` align before sweeping higher
   concurrencies or running what-if experiments.

## Telemetry & Limitations

When `PYPTO_V41_MOCK_STATS_OUT` is set, each mocked worker writes a summary
JSON on clean shutdown containing:

- `prefill_steps`, `decode_steps`, `prefill_tokens_total`, `decode_tokens_total`
- `device_busy_fraction` and `exposed_host_gap_ms` (direct indicator of whether
  host prepare/bind is hidden behind device execution)
- `calendar_misses`, `dp_fill_ratio`, and PD transfer counters

### Scope Boundaries

Use the simulator to narrow down architecture, scheduling, Router admission,
KV cache sizing, and macro bottleneck sensitivity quickly. Always confirm final
production changes on real NPU hardware for:

- Numerical correctness and actual speculative acceptance rates
- Real HBM / `ring_heap` / operator UB memory ceilings
- Low-level kernel interactions, AlltoAll/Fabric network congestion, and real
  DDR offload DMA bandwidth
