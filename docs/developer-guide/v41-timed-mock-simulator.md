# DeepSeek V4.1 Zero-NPU Timed Mock Simulator

`pypto-serving` includes a CPU-only, calibrated timed mock executor for DeepSeek
V4.1 on A5. It lets developers run end-to-end serving, 1P1D PD disaggregation,
scheduler/Router testing, KV cache capacity experiments, and what-if latency
sensitivity sweeps on an ordinary CPU host **without allocating NPU cards,
compiling kernels, or loading model weights**.

## Architecture: What Is Real vs. What Is Mocked

When `PYPTO_V41_MOCK_SIM=1` is set (centralized in
`pypto_serving.serving.utils.env.v41_mock_sim_enabled()`), `WorkerProcess`
swaps only the device execution backend for `DeepSeekV41TimedMockExecutor`
(`pypto_serving/model/deepseek_v41/mock_sim.py`). Everything above the device
boundary executes the real production code path:

| Layer | Behavior under `PYPTO_V41_MOCK_SIM=1` |
| --- | --- |
| HTTP API & streaming SSE | **Real** (`FastAPI`, chat/completions endpoints, usage accounting) |
| Tokenizer & detokenizer | **Real** (loads tokenizer from `--model`) |
| Router & PD admission control | **Real** (`pypto_serving.router`, Prefill/Decode routing & handoff) |
| Async engine & schedulers | **Real** (`AsyncEngine`, `PrefillScheduler`, `DecodeScheduler`) |
| Grouped prefix-cache & KV allocator | **Real** (`KvCacheManager`, `window`/`c2a`/`c1a` page allocation & LRU eviction) |
| 3-thread worker pipeline & ledger | **Real** (`prepare` / `submit` / `postprocess`, `RequestLedger`, Perfetto spans) |
| Weight loading & Host Engram | **Mocked** (skipped; only `config.json` and tokenizer metadata are read) |
| NPU Prefill / Decode execution | **Mocked** (FIFO `_MockDeviceQueue` sleeping for calibrated step latency) |
| PD Fabric V2 KV transfer | **Mocked** (`V41MockPDExtension` models transfer latency & state handoff over localhost) |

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
     or hardware target, supply anchor timings via `PYPTO_V41_MOCK_CONFIG`
     (see [Calibrating New Configurations](#calibrating-new-configurations)).
     Note that `MAX_PREFILL_TOKENS_PER_DP` remains `4096` on `main`; testing
     larger per-DP chunk sizes requires code changes beyond a timing JSON.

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
  --devices 0,1,2,3,4,5,6,7 \
  --tp 1 --dp 8 --ep 8 \
  --block-size 128 \
  --max-num-seqs 16 \
  --max-num-batched-tokens 4096 \
  --enable-prefix-caching \
  --host 127.0.0.1 --port 8000
```

### 2. Standalone Synthetic Benchmark & Swimlane

`tools/v41_mock_sim_bench.py` launches a single mocked V4.1 server, drives
concurrent streaming requests, and reports TTFT, token-level Interactivity,
inter-chunk gap, throughput, simulated NPU utilization, and exposed host gaps:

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

Use `--suite ab_decode_bucket` or `--suite ab_lm_head_tp` to compare real
V4.1 options supported on `main`. Keep `--time-scale 1.0` for host-vs-device
overlap or gap measurements (values `< 1.0` shrink simulated device sleeps
without shrinking real CPU host work and are intended only for fast functional
smoke runs).

### 3. Zero-NPU 1P1D (Prefill + Decode + Router) & AgentX Runner

`tools/v41_mock_sim_1p1d.py` starts a full local 1P1D cluster (Decode, Prefill,
and Router) on ephemeral `127.0.0.1` ports, verifies streaming handoff (failing
on any streamed error or empty output), and optionally drives `aiperf` AgentX
sweeps:

```bash
# Fast end-to-end 1P1D streaming handoff smoke test (no aiperf needed)
python tools/v41_mock_sim_1p1d.py \
  --model /path/to/deepseek-v41-config-dir \
  --smoke-only

# 1P1D AgentX concurrency sweep (real-time time_scale=1.0)
python tools/v41_mock_sim_1p1d.py \
  --model /path/to/deepseek-v41-config-dir \
  --concurrencies 64,128,256 \
  --duration 180 \
  --max-num-seqs-prefill 16 \
  --max-num-seqs-decode 16 \
  --spec-k 3 \
  --aiperf-bin /path/to/aiperf \
  --dataset-dir /path/to/agentx-traces \
  --out-dir /tmp/v41_mock_1p1d_out
```

Pass `--mock-config` and `--compare-mock-config` to run a what-if A/B
comparison between two timing JSON files. Pass `--trust-remote-code` only if
your tokenizer requires executing remote code in `aiperf`.

To simulate a `K=5` speculative setup, pass `--spec-k 5` together with a
`PYPTO_V41_MOCK_CONFIG` JSON whose `dspark_accept_probs` has length `K + 1 = 6`
(mismatched lengths fail fast at model registration).

## Timing Model & Configuration Reference

### Analytical Latency Model

Each simulated device step runs sequentially on `_MockDeviceQueue` while host
`prepare` and `bind` execute on their real worker threads (so host/device
pipelining overlap and exposed host bubbles behave realistically at
`time_scale=1.0`):

- **Prefill device step (ms)**:
  - `prefill_base_ms + prefill_per_token_ms * eff_rank_tokens + prefill_attn_quad_ms_per_m * max_rank_quad`
  - Where `eff_rank_tokens = (1 - prefill_ep_weight) * max_rank_tokens + prefill_ep_weight * mean_rank_tokens`,
    modeling the split between DP-replicated attention/MLP (`max_rank_tokens`)
    and EP-sharded routed MoE (`mean_rank_tokens`), and
    `max_rank_quad = sum(new_tokens * (start + 0.5 * new_tokens) / 1e6)`
    on the busiest DP partition.
- **Decode device step (ms)**:
  - Uses the active DP max batch `eff_max_reqs` (honoring
    `PYPTO_V41_DECODE_BUCKETING`):
  - `decode_base_ms + decode_per_req_ms * eff_max_reqs + decode_kv_per_req_k_ms * eff_max_reqs * avg_ctx_k`
  - Adds `decode_non_uniform_skew_ms` when DP partitions have uneven active
    request counts, `decode_lm_head_tp8_ms` when `lm_head_tp > 1`, and
    `decode_calendar_miss_ms` on unseen `(rank, count)` Calendar keys.
  - Under DSpark (`K > 0`), each active request advances by `1 .. K+1` tokens
    sampled deterministically from `dspark_accept_probs`. Under `K=0`, each
    request advances by 1 token via either device greedy sampling or CPU host
    logits.
- **PD KV transfer (ms)**:
  - `transfer_base_ms + (transfer_bytes / 1e9) / transfer_bw_gbps * 1000`
  - `V41MockPDExtension` mirrors `V41Extension`'s drain contract
    (`reserve_state_requires_drain = use_dspark`, and
    `supports_async_finished_release` disabled when PD extensions are active).
- **KV cache sizing**:
  - When `window_pages`, `c2a_pages`, and `c1a_pages` are left at `-1`, pool
    sizes default to slot-based sizing matching `cache_pools.py`
    (`request_slots * max_blocks_per_seq`, capped by Simpler's uint32 stride
    ceiling). Set `window_pages`, `c2a_pages`, or `c1a_pages` explicitly for
    KV capacity what-if experiments.

### Configuration Keys & Environment Variables

All timing parameters can be set in a JSON file pointed to by
`PYPTO_V41_MOCK_CONFIG` (unknown keys raise `ValueError`) and/or overridden
individually via environment variables (env vars take precedence over JSON):

| JSON Key | Environment Variable | Default | Description |
| --- | --- | ---: | --- |
| `time_scale` | `PYPTO_V41_MOCK_TIME_SCALE` | `1.0` | Multiplier for simulated sleeps (`1.0` = real-time; smaller values accelerate functional smoke tests only) |
| `prefill_base_ms` | `PYPTO_V41_MOCK_PREFILL_BASE_MS` | `10.0` | Fixed per-step Prefill device overhead (ms) |
| `prefill_per_token_ms` | `PYPTO_V41_MOCK_PREFILL_PER_TOK_MS` | `0.033` | Linear Prefill compute cost per effective token (ms) |
| `prefill_ep_weight` | *(JSON only)* | `0.5` | Weight of `mean_rank_tokens` vs `max_rank_tokens` in DP+EP MoE Prefill (`0.0` = pure max-rank, `0.5` = 50/50 DP/EP split) |
| `prefill_attn_quad_ms_per_m` | *(JSON only)* | `0.075` | DSA sparse attention/indexer scaling per `1e6` `(new_tokens * avg_ctx_len)` |
| `prefill_host_prepare_ms` | `PYPTO_V41_MOCK_PREFILL_PREPARE_MS` | `12.0` | Simulated host metadata preparation time for Prefill (ms) |
| `prefill_host_bind_ms` | `PYPTO_V41_MOCK_PREFILL_BIND_MS` | `8.0` | Simulated host tensor/graph bind time for Prefill (ms) |
| `prefill_calendar_miss_ms` | *(JSON only)* | `55.0` | Reserved penalty field for Prefill Calendar misses (ms) |
| `decode_base_ms` | `PYPTO_V41_MOCK_DECODE_BASE_MS` | `7.6` | Fixed per-step Decode device overhead (ms) |
| `decode_per_req_ms` | `PYPTO_V41_MOCK_DECODE_PER_REQ_MS` | `0.88` | Per-request Decode compute/MoE slope per step (ms) |
| `decode_kv_per_req_k_ms` | `PYPTO_V41_MOCK_DECODE_KV_MS` | `0.003` | Per-request, per-1K-context DSA KV/indexer cost (ms) |
| `decode_non_uniform_skew_ms` | `PYPTO_V41_MOCK_DECODE_SKEW_MS` | `2.7` | Extra DP sync penalty when partition batch sizes differ (ms) |
| `decode_lm_head_tp8_ms` | *(JSON only)* | `0.35` | Extra step latency when `lm_head_tp > 1` (ms) |
| `decode_inter_step_gap_ms` | `PYPTO_V41_MOCK_DECODE_GAP_MS` | `0.15` | Device launch gap between back-to-back Decode steps (ms) |
| `decode_host_prepare_ms` | `PYPTO_V41_MOCK_DECODE_PREPARE_MS` | `0.85` | Simulated host preparation time for Decode (ms) |
| `decode_host_bind_ms` | `PYPTO_V41_MOCK_DECODE_BIND_MS` | `1.25` | Simulated host bind time for Decode (ms) |
| `decode_calendar_miss_ms` | *(JSON only)* | `35.0` | One-time penalty on a Decode Calendar miss (ms) |
| `transfer_base_ms` | `PYPTO_V41_MOCK_TRANSFER_BASE_MS` | `5.5` | Fixed PD Fabric V2 transfer setup latency (ms) |
| `transfer_bw_gbps` | `PYPTO_V41_MOCK_TRANSFER_BW_GBPS` | `4.0` | Effective per-request PD KV transfer bandwidth (GB/s) |
| `dspark_accept_probs` | *(JSON only)* | `(0.10, 0.20, 0.35, 0.35)` | Probabilities for accepting `1..K+1` tokens per Decode step (length must equal `K + 1` when `K > 0`) |
| `window_pages` | `PYPTO_V41_MOCK_WINDOW_PAGES` | `-1` | Override SWA window page count (`-1` = slot-based default) |
| `c2a_pages` | `PYPTO_V41_MOCK_C2A_PAGES` | `-1` | Override C2A history page count (`-1` = slot-based default) |
| `c1a_pages` | `PYPTO_V41_MOCK_C1A_PAGES` | `-1` | Override C1A history page count (`-1` = slot-based default) |
| `output_token_id` | `PYPTO_V41_MOCK_TOKEN_ID` | `-1` | Fixed printable non-EOS token ID (`-1` = auto-pick from tokenizer) |
| `stats_out_path` | `PYPTO_V41_MOCK_STATS_OUT` | `""` | Path to write shutdown telemetry JSON |

## Calibrating New Configurations

Use the standalone zero-dependency calibration tool `tools/v41_mock_calibrate.py`
to fit a `PYPTO_V41_MOCK_CONFIG` JSON from real single-node trace/swimlane
artifacts (`simpler-host-swimlane.json` + `trace.json`) and/or explicit step-time
anchors:

1. **Extract & fit from real trace directories** (prefers `Chip Execution`
   steady-state plateaus from `simpler-host-swimlane.json` and strips
   cross-phase waits from `trace.json` host spans):

```bash
python tools/v41_mock_calibrate.py \
  --probe /path/to/short_b4:pf_tok=4096,pf_ctx=0,dc_bs=4,dc_ctx=8192 \
  --probe /path/to/short_b16:pf_tok=4096,pf_ctx=0,dc_bs=16,dc_ctx=8192 \
  --probe /path/to/long_b8:pf_tok=4096,pf_ctx=65536,dc_bs=8,dc_ctx=65536 \
  --out calibrated_v41_mock.json
```

2. **Or fit directly from measured step anchors** (e.g., from step logs or
   standalone `prefill_fwd.py` / `decode_fwd_dspark.py` benchmarks) plus an
   optional trace directory for Host `prepare`/`bind` extraction:

```bash
python tools/v41_mock_calibrate.py \
  --prefill-anchor 4096,32768,166.0 \
  --prefill-anchor 4096,294912,185.0 \
  --decode-anchor 1,8192,11.55 \
  --decode-anchor 4,8192,13.94 \
  --decode-anchor 8,8192,15.84 \
  --trace-dir /path/to/trace_dir \
  --out calibrated_v41_mock.json
```

3. For speculative widths other than `K=3`, set `dspark_accept_probs` (length
   `K + 1`) in the resulting JSON to match the measured tokens/step, then run
   with `PYPTO_V41_MOCK_CONFIG=calibrated_v41_mock.json` (or `--mock-config` in
   `tools/v41_mock_sim_1p1d.py`, which also reports drain-corrected
   `steady_out_tok_s_per_chip` for short-duration AgentX comparisons).

## Telemetry & Limitations

When `PYPTO_V41_MOCK_STATS_OUT` is set, each mocked worker writes a summary
JSON on clean shutdown with the following fields:

- `time_scale`, `prefill_steps`, `decode_steps`
- `prefill_device_ms`, `decode_device_ms`, `device_wall_span_ms`,
  `sim_npu_util_pct`
- `prefill_gap_p50_ms`, `prefill_gap_p90_ms`, `decode_gap_p50_ms`,
  `decode_gap_p90_ms` (exposed host-to-device gaps between consecutive tasks)
- `prefill_calendar_misses`, `decode_calendar_misses`,
  `decode_non_uniform_steps`
- `max_in_flight_prefills`, `max_in_flight_decodes`

### Scope Boundaries

Use the simulator to narrow down architecture, scheduling, Router admission,
KV cache sizing, and macro bottleneck sensitivity quickly. Always confirm final
production changes on real NPU hardware for:

- Numerical correctness and actual speculative acceptance rates
- Real HBM / `ring_heap` / operator UB memory ceilings
- Low-level kernel interactions, AlltoAll/Fabric network congestion, and real
  DDR offload DMA bandwidth
