# `pypto-serving`

`pypto-serving` is the main command for offline generation and HTTP serving. It starts the OpenAI-compatible server by default. Passing one or more `--prompt` arguments switches to offline generate mode and exits after the scheduled requests finish.

## Offline Generate Mode

```bash
pypto-serving \
  --model /path/to/Qwen3-14B \
  --prompt 'Huawei is' \
  --platform a2a3 \
  --device 0 \
  --max-model-len 512 \
  --generate-config '{"max_new_tokens":32,"temperature":0.0}'
```

Repeat `--prompt` to schedule multiple offline requests through the same serving engine.

## HTTP Server Mode

```bash
pypto-serving \
  --model /path/to/Qwen3-14B \
  --host 0.0.0.0 \
  --port 8000 \
  --platform a2a3 \
  --device 0 \
  --max-model-len 512
```

## Model, Backend, and Device Arguments

| Argument | Default | Description |
| --- | --- | --- |
| `--model PATH` | Required | Model directory. |
| `--served-model-name NAME` | Directory name | Model name returned by the API. |
| `--backend npu` | `npu` | Inference backend. `npu` is the only supported backend. |
| `--platform NAME` | `a2a3` | Target NPU platform. |
| `--device ID` | `0` | Single default device ID. |
| `--devices LIST` | unset | Comma-separated device IDs for multi-device placement. |
| `--dtype DTYPE` | `bfloat16` | Weight data type. |
| `--kv-cache-dtype DTYPE` | `bfloat16` | KV cache data type. `auto` follows `--dtype`. |
| `--show-startup-logs` | off | Show model loading and kernel compilation logs. |

### Startup and Build Cache

The first NPU run may compile kernels. Serving inherits PyPTO's cache settings; there is no serving cache CLI flag. `PYPTO_CACHE=1` enables reuse, `PYPTO_CACHE=0` disables it, `PYPTO_CACHE_DIR` selects the artifact directory, and `PYPTO_CACHE_READONLY=1` enables read-only lookup. `PYPTO_CACHE_DIR` alone does not enable caching.

```bash
PYPTO_CACHE=1 PYPTO_CACHE_DIR=/path/to/shared-jit-cache pypto-serving \
  --model /path/to/Qwen3-14B --platform a2a3
```

Leave `PYPTO_PROG_BUILD_DIR` unset for reuse; setting it requests explicit build output and bypasses the cache. DeepSeek V4 AR MoE expert offload (`--moe-offload-expert-slots` / `--moe-offload-cache-bytes`) also bypasses the persistent JIT cache for rewritten IR and recompiles prefill and decode at each startup. See [JIT Cache](../developer-guide/jit-cache.md) for precedence, startup behavior, and inspection commands. Use `--show-startup-logs` to see compilation progress.

## Parallelism Arguments

| Argument | Default | Description |
| --- | --- | --- |
| `--data-parallel-size`, `--dp` | `1` | Data-parallel size. |
| `--tensor-parallel-size`, `--tp` | `1` | Tensor-parallel group size. |
| `--expert-parallel-size`, `--ep` | `1` | Expert-parallel size where supported by the model. |
| `--enable-eplb` | disabled | Enable DSpark expert load balancing on TP4/EP8 or TP4/EP16 deployments, including PD nodes; PD Decode also accepts TP1 with independent head TP4. |
| `--eplb-config` | unset | JSON configuration for EPLB; requires `--enable-eplb` and a positive `max_migration_bytes`. See [DSpark EPLB](../models/deepseek-v4/dspark.md#expert-load-balancing). |
| `--data-parallel-routing` | `least_pending_tokens` | DP request routing policy. |

Device count and the meaning of each parallel axis depend on the model's placement mode. Replica placement uses `dp * tp` devices; overlapped placement can reuse ranks across parallel axes. See [Parallelism and Scaling](../user-guide/parallel.md) and the model guide for supported topologies.

## Runtime Capacity Arguments

| Argument | Default | Description |
| --- | --- | --- |
| `--max-model-len` | `1024` | Maximum prompt plus generated token length. |
| `--block-size` | `128` | KV cache block size. |
| `--npu-memory-utilization` | `0.90` | Fraction of NPU memory available to the server. |
| `--max-num-seqs` | `16`; V4.1: `16`; V4: `4`; PD decode: `72` | Maximum concurrent requests per DP partition (global capacity scales by DP size). PD prefill defaults to `16`; explicit values override the default. |
| `--max-num-batched-tokens` | `4096` | Maximum scheduled tokens per DP partition per iteration (global step budget scales by DP size). |
| `--long-prefill-token-threshold` | `2048`; V4.1: per-DP `--max-num-batched-tokens` | Chunked-prefill threshold in serving mode. When unset, DeepSeek V4.1 follows its per-DP `--max-num-batched-tokens` (`4096` by default). |
| `--prefix-cache-retention-interval` | `8192` | DSpark sparse checkpoint cadence in source tokens, independent of chunk size. Must align to the common cache-page boundary (128 tokens); `0` retains only replay/shared boundaries. |
| `--chip-runtime` | model default | PROGRAM chip runtime. Accepts `tensormap_and_ringbuffer` or `host_build_graph`. |
| `--ring-dep-pool` | runtime default | Simpler ring dependency-edge pool capacity. A single integer broadcasts to all scope-depth rings; a comma-separated four-integer list sizes rings 0..3, with `0` leaving that ring at its default. |
| `--ring-task-window` | runtime default | Simpler ring task-slot window capacity. Accepts the same single integer or four-entry list form as `--ring-dep-pool`. |
| `--ring-heap` | runtime default | Simpler per-ring output-heap size in bytes. Accepts the same single integer or four-entry list form as `--ring-dep-pool`. |

### Capacity Semantics

Continuous batching keeps multiple requests active across engine iterations. Requests move through waiting, prefill, decode, and finished states while the scheduler allocates KV cache pages and dispatches work that fits the configured request and token limits.

`--max-num-seqs` bounds the active requests per DP partition and `--max-num-batched-tokens` bounds the scheduled tokens per DP partition in one engine iteration (matching DeepInfer, vLLM DP, and multi-replica DP). For overlapped DP/EP models (DeepSeek V4, V4 DSpark, and V4.1), global scheduler capacity scales by DP size while per-partition request and token budgets keep every partition within its compiled graph and cache capacity. For the generic paged KV cache, capacity depends on `--max-model-len`, `--block-size`, active request count, cache dtype, and available NPU memory.

Cache layout and capacity constraints depend on the model executor. Some models use the generic paged KV cache; others allocate model-specific cache pools. Check the model guide when sizing `--max-model-len`, `--block-size`, and concurrent requests.

The ring options size Simpler runtime queues and output heap capacity. A single integer applies to every scope-depth ring; a four-entry list controls rings 0 through 3, with `0` preserving that ring's runtime default.

## Serving Arguments

| Argument | Default | Description |
| --- | --- | --- |
| `--host` | `0.0.0.0` | HTTP bind host. |
| `--port` | `8000` | HTTP bind port. |

## Generation Controls

Server defaults and offline generate mode use `--generate-config`. HTTP request fields override the server defaults.

| Field or option | Meaning |
| --- | --- |
| `max_tokens` / `max_new_tokens` | Maximum generated tokens (default: `256`; DeepSeek V4.1 `/v1/chat/completions` defaults to `--max-model-len` when omitted from both `--generate-config` and the request, while `/v1/completions` keeps `256`). |
| `min_tokens` | Minimum generated tokens before EOS can be sampled on supported model paths. |
| `temperature` | Sampling temperature (default: `1.0` for DeepSeek V4.1; `0.0` otherwise). |
| `top_p` | Nucleus sampling cutoff (default: `1.0`). |
| `top_k` | Top-k sampling cutoff (not supported for DeepSeek V4.1). |
| `stop` | Stop strings. |
| `stream` | Stream text deltas. |
| `ignore_eos` | EOS handling; chat requests can override the server default. |

The HTTP completion path always ignores EOS. Chat requests can set `max_completion_tokens`, `min_tokens`, and `ignore_eos` as described in the [HTTP API Reference](../api-reference/http.md#chat-fields). DeepSeek V4.1 chat requests default to thinking mode (`reasoning_effort: "high"`, budget 75) unless disabled via `thinking`, `enable_thinking`, `thinking_mode`, or `reasoning_effort: "none"`.

## Feature Flags

| Argument | Default | Description |
| --- | --- | --- |
| `--enable-dplb` / `--no-enable-dplb` | disabled | Balance grouped DP admission by request count and logical KV length. In PD mode, Prefill can wait briefly for a reusable prefix and Decode weighs runnable and arriving requests. |
| `--enable-prefix-caching` / `--no-enable-prefix-caching` | enabled | Enable or disable prefix caching for supported paths. |
| `--enable-chunked-prefill` / `--no-enable-chunked-prefill` | enabled | Enable or disable chunked prefill. |
| `--speculative-config JSON` | unset | Model-specific speculative decoding configuration; supported by DeepSeek V4 and V4.1. |
| `--num-speculative-tokens K` | unset | Deprecated alias for the DeepSeek V4 MTP draft-token count. |

### Feature Flag Semantics

Chunked prefill breaks long prompts into scheduler-visible chunks when a prompt exceeds `--long-prefill-token-threshold`. `--no-enable-chunked-prefill` disables that scheduler path.

Prefix caching reuses KV cache state for repeated prompt prefixes when the model executor supports it. The flag is enabled by default, but model-specific decoding modes may disable caching or require an explicit choice; consult the model guide.

`--speculative-config` selects a model-supported decoding method and its parameters. For DeepSeek V4, see its [MTP](../models/deepseek-v4/mtp.md#8-device-dpep-serving) and [DSpark](../models/deepseek-v4/dspark.md) guides for supported values and constraints. The deprecated `--num-speculative-tokens` flag remains a DeepSeek V4 MTP compatibility alias.

For DeepSeek V4.1 Flash on A5, use
`--speculative-config '{"method":"dspark","num_speculative_tokens":3}'`
and set `num_speculative_tokens` (K) to an integer from 1 to 7.
Omitting the option keeps target-only decoding. The existing K=3 command
works with a legacy K=3 library. For other widths, set `PYPTO_LIB_ROOT` to
a pypto-lib checkout that lists the selected K in `DSPARK_SUPPORTED_K`.

Use the same K for CPU precompilation (`--num-speculative-tokens` on the
V4.1 precompile command), prefill and decode. Configure K on both PD
workers. The cache handoff checks layout compatibility and cannot
distinguish different nonzero K values. Each worker sets
`PYPTO_V41_DSPARK_K` before importing the model. If supplied,
`PYPTO_V41_DECODE_SEQ` must equal K + 1. Empty environment values are
ignored. Conflicting settings raise an error. Restart workers and use
separate graph artifacts when changing K. At 16 requests per rank,
verification reserves 16 × (K + 1) rows, from 32 to 128.


## Profiling Arguments

| Argument | Default | Description |
| --- | --- | --- |
| `--profile` | off | Enable `/start_profile` and `/stop_profile`, or profile the offline generation window. |
| `--profile-output PATH` | `./profile_out` | Profile output directory or JSON path. |
| `--profile-level LEVELS` | `e2e,kernel` | Comma-separated profile levels. |
| `--servingbench-trace [N]` | off | Enable the in-memory ServingBench ring, expose `/pd_diag/v1/lines`, and export the earliest `N` distinct logical requests (all when omitted) at graceful shutdown under `profile_out/servingbench/`. Applies to HTTP mixed and offline generation, and to PD `--pd-role prefill` / `--pd-role decode` servers; the Router has its own flag. |

`--servingbench-trace` does not require `--profile` and does not start the
separate profiling recorder. A missing count exports all retained requests from
the original ring; a positive count selects requests by entry order and keeps
all retained events of each selected logical request. With neither
`--servingbench-trace` nor `PYPTO_SERVING_PD_DIAG=1`, behavior and performance
are unchanged. `PYPTO_SERVING_PD_DIAG=1` alone exposes `/pd_diag/v1/lines` and
collects diagnostics without writing a trace file; `--servingbench-trace` also
opens the route and writes the trace on orderly shutdown (including SIGINT or
SIGTERM). See [ServingBench request
diagnostics](../user-guide/pd-disaggregation.md#servingbench-request-diagnostics)
for selection, metadata, shutdown and PD alignment rules.

## Help Output

Use the installed command's help output as the source of truth for the exact arguments available in the active package:

```bash
pypto-serving --help
```
