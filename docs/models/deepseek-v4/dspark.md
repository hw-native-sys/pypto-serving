# DeepSeek V4 DSpark Deployment

DSpark serves the converted DeepSeek V4 Flash W8A8 checkpoint with TP4 groups. It supports target-only greedy decoding (`K=0`) and speculative decoding with `K=5` or `K=7`. The 16-device configuration below uses `--dp 4 --ep 16 --tp 4`; an eight-device configuration uses `--dp 2 --ep 8 --tp 4`. Each configuration needs exactly as many device IDs as its `--ep` value.

See the [validated component versions (JSON)](../../compatibility.json) for
DSpark on Ascend A2/A3. Entries are listed by verification date, newest first,
and kept for at most one month.

## Prepare the Checkpoint

Use the same [checkpoint conversion](mtp.md#checkpoint-conversion) as the eight-device MTP path. Set `--block-size 32` for DSpark. The CLI validates the topology and caps `--max-num-seqs` at 16 times the device count (256 on 16 devices, 128 on eight). `--max-model-len` cannot exceed 1,048,576 or the checkpoint's `max_position_embeddings`. DSpark currently supports greedy sampling only, so use `temperature: 0`.

Serving configures Lib's Decode group batch before importing kernels: B=16 at
TP1 and B=64 at TP4. The verification width is S=K+1: six positions for K5,
eight for K7. Decode and LM-head use 16*S rows per owner; bootstrap retains
the full 128-token history independently. Sampling keeps its physical
eight-column stride. Independent LM-head TP shards the vocabulary and does
not divide the owner capacity again.
Target-only execution uses the eight-position target ABI.

## Optional Prepacked Target Weights

Build a DSpark sidecar once on the host for each checkpoint and EP/TP layout.
Use a dedicated output directory with room for the target hidden-layer weights
and run the tool on a host with enough memory to stage those weights.

```bash
pypto-prepack-deepseek-dspark /path/to/dsv4-flash-w8a8 \
  --ranks 16 --tp 4 --output /path/to/packed/dspark-ep16-tp4.safetensors
export PYPTO_DSPARK_PREPACKED_WEIGHTS=/path/to/packed/dspark-ep16-tp4.safetensors
```

Match `--ranks` and `--tp` to the Serving `--ep` and `--tp` values. The example
matches the 16-device server below. The file includes the stacked target
weights and the prefill-specific layouts. The embedding, LM head and drafter
are still loaded from the checkpoint. Serving validates the sidecar and maps it
read-only with shared pages for device upload. A missing or incompatible
sidecar falls back to loading from the checkpoint. With EPLB enabled, Serving
packs online using its configured expert placement. An unset
`PYPTO_DSPARK_PREPACKED_WEIGHTS` uses the checkpoint directly. Keep the sidecar
immutable while it is mapped by a serving process.

The startup log reports sampled file-page residency. A valid cold file can be
used, with file I/O occurring as its pages are read during upload. Kernel
compilation follows the usual startup configuration.

To use shared host allocations for the three routed expert weight matrices
when packing online, set `PYPTO_DSPARK_SHARED_EXPERT_WEIGHTS=1` independently.

## Optional Parallel Checkpoint Packing

Set `PYPTO_DSPARK_PACK_WORKERS=2` or `4` to pack target layers concurrently
on CPU. The first layer defines the layout. Workers fill separate slices of
the same weight banks and finish before device workers start. Unset the
variable or set it to `1` to restore serial packing (the default). Other
values are rejected before packing. A valid prepacked sidecar bypasses
packing, and custom expert placement keeps the serial policy.

Start with two workers only if the host has spare memory and I/O bandwidth.
Each active layer can require several GiB of temporary storage. More workers
can slow startup under memory pressure. The staging pool temporarily sets
the process-wide PyTorch thread count to one. This setting does not enable
shared expert allocations or change the drafter or device upload policy.

## Start the Server

```bash
pypto-serving \
  --model /path/to/dsv4-flash-w8a8 \
  --served-model-name dsv4-flash-w8a8 \
  --platform a2a3 \
  --devices 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
  --dp 4 --ep 16 --tp 4 \
  --block-size 32 --max-model-len 1024 --max-num-seqs 8 \
  --max-num-batched-tokens 8192 --long-prefill-token-threshold 128 \
  --speculative-config '{"method":"dspark","num_speculative_tokens":0}' \
  --no-enable-prefix-caching \
  --ring-heap 2147483648,2147483648,4294967296,8589934592 \
  --port 8000
```

DSpark defaults to `tensormap_and_ringbuffer`. Select PROGRAM HBG with
`--chip-runtime host_build_graph` and set `PYPTO_LIB_ROOT` to a Lib checkout
with DSpark PROGRAM HBG support. The kernels must expose
`HBG_PROGRAM_CONTEXT_LIMIT` and accept `embedding` as the first prefill input.
[PyPTO Lib revision ee39a8c68](https://github.com/hw-native-sys/pypto-lib/commit/ee39a8c689c92cc15ad21e5714b2c2e40e01d267)
supports this interface. Use TMR for DSpark with Lib revision `7faccdaf6`.

The eight-device K7 configuration uses
`--dp 2 --ep 8 --tp 4 --max-model-len 256 --max-num-seqs 4` and
`--max-num-batched-tokens 128` with chunked prefill and async scheduling
disabled. HBG defaults to an 8 GiB heap on ring 0 and a task window of
65,536. Omit the example's explicit heap to use these defaults.

Set `num_speculative_tokens` to `5` or `7` to enable the DSpark speculative chain. K is fixed when the instance starts. Both use the checkpoint's three MTP layers and matching `dspark_target_layer_ids`, `dspark_noise_token_id`, and `dspark_markov_rank` metadata. `--enable-prefix-caching` supports target-only and speculative decoding. Cached prefixes are aligned to 128 source tokens; speculative decoding keeps at least 128 trailing tokens for drafter reconstruction, so a prompt needs at least 256 tokens for its first possible hit. K=0 needs at least 129 tokens. See [Tool Calling](../../user-guide/tool-calling.md) for the client workflow and [Constrained Tool Deployment](tool-constraints.md) for the structural setup.

The checkpoint cadence is controlled by `--prefix-cache-retention-interval`
(default 8192), independently of the Prefill chunk. Positive intervals must
align to 128 source tokens; zero keeps replay/shared boundaries only. Prefill
balances the remaining cache budget between history and checkpoint windows
after reserving live/in-flight pages and one maximum-context history. Decode
retains its history-first budget policy. Checkpoints remain safely evictable.
Explicit `--ring-heap` values apply to all DSpark profiles and worker prewarm,
including speculative bootstrap; available capacity still requires validation
at the intended context and batch sizes.

## Prefill/Decode Disaggregation

Before launching P and D, copy and update the shared PD configuration (replacing
the placeholder host addresses) and start the Router as described in
[Prefill/decode disaggregation](../../user-guide/pd-disaggregation.md#configure-and-start).

```bash
pypto-serving \
  --model /path/to/dsv4-flash-dspark-w8a8 --served-model-name dsv4 \
  --backend npu --platform a2a3 \
  --devices 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
  --dp 4 --ep 16 --tp 4 --block-size 32 \
  --max-model-len 655360 --max-num-batched-tokens 8192 \
  --long-prefill-token-threshold 8192 \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7}' \
  --ring-heap 1073741824,1073741824,1073741824,1073741824 \
  --generate-config '{"max_new_tokens":131072,"temperature":0}' \
  --pd-config examples/pd.json --pd-role prefill --host 0.0.0.0 --port 8000
```

Use `--pd-role decode` on D; both launchers specify the chosen K, while P internally runs target-only prefill. Set `num_speculative_tokens` to `5` for K5 or retain `7` for K7. D can use `--max-num-batched-tokens 2048` while P keeps 8192. D plans rolling KV from the smaller of its token budget and 8192, and ignores `--long-prefill-token-threshold`; continuation-state rings are budgeted separately. D verifies K+1 positions per request and does not run a local Prefill. The global scheduling budget does not force a batch to fill it.

The context limit covers **prompt plus output**: 655360 allows a 524288-token prompt plus 131072 generated tokens, subject to actual device memory. Configuring this limit is not a full-length validation.

Each node chooses its own attention `--tp`, with `--dp = --ep / --tp`.
The vocabulary head uses independent `--lm-head-tp` (default 4, retaining NZ).
For example, keep P at `--dp 4 --tp 4 --ep 16` and set D to
`--dp 16 --tp 1 --ep 16 --lm-head-tp 4`; no PD JSON mode changes are needed.
Without PD, Prefill and Decode share the same local topology.
Smaller attention TP does not multiply batch capacity: every rank still owns
16 decode request slots. The Lib group ABI is `16 * attention TP`: 16 requests
at TP1 and 64 at TP4. Padding to that shape does not create extra owner slots.

The historical topology and context checks below do not qualify every later revision.

Historical real-weight K7 validation covers ordinary DP4TP4, homogeneous PD DP4TP4,
and asymmetric P DP4TP4 to D DP16TP1 with head TP4 and prefix caching enabled.
It includes cache/state replay, rolling boundaries, cancellation, streaming
and non-streaming APIs, and inputs through 1048320 tokens. Legal input/output
boundaries of 1048575+1 and 1048560+16 are also covered. Other layouts and
capacity/concurrency combinations require their own validation. These historical
checks apply to their tested snapshots; consult the [DDR offload PR validation](https://github.com/hw-native-sys/pypto-serving/pull/319) for candidate-specific
topologies, revisions and limits. Repeat
compilation and hardware validation after SDK or model-kernel changes.

P restores only complete history KV, ori and recurrent-state checkpoints.
The periodic cadence comes from `--prefix-cache-retention-interval` (default
8192 tokens), independently of the effective Prefill chunk. Positive intervals
must align to 128 tokens; zero retains replay/shared boundaries only. Chunk size
determines which boundaries a dispatch crosses, while available KV/state pages
limit which complete checkpoints can be retained. Request replay and discovered
shared boundaries are also candidates. An unseen branch
may replay from an earlier checkpoint before materializing its shared boundary
for later requests. These pages use the existing cache pools and snapshot/COW
lifetime rules; retention remains bounded by available capacity.

## Expert Load Balancing

Add these options to a DSpark server using TP4/EP8 or TP4/EP16:

```bash
--enable-eplb \
--eplb-config '{"num_redundant_experts":16,"max_migration_bytes":17179869184}'
```

EPLB preserves logical expert routing and places expert replicas in fixed physical
slots. The logical expert count plus `num_redundant_experts` must divide evenly
across EP ranks. Redundant slots consume additional device memory. Set
`max_migration_bytes` to an explicit positive per-rebalance transfer budget;
the example permits up to 16 GiB and is not a recommended memory sizing value.

By default, EPLB collects decode loads over a 128-step window and considers
rebalancing every 1024 collected steps, allowing every candidate layer that fits
the gain and migration-byte budgets in one rebalance, with a minimum relative
gain of 0.05. `--eplb-config` accepts these operator fields: `num_redundant_experts`,
`window_size`, `step_interval`, `max_migration_bytes`, `load_collection_phase`
(`prefill` or `decode`), `min_relative_gain`, and `policy` (`temporal_greedy`
or `cumulative_greedy`). Sampling stride, layer budgets, cooldowns and safety
ceilings are internal defaults and are not part of the public configuration.
Drafter balancing is unsupported. PD roles independently select prefill or
decode loads; D also supports TP1 with independent head TP4; see [PD EPLB](../../developer-guide/pd-eplb.md#role-and-topology-policy).

Maintenance waits at most one second for compute outputs and conflicting DMA to
settle before postponing a candidate; cooldowns default to 30 seconds and
samples older than 60 seconds are discarded. A measured pause-cost estimate is
compared with predicted savings over 1024 steps, with a 1.25x margin. The
estimate uses dispatch wall time and load-balance gain as proxies, not a
guarantee of kernel or end-to-end acceleration. Candidate layers are ordered by
predicted gain per migrated byte, because the maintenance pause grows with the
payload. An internal cap can freeze the learned placement after a fixed number
of rebalances; the default is unlimited.

The first real migration allocates the transfer program's static `gm_sm`
workspace (roughly 2.5 GiB per decode rank and above 4.4 GiB per prefill rank
for EP16 W8A8). Five GiB per rank is subtracted from the KV-cache budget while
migrations are enabled so that allocation cannot fail after the cache exists;
the internal default is sized for these layouts. A hard internal ceiling of 12
applied maintenance pauses per rank per minute, independent of the policy
cooldown, bounds the failure mode seen under extreme migration rates.

For high-throughput PD deployments, use a value-oriented policy: a whole-layer
`max_migration_bytes` (for example 16 GiB), `min_relative_gain` 0.01 (the
default 0.05 rejects the small gains an evenly loaded deployment offers),
`step_interval` 1024, and `num_redundant_experts` 16 so hot experts can be
replicated. EPLB pays off when expert routing is concentrated; a uniform
random workload leaves little headroom, so validate the settings against the
deployment's own load.

A migrated layer is skipped for a few subsequent rebalance opportunities (two
by default) so sampling noise cannot re-migrate the same layer every window.

The initial placement keeps one base copy of every expert and spreads the
redundant copies across ranks. The default first rebalance uses the same
all-layer policy as later rebalances and still respects `max_migration_bytes`.
Set the internal `max_layers_per_rebalance` or `first_rebalance_layers` tuning
fields when a deployment needs a smaller maintenance unit.
Prefill dispatches are far rarer than
decode dispatches, so a prefill executor with a long `step_interval` may
collect only one plan during a short run; use a shorter interval for prefill or
enable EPLB only on decode.

Serving and pypto-lib must both include the matching EPLB ABI. Maintenance drains
in-flight outputs before migrating expert weights and scales, then publishes the
new placement. A failed installation stops subsequent compute on that executor.

In a two-node EP16 W8A8 benchmark with TP4/DP4, K7 and 64 concurrent requests,
Decode moved 238.43 GB across 43 layers under a 275 GiB migration budget.
Planning took 3.235 s in the background. The maintenance pause lasted 2.923 s,
including 2.633 s for weight transfer and 0.096 s to drain outputs.
Each run replayed two batches of 512 requests with 128 input and 128 output
tokens per request. The full-layer run delivered 333.23 and 320.92 output
tokens/s, with one migration in the second batch. The fixed-layout EPLB
control delivered 349.76 and 336.62 output tokens/s. Each configuration ran
once. The throughput difference before migration limits what these measurements
can establish about the effect of the new layout.

### PD EPLB

For example, add the following options to the appropriate node command:

```bash
# P: extra expert slots, Prefill-only load collection.
--enable-eplb --eplb-config '{"num_redundant_experts":8,"max_migration_bytes":17179869184}'

# D: pure rearrangement, Decode-only load collection.
--enable-eplb --eplb-config '{"num_redundant_experts":0,"max_migration_bytes":8589934592}'
```

These examples require EP8 on P. At EP16, a nonzero redundant count must also
be divisible by 16.

By default the planner uses the last 128 successful selected steps in each
interval of 1,024. The executor skips device counter writes and host readback
when a submitted step is guaranteed to fall outside that window, including
when earlier in-flight steps fail. Set `PYPTO_SERVING_EPLB_TRACE_STEPS=1` on
the measured node to log per-dispatch reclaim time and rank load for every
selected sample. Use the same trace setting on both sides of a timing comparison.

A bounded local integration driver allocates two EP8 groups from sixteen task
submit devices and defaults to P TP4 / D TP1. Use `--decode-tp 4` for the
homogeneous layout, or `--ep-size 16` with 32 allocated devices for two EP16 groups. It records node logs, descriptors, responses, layout generations,
and request wall times. Supply the normal source-built PD environment and run:

```bash
task-submit --device auto --device-num 16 --max-time 0 --timeout 0 --run \
  'python examples/pd_eplb_check.py --devices "$TASK_DEVICE" \
    --model /path/to/dsv4-flash-dspark-w8a8 --output /tmp/pd-eplb-check'
```

The default modes are disabled, P-only, D-only and both; later modes compare
responses with the disabled baseline. `--modes both` runs only the combined check.
The optional `frozen` mode stops after one learned placement on each node; this
is a one-rebalance control, not an all-layer optimized layout. The driver uses
aggressive windows and intervals to exercise maintenance, not production tuning
parameters. Request wall times are diagnostics rather than a TTFT/TPOT benchmark.
Full performance acceptance requires production traffic and includes maintenance
pauses, handoff time, TTFT, TPOT tails, throughput and memory peaks.

To reuse nodes on separate hosts, supply their URLs, shared PD configuration,
and readable node logs. This mode starts only a Router and leaves both model
processes running when the check finishes:

```bash
python examples/pd_eplb_check.py \
  --prefill-url http://PREFILL_HOST:19111 --decode-url http://DECODE_HOST:19112 \
  --pd-config /shared/pd.json \
  --prefill-log /shared/prefill.log --decode-log /shared/decode.log \
  --modes both --ep-size 16 --decode-tp 1 \
  --requests 24 --concurrency 2 --exercise-lifecycle --collect-metrics \
  --startup-timeout 7200 --output /shared/pd-eplb-check
```

The mode must match the existing nodes' configuration; the driver does not
change it. Generation requirements count commits during this check, excluding
older log entries. Use a fresh output directory for each run. Add
`--reference-responses /shared/disabled/responses.json` to compare with a prior
disabled run using the same prompts, token limit, model and sampling settings.
`--exercise-lifecycle` checks streamed output, disconnect after the first
nonempty chunk, source-pin/destination-reservation retirement, and recovery.
Stream records include client TTFT and mean time per output token using the
server's completion-token count. They also include arrival times for every
nonempty chunk. With the Decode log, the replay matches request IDs and chunk
positions to report stream gaps that overlap a maintenance pause. Each host
uses its own monotonic clock. K7 can emit several tokens per chunk. Latency summaries include
sample counts, means and nearest-rank p50/p95/p99; TPOT percentiles summarize
request means. The throughput field covers
the main request loop, excluding startup and the cancellation/recovery probe.
Optional metrics snapshots preserve the nodes' acceptance and latency counters;
their cumulative values must be compared as deltas. Retain PD handoff logs and
EPLB maintenance logs alongside the client results for a performance comparison.

## Verify

```bash
curl --noproxy '*' http://127.0.0.1:8000/health
curl --noproxy '*' http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"dsv4-flash-w8a8","prompt":"Huawei is","max_tokens":32,"temperature":0}'
```

For the cache layout, kernel dispatch, and drafter state behind these options, see [DSpark Internals](dspark-internals.md).

## Data-parallel load balancing

Use `--enable-dplb` for KV-aware grouped KV-cache admission, at either K=0
or K=7. The default preserves request-count balancing with rotating ties;
`--no-enable-dplb` explicitly selects that default.

The policy follows the published [DeepInfer DPLB design](https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md#data-parallel-load-balancing):
it tracks active request count and logical KV length per TP group. A prompt
longer than the average active sequence goes to the feasible group with the
smallest total KV length. Shorter prompts go to the group with the fewest
requests, breaking ties toward larger KV length. Exact ties rotate. An empty
system starts with balanced request counts.

Admission counts the complete prompt even during chunked prefill. Decode
updates the length as the cache grows, and completion, cancellation or
preemption removes the request's load. Requests keep their assigned group
throughout execution, including DSpark's speculative state. Physical page
capacity always constrains admission.

Prefix cache remains local to each group: the longest reusable prefix wins,
with DPLB resolving equally long hits. This preserves zero-copy cache reuse;
it does not implement DeepInfer's shared external KV storage, cross-group
migration, prefill quota model or production multi-instance routing.

In PD mode, `--enable-dplb` keeps Prefill continuations first and can defer a
cold start when a busy partition can soon reuse enough prefix to finish in
one chunk. Decode uses confirmed Prefill progress to estimate pressure from
future receivers. Physical pages and request slots account for every reservation.
See [PD load balancing](../../user-guide/pd-disaggregation.md#load-balancing).
