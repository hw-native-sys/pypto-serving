# Prefill/decode disaggregation

PD is opt-in. Without `--pd-role`, Serving does not load PD or Mooncake, create transfer services, or read the PD configuration. Prefix caching remains enabled by default in both modes.

## Requirements

P and D require identical model weights and compatible cache layouts. The DeepSeek V4 Flash DSpark adapter supports K5/K7 with greedy sampling. The DeepSeek V4.1 A3 adapter runs target-only and DSpark K5 generation on two 16-device nodes (symmetric TP4/DP4 or asymmetric TP4/DP4 Prefill to TP1/DP16 Decode). Greedy generation has been verified against mixed serving. Temperature and top-p sampling run on device, while host-only controls such as grammar constraints and stop-token masks fall back to host logits. The A5 path uses Fabric V2 with the configuration below. Use Serving's pinned PyPTO-Lib, which includes independent-head support from [Lib PR #1542](https://github.com/hw-native-sys/pypto-lib/pull/1542) and the matching checkpoint-publication ABI from [Lib PR #1707](https://github.com/hw-native-sys/pypto-lib/pull/1707).

Use matching upstream PyPTO/Simpler builds with leased VMM Buffer exports (PyPTO #3397 and Simpler #3101). PyPTO must expose `alloc_tensor(exportable=True)`, `export_buffer`, and `release_export`; Simpler supplies `BufferMapping`. The Mooncake path uses the released SDK interfaces. `RunConfig` must support explicit `backend_type` and `execution_mode` fields.

Control protocol version 4 adds source/destination write admission for EPLB maintenance and separates the common replicated-page data contract from each node's local rank groups. All participants must use the same protocol version; older schemas are rejected. Every destination cache replica selects a complete source replica from the request's Prefill partition. Page/ring formats must remain compatible: this is replica mapping, not a general sharded-layout conversion.

Follow the SDK's normal source-build instructions with its matching runtime pin and required PTOAS version. The native Buffer integration requires PTOAS 0.74 with its matching SDK pin. Keep runtime revision checks enabled; a binary copied from another checkout is not a matching source installation.

The PD Router connects directly to configured node endpoints, ignoring ambient
HTTP proxy variables for its node clients. Health, generation and cancellation
must all reach the same internal nodes.

Install `python -m pip install -e '.[pd]'` in each environment. The Router only needs this extra, not PyPTO, model weights, or NPUs. Optional constrained tools use the ordinary [XGrammar deployment requirements](../models/deepseek-v4/tool-constraints.md).

On A3, use the same `pd.provider` on the Router, P and D.
[Mooncake](#mooncake-on-a3) is the default. If P and D share a SuperPoD,
you can choose [native HCCS](#native-hccs-on-a3) and skip the Mooncake
installation and RoCE setup below.

### Mooncake on A3

Mooncake model nodes require Linux Python with `os.pidfd_open` and a Mooncake Ascend build that supports `register_memory(address, extent, "npu")`. Startup checks the binding before loading weights. [Mooncake #2191](https://github.com/kvcache-ai/Mooncake/pull/2191)

Each rank has an independent transfer process and ACL context. It imports leased buffers on the same host and registers its own mapped addresses with Mooncake before the first transfer. Shared native buffers (such as V4.1 A3's combined C2A/C1A pools) are exported once per buffer and registered by aligned sub-region offset. The compute Worker retains allocation ownership; registration never exposes its process-local pointer to another process. Adding regions after a peer connection is established is not supported. Mooncake transfers registered native cache regions directly between devices without host bounce copies. Deploy on a trusted network: internal control endpoints are not authenticated.

On RoCE hosts, set these variables on both model nodes before starting Serving or loading the SDK.

```bash
export HCCL_INTRA_ROCE_ENABLE=1
export HCCL_HOST_SOCKET_PORT_RANGE=auto
export HCCL_NPU_SOCKET_PORT_RANGE=auto
```

Automatic HCCL ports let the compute communicator coexist with the AscendDirect transfer process on each device. AscendDirect can use a rank-table device port, so check the actual listeners and complete a P-to-D request before sending production traffic. Buffer export and mapping are independent of the network transport.

### Native HCCS on A3

Set `"provider": "hccs"` in the shared `pd` configuration on the Router, P and D.
Both model nodes need Linux with `pidfd_open`, matching PyPTO and Simpler builds
that export Fabric V2 buffers, and devices in one SuperPoD. IPC-only allocations
and cross-pod imports are rejected.

At startup each HCCS node builds a small Host extension once and shares it
with its local workers. Use a C++17 compiler (`CXX`, default `g++`), Python
development headers, PyTorch with its bundled pybind11 headers and an
executable `TMPDIR`. For a prebuilt extension, set `PYPTO_PD_HCCS_LIBRARY`
to the absolute path of a trusted `_pd_hccs.so` built from the same Serving
revision for the same Python ABI and architecture.

Set `PYPTO_PD_HCCS_TLS_DIR` on each model node to a private directory containing
`ca.pem`, `cert.pem` and `key.pem`. Use a dedicated CA and a separate node
certificate valid for TLS 1.3 client and server authentication, with the exact
configured host in its DNS or IP SAN. Open both control ports in both
directions. The Router needs no keys. Keep HTTP endpoints on a trusted network.

Before the first handoff on a control session, P verifies every legal rank pair
with a 64-byte write into dedicated scratch. P data processes import D allocations
on demand and reuse the mappings across requests. Each sender waits for its own
ACL stream before confirming a write. Local DDR copies hold separate leases.
D may restore its prefix while P writes the remaining pages. Decode waits for both.

Different Decode endpoints can connect concurrently. Reconnecting to the same
endpoint requires the sender to confirm that the previous mappings are gone
before Decode can reuse an outstanding probe permit. An interrupted handshake
alone never frees the permit. Established sessions reuse their mappings.

The transfer plan orders physical page pairs together. Adjacent ranges merge
only when both addresses advance by the full preceding length. A partial
page contributes only its valid rows. The `transfer.submit` log reports
`segments` after merging and before any strided ACL grouping.

Drain requests, then stop Router, P and D. D retains its exports until P confirms
unmapping, even on a broken control connection. A timeout does not prove completion.
Do not retry an uncertain write through another provider.

If a probe fails before any uncertain write, P detaches all participating
ranks before asking D to return the probe permit. If a drained P cannot
deliver its final unmap acknowledgement, it saves a receipt under
`$XDG_STATE_HOME/pypto-serving/hccs` (default `~/.local/state/pypto-serving/hccs`).
Keep this private directory writable and persistent across P restarts.
On restart P settles this receipt with D before borrowing a new registry.
If that acknowledgement is lost, the same receipt survives another restart.
It covers only the recorded pair of boots and registries and contains no
addresses or Fabric handles.

## DeepSeek V4.1 Flash on A3

Use an Ascend `W8A8_DYNAMIC` DeepSeek V4.1 checkpoint (I8 or BF16 Q-A/KV) with
Serving's `pypto-lib` submodule (`models/deepseek_v4_1_flash_w8a8`). The example uses
TP4, DP4 and EP16 on 16 devices per node. For TP1 Decode use `--tp 1 --dp 16`
on D. Configure [Mooncake](#mooncake-on-a3) or [native HCCS](#native-hccs-on-a3)
on both hosts, using a shared PD configuration with one Prefill replica and
one Decode replica. On each host, set `PD_ROLE` to its configured role and
`PD_PORT` to the matching port.

```bash
task-submit --device auto --device-num 16 --run \
  'pypto-serving --model "$MODEL_DIR" --platform a2a3 --devices "$TASK_DEVICE" \
     --tp 4 --dp 4 --ep 16 --pd-config "$PD_CONFIG" --pd-role "$PD_ROLE" \
     --host 0.0.0.0 --port "$PD_PORT" --max-model-len 8192 --max-num-seqs 16 \
     --max-num-batched-tokens 4096 --async-scheduling'
```

Export the variables used in the command before submitting the job. Each role
compiles only its own L3 phase (`l3_prefill_fwd` or `l3_decode_fwd`) through
PyPTO's persistent JIT cache (`PYPTO_CACHE=1` / `PYPTO_CACHE_DIR`), or you can
precompile on CPU via `python -m pypto_serving.model.deepseek_v41_a3.precompile`.
Start the Router with the same PD configuration.

Native cache pages hold 128 stored rows: 256 source tokens for C2A (`ratio=2`)
and 128 source tokens for C1A and SWA (`ratio=1`). Prefix reuse covers C2A and
C1A at 256-token alignment. On the final chunk, P also hands off the rolling
window, recurrent state (`STATE_CAPACITY=8`), and draft KV for K5. The first token travels
with the handoff metadata. Both providers share the same native cache layout. Greedy requests read device
`sampled_ids` directly; stochastic requests fall back to host logits. D rebuilds the request's Engram history and continues
decoding with 2-slot ping-pong pipelining. Use `--no-async-scheduling` on both
nodes for a synchronous run.

## Expert load balancing

See the [PD EPLB design assessment](../developer-guide/pd-eplb.md) for the
maintenance transaction, capacity policy and remaining acceptance gates.

DSpark PD nodes can independently enable `--enable-eplb` and configure
`--eplb-config`. Enabled P nodes use TP4 with EP8 or EP16. Enabled D nodes use TP1 or TP4
with EP8 or EP16, retaining independent LM-head TP4. Both
launchers still specify K7: P internally runs target-only Prefill, while D uses
K7 Decode and its existing bootstrap. Drafter experts keep their fixed layout.

For example, add the following options to the appropriate node command:

```bash
# P: extra expert slots, Prefill-only load collection.
--enable-eplb --eplb-config '{"num_redundant_experts":8,"max_migration_bytes":17179869184}'

# D: pure rearrangement, Decode-only load collection.
--enable-eplb --eplb-config '{"num_redundant_experts":0,"max_migration_bytes":8589934592}'
```

These examples require EP8 on P. At EP16, a nonzero redundant count must also
be divisible by 16. Omitted `load_collection_phase` resolves from the role;
an explicit conflicting phase is rejected. Bootstrap does not contribute to D's
normal Decode load window. Budgets, windows and generation counters remain local
to each node. The common model/cache contract contains no expert placement or
EPLB generation, and maintenance keeps registered cache/hidden backing stable.

By default the planner uses the last 128 successful selected steps in each
interval of 1,024. The executor skips device counter writes and host readback
when a submitted step is guaranteed to fall outside that window, including
when earlier in-flight steps fail. Set `PYPTO_SERVING_EPLB_TRACE_STEPS=1` on
the measured node to log per-dispatch reclaim time and rank load for every
selected sample. Use the same trace setting on both sides of a timing comparison.

Every native transfer now reserves a source permit before destination plan
admission. The destination closes admission during maintenance and returns a
retry response without authorizing a write. P returns its source permit before
retrying. Already accepted writes continue through the independent progress
channel on both roles. Destination permits retire only on validated completion
or confirmed source stop; disconnects, timeouts and unknown native completion do
not retire them. This covers incoming writes from every connected Prefill node.

Maintenance drains local compute/reclaim, then holds exclusive DMA admission
through expert migration and mapping publication. The wait budget and cooldown
are described in [DSpark deployment](../models/deepseek-v4/dspark.md#expert-load-balancing).
Timeout before installation postpones the candidate. Installation failures stop
new compute and DMA admission and make the engine unhealthy; confirmed cleanup
remains available. Unknown transfers retain their existing pin/quarantine rules.
This implementation serializes migration with KV DMA; it does not claim safe or
profitable overlap of these two operations.

Reserve additional HBM for expert replicas, maintenance receive windows, rings,
provider resources and bootstrap buffers before sizing cache capacity. Resident
expert tables and maintenance windows are prepared before the cache free-memory
snapshot. Do not borrow space from registered or leased cache allocations.
The current implementation retains the existing provider and owner-service APIs.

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

TP1 kernel ABI and host lifecycle tests cover the asymmetric configuration.
Physical dual-node EPLB acceptance remains in progress; a passing host test or
available launch option does not establish end-to-end correctness or speedup.

## DeepSeek V4.1 Flash on Ascend A5

Use separate Prefill and Decode hosts in the same SuperPoD and set
`"provider": "fabric_v2"` in the shared PD configuration. Each instance
uses TP1 with matching DP and EP sizes of 4 or 8. Both greedy and
stochastic (`temperature`, `top_p`) sampling are supported on device
(default `temperature: 1.0`, `top_p: 1.0`; `top_k` is rejected). Use the
same speculative configuration on both nodes.

Compute ranks own the exportable Fabric V2 pools. A data process on each
Prefill device imports both windows into its ACL context and issues
synchronous device-to-device copies in slices of up to 512 KiB.
Prefill can schedule further chunks while the data process copies.
Decode starts after native completion of the final chunk and state commit.

Build the Fabric mapping and copy helper on each host before allocating devices.
Use matching A5 CANN, PyPTO, Simpler and PTOAS builds with the V4.1
[Engram ABI](https://github.com/hw-native-sys/pypto/pull/3582) and
[Indexer support](https://github.com/hw-native-sys/pypto/pull/3611).
PD also needs the per-rank service hooks proposed in [PyPTO #3545](https://github.com/hw-native-sys/pypto/pull/3545)
and [Simpler #3231](https://github.com/hw-native-sys/simpler/pull/3231).
The compute rank must also allocate and release its own exportable Fabric V2
cache. [Simpler #3104](https://github.com/hw-native-sys/simpler/issues/3104)
tracks the A5 VMM allocation lifecycle.

The stock A5 CI pins lack these hooks. The example overlay expects the
Simpler chip service code from #3231 and a compatible PyPTO revision that
still needs the service factory argument. It patches a private SDK copy
and stops if the source layout differs.

```bash
export PYPTO_A5_PD_FABRIC_BUILD="$PWD/build/a5-fabric"
python examples/a5_pd/prepare_fabric.py "$PYPTO_A5_PD_FABRIC_BUILD"
python examples/a5_pd/prepare_sdk_overlay.py "$PWD/build/a5-fabric-sdk"
export PYTHONPATH="$PWD/build/a5-fabric-sdk${PYTHONPATH:+:$PYTHONPATH}"
export HCCL_HOST_SOCKET_PORT_RANGE=auto
export HCCL_NPU_SOCKET_PORT_RANGE=auto
```

Start Prefill with four assigned devices.

```bash
pypto-serving \
  --model /path/to/deepseek-v4.1-flash --served-model-name dsv41 \
  --backend npu --platform a5 --devices 0,1,2,3 \
  --dp 4 --tp 1 --ep 4 --block-size 128 --max-num-seqs 8 \
  --max-model-len 8320 --max-num-batched-tokens 4096 \
  --enable-chunked-prefill --no-enable-prefix-caching \
  --pd-config pd-a5.json --pd-role prefill --host 0.0.0.0 --port 8000
```

On the Decode host, use `--pd-role decode` and its configured port. For eight
devices, use `--dp 8 --ep 8` and the assigned devices. Start the Router with the
same file. After draining, stop the Router, Prefill, then Decode.

The example runs with prefix caching disabled. To use DDR on either model node,
replace `--no-enable-prefix-caching` with `--enable-prefix-caching` and set a
positive `--kv-offload-bytes` budget. To extend either node's cache to SSD, follow
the [cache offload guide](kv-cache-offload.md#local-ssd-tier-for-a5-v41).

For DSpark K3, add `--speculative-config '{"method":"dspark","num_speculative_tokens":3}'`
to both model commands. Prefill sends the private draft window in the final
transfer. Decode initializes its local draft state after the received cache is
confirmed, then continues with its regular proposal and verification steps.

## Configure and start

Copy [the minimal configuration](https://github.com/hw-native-sys/pypto-serving/blob/main/examples/pd.json), replace the example IPs, and use the same configuration on all processes. Each service/model has its own Router and node pools. Add replica entries with either role for multiple nodes; the policy defaults to round-robin over compatible healthy pairs. With multiple entries in one role, select the node using `--pd-node-id host:port` (or an explicit entry `name`).

On **each** model host, start one process with its appropriate role and port:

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

P and D rings may differ in length. Handoff selects the model's required logical tail and checkpoint state, then maps each page through the two local tables; D receives directly into its reservation without copying or shrinking a ring at takeover. Full-history compressed KV and index suffixes retain their normal coverage, and final request-local state/bootstrap still transfers on a full KV hit. A model-contract fingerprint checks byte layouts and the matching/state policy. Revision-specific Host and device qualification is recorded in the [DDR offload PR validation](https://github.com/hw-native-sys/pypto-serving/pull/319). The historical topology and context checks below do not qualify every later revision.

The context limit covers **prompt plus output**: 655360 allows a 524288-token prompt plus 131072 generated tokens, subject to actual device memory. Configuring this limit is not a full-length validation.

When omitted, `--max-num-seqs` defaults to **16 on P** and **72 on D**.
The value configures both the local request limit and cache-pool planning;
an explicit `--max-num-seqs N` overrides the role default. It does not reserve
every request's maximum output length or guarantee that all in-flight requests
fit in HBM. Ordinary Serving keeps its default of 16.
Use separate compilation output directories for different deployments and
topologies when setting `PYPTO_PROG_BUILD_DIR`.

Each node chooses its own attention `--tp`, with `--dp = --ep / --tp`.
The vocabulary head uses independent `--lm-head-tp` (default 4, retaining NZ).
For example, keep P at `--dp 4 --tp 4 --ep 16` and set D to
`--dp 16 --tp 1 --ep 16 --lm-head-tp 4`; no PD JSON mode changes are needed.
Without PD, Prefill and Decode share the same local topology.
Smaller attention TP does not multiply batch capacity: every rank still owns
16 decode request slots. The Lib group ABI is `16 * attention TP`: 16 requests
at TP1 and 64 at TP4. Padding to that shape does not create extra owner slots.

Historical real-weight K7 validation covers ordinary DP4TP4, homogeneous PD DP4TP4,
and asymmetric P DP4TP4 to D DP16TP1 with head TP4 and prefix caching enabled.
It includes cache/state replay, rolling boundaries, cancellation, streaming
and non-streaming APIs, and inputs through 1048320 tokens. Legal input/output
boundaries of 1048575+1 and 1048560+16 are also covered. Other layouts and
capacity/concurrency combinations require their own validation. These historical
checks apply to their tested snapshots; consult the linked PR for candidate-specific
topologies, revisions and limits. Repeat
compilation and hardware validation after SDK or model-kernel changes.

Each node independently accepts `--no-enable-prefix-caching`; all four P/D combinations are supported. No prefix mode belongs in JSON. P cache hits reduce computation; D hits reduce network traffic, independently.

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

D matches only the complete-history `cmp_c128`, `cmp_c4` and `idx` groups.
It independently receives the current request's rolling KV, final state and
bootstrap data, including when all complete history is shared. P and D hits
need not agree; the Router does not query or manage physical cache.

The common Serving Router uses `role: "prefill"` and `role: "decode"` in its `replicas` table. Entries without a role remain ordinary complete replicas. PD requires both roles and uses statically launched nodes; mixing complete replicas, PD nodes or launchable `hosts` is rejected. The Router never starts or stops these external P/D processes.

### Load balancing

Prefill gives continuations priority within the global token budget. It
selects the longest prefix that fits the current partition and KV capacity
limits. With DPLB, cold placement and equal-length prefix hits use the
logical request/KV load heuristic, with rotating exact ties. Prefill can defer
admission if one busy partition has a reusable prefix
that fits its KV capacity. The current request on that partition must be
making progress and have at most one chunk left after dispatched work.
The cache hit must leave at most one chunk of work, and immediate admission
must need more work than it can finish in the current dispatch and the next
two, accounting for any immediately usable prefix. While deferring, Prefill
admits later requests only if they can finish in the current batch and leave
a request slot available. The scheduler reassesses the decision at each
admission attempt and does not pin cache pages while waiting.

On Decode, `--enable-dplb` ranks groups by assigned request count for short
prompts and by assigned KV length for long prompts. Both include reservations
waiting for Prefill and requests restoring KV before reservation. Ties on the
primary load use imminent compute pressure. READY and IN_USE reservations
contribute fully, and CONSTRUCTING reservations contribute their confirmed
handoff fraction. Every reservation counts fully toward page and slot capacity.

Prefill prefix hits save computation. Decode prefix hits save transfer. The
D-first reservation and native write completion checks govern both policies.

Start the external Router, then wait for `/health` to report `ok`:

```bash
pypto-serving-router --replicas examples/pd.json --host 0.0.0.0 --port 8110
curl http://127.0.0.1:8110/health
curl -N http://127.0.0.1:8110/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"dsv4","messages":[{"role":"user","content":"Tell me about the Forbidden City."}],"temperature":0,"max_tokens":128,"stream":true}'
```

Completion/chat, streaming, tools and optional constraints reuse Serving's ordinary API. Invalid preparation fails before SSE headers. Later execution failures emit an explicit stream error; clients must inspect events even after HTTP 200.

HTTP and control (HTTP port + 10000 by default) must be reachable. Mooncake also needs its dynamic RPC/RoCE endpoints. Optional entry fields are `control_port` and `transfer_hostname` for a distinct data-plane address. Optional fields in the top-level `pd` section are `provider` (`mooncake` by default, `hccs` for native A3 Fabric, `fabric_v2` for DeepSeek V4.1 on A5), `policy` (currently `round_robin`), `capacity` (256 per node), `handoff_timeout` (300 seconds), `request_timeout` (3600 seconds), and `run_id`. Timeouts do not authorize reuse of possibly active memory.

`pd.prefill_waiting_window` defaults to 5, including the queue head. For grouped,
chunked Prefill, assignment uses cache capacity, prefix reuse, and committed
compute work. Assignment removes the request from the global queue. A request
that needs DDR restores its prefix asynchronously in the selected group.
Once all its KV and state are ready, it joins the tail of that group's compute
queue. An already-ready request joins the compute queue immediately.

When the global queue head cannot be placed, the scheduler can assign one
later request per round and reduces the head's remaining lookahead by one.
When the head leaves the queue, the lookahead resets. Set the window to 1 to
assign new Prefill requests in queue order.

`pd.prefill_inflight_limit` is an optional positive integer per Prefill node
in one Router. For example, set it to 32 to limit how many requests can wait
for Decode placement, queue on that Prefill node or be handed off at once.
When all eligible Prefill windows are full, requests wait in the existing
bounded admission queue before either node is bound. The Prefill HTTP task
returns its slot when it ends. Decode retains its own slot through generation,
and the nodes still require native completion before releasing memory.
Omit this setting to use only the existing per-node `pd.capacity` limit.

For V4.1 A3, Prefill replays the last 128 tokens of a nonempty prefix
hit to rebuild private sliding-window state. Hits and nonterminal chunks
end at 256-token C2A page boundaries. With an 8192-token budget, a hot
nonterminal first chunk processes 8064 rows, including the replay. This
is an approximate recovery of multi-layer state. It can change logits
relative to a cold prompt. Only the compressed history and index pages
are shared between requests. The Decode placement option
`pd.decode_prefix_balance` lets Decode trade at most one chunk of prefix
reuse for a less loaded partition at admission. It defaults to `false`.

Either A3 node can use its own [DDR history pool](kv-cache-offload.md)
with prefix caching. With DDR enabled, Decode reserves the full prompt and
immediately starts loading missing prefix pages. Prefill can write the
disjoint suffix and final private state while the LOAD runs. Decode waits
for both completions before it adopts the request. With
`pd.decode_prefix_balance`, equal prefix and load scores favor the group
that needs fewer bytes restored from DDR. For equal restore sizes, Decode
prefers the group that can reuse more in-flight LOAD bytes.

To use the V4.1 A3 W8A8 fused target MoE, set
`PYPTO_V41_A3_FUSED_MOE=1` for both Decode precompilation (`--phase decode`)
and the dedicated Decode service. The default is `0`. The enabled graph
uses NZ routed weights and supports at most 64 owned rows per rank.
The DSpark drafter retains its own ND expert weights. Prefill and mixed
workers ignore this switch. Check the Decode startup log for
`fused_moe=True packed_routed_weights=True` before benchmarking.

`pd.reservation_retry_position` sets the initial position in the Router's
Decode reservation wait queue and defaults to 5. Each temporary Decode
reservation failure moves that request one position closer to the front.
At position 1 it keeps priority until reservation, cancellation or timeout.
Set the position to 1 for immediate priority. The queue holds at most
`pd.capacity` requests and uses one `request_timeout` for admission and retries.
After that deadline, already-dispatched JSON requests still use their existing
execution timeout when Decode reservation status could not be confirmed.

`handoff_timeout` bounds individual control, transfer, and stop-confirmation operations. Waiting for the full Prefill before Decode uses `request_timeout`, so a long, progressing Prefill is not mistaken for a stalled transfer. Non-streaming JSON response headers also wait under `request_timeout`, because they follow generation; streaming setup headers retain `handoff_timeout`. Expiry still follows the normal abort and lease-retirement rules.

An SSE response whose body iterator has not started within `handoff_timeout` is
retired through the same abort and cleanup path. The guard is cancelled when
iteration begins; it does not limit the duration of an active stream.

The Router preserves its configured HTTP connect and write/pool timeouts. PD
generation reads use `pd.request_timeout` as a read-idle timeout, with a separate
response-header wait as described above. These are not an end-to-end generation
deadline. HTTP abort probes cap each HTTP phase at five seconds.

When no compatible healthy pair is available, requests can wait up to 15 seconds
for node recovery. The health poller and waiting requests share one probe round
per node. Each round tries up to three descriptor probes, capped at five seconds
each, with immediate retries after timeouts. The Router uses a healthy pair as
soon as one is available and excludes nodes reporting shutdown. A client
disconnect removes the waiting request before P/D dispatch or slot allocation.

Before response headers, Router-generated errors contain `object: "error"`, a
stable `code` and a readable `message`, with `X-PyPTO-Error-Source: router`.
Node errors retain their HTTP status, body, content type and applicable headers,
with `X-PyPTO-Error-Source: upstream`; they are not wrapped in another JSON error.
Request authorization, trace and request-id headers are forwarded to both nodes.
The Router always constructs its own PD context.

| Router error code | HTTP status | Meaning |
| --- | --- | --- |
| `capacity_exhausted` | 503 | The Router's node slots or Decode reservation wait queue are full, or the reservation wait expired. `Retry-After` suggests a delay before resubmission. |
| `no_available_backend` | 503 | No healthy compatible pair; also used for an unseen model while node discovery is incomplete. |
| `model_not_found` | 404 | Every configured node has supplied a valid descriptor and the model is unknown. |
| `invalid_request` | 400 | Invalid JSON, object or model field. Model-specific validation stays on the nodes. |
| `upstream_connection_error` | 502 | An upstream HTTP transport failed. |
| `http_pool_exhausted` | 503 | The Router's local HTTP pool could not supply a connection; this does not mark a node unhealthy. |
| `pd_operation_timeout` | 503 | A PD coordination wait or HTTP operation timed out; the message identifies the wait or HTTP failure. |
| `pd_protocol_error` | 503 | Invalid handoff confirmation or response protocol. |
| `pd_retirement_unconfirmed` | 503 | The previous reservation attempt could not be confirmed retired. |
| `router_closing` | 503 | The Router is shutting down. |
| `response_retired` | 503 | The unstarted-body guard retired the response before iteration began. After SSE headers this is a stream error. |

After SSE headers, errors remain stream events. Router-generated events keep the
existing `error.message` and `error.type` fields and add `error.code` and
`error.source`; node error events keep their original structure. Clients must
check error events: HTTP 200 and `[DONE]` alone do not prove generation succeeded.
HTTP disconnects and Router counter release do not prove native transfers stopped.

PD selection follows fixed configured P/D-pair positions, skipping unhealthy, draining, incompatible or full
nodes. Selection and counter reservation do not yield; P/D POSTs still run
concurrently. Both modes use the common Registry's per-node outstanding counts,
with one idempotent release for each admitted request. P capacity returns when its handoff task finishes, independently
of D headers or output; D capacity returns after response cleanup. The nodes
retain their own capacity and safe-retirement checks. Decode chooses the
longest legal prefix among groups with both cache pages and a drafter slot.
On a temporary Decode capacity error before placement, the Router retires the
attempt and queues the original request. A later attempt gets a fresh binding.
Confirmed placement keeps the binding for the rest of the request.

`capacity` limits in-flight requests, not model batch size or available HBM.
Increasing it can increase queueing latency and KV/state pressure; a node can
still reject requests when cache pages or request-state slots are exhausted.
Use the same deployment configuration for the Router and P/D nodes.

Logs default to `serving_log/pd_disag/<automatic-run-id>/{router,p,d}/`; node files have stable hashed names. Set a shared `pd.run_id` to group processes under one tag. Boot identities are still regenerated at every startup. Optional `observability` fields are `enabled` and `root`. Detailed profiling uses Serving's existing profiler, not a second trace system.

Routing records identify the policy, reason and immutable P/D node identities.
Handoff records use the same `request` and `plan_digest` as the worker job, including
owner-side `pd.native.write` durations and bytes. Byte counts include physical TP
copies; they are not unique KV-content sizes. Logging/profiling failures do not
authorize writes, change completion checks or release resources.

Existing handoff records include `plan_ms` / `plan_thread_cpu_ms` on P completion,
`lower_ms` / `lower_thread_cpu_ms` on worker submission, and
`validation_ms` / `validation_thread_cpu_ms` on D plan authorization. Worker RPC
records also include request encoding time. Thread CPU is measured only around
synchronous preparation, not across asynchronous waits.

P submission, final-state lookup and completion polling share one independent,
bounded worker channel, so ready transfers need not wait behind unrelated compute.
Final metadata is published after confirmed capture and retired with the request's
lease. A submit acknowledgement is not native completion. Registry installation,
D state reservation, bootstrap and retirement retain their existing ordering.
The local channel bounds lock waiting, frame writes and complete frame reads by
one handoff deadline; uncertain I/O closes the channel without releasing source
pins. A rejected final metadata result fails its own handoff, while unrelated
requests in the same successfully computed batch can continue.
Profile spans `pd.progress.wait_channel`, `pd.progress.roundtrip` and
`pd.progress.handle` separate channel waiting from handling;
`pd.source.ready` / `pd.source.read` identify final metadata publication and lookup.

On-demand profiling separates plan build/validation, worker and owner encoding/
decoding, transfer lowering, owner call/RPC, provider address construction and
`MooncakeTransferEngine.batch_transfer_sync_write`. The latter surrounds the native
call; `pd.native.write` still covers the whole owner-side provider write. The
bootstrap span also separates waiting for prior dispatches from bootstrap execution.
Nested spans overlap and must not be added as independent latency components.
Detailed spans add no default log records or per-request timing history.

Region indexes and registry fingerprints are reused only within their node boot;
accepted plan digests live only with the active request. Peer registrations are
bounded, but old peer boots currently remain installed until the local node
retires. Repeated peer restarts can exhaust that capacity even after their control
sessions close; coordinate node retirement rather than evicting a registry that
may still be referenced by native work. Log and trace files are not automatically
rotated. Use bounded profiling windows and manage file retention externally.

### Internal request status

On a model node, query the request ID from its Router/handoff logs:

```bash
curl http://127.0.0.1:8000/internal/pd/requests/REQUEST_ID
```

The read-only response reports node identity/boot, Service execution and handoff
facts, the **current** CacheManager receive reservation, P source-pin presence and
observed worker state-release acknowledgements. D reservation states remain
`CONSTRUCTING`, `READY`, `IN_USE`, `RELEASED` and `QUARANTINED`; P has no receive
reservation. Pending plans expose their digest/range, not addresses or block tables.
The endpoint does not poll native jobs or allocate, commit, release or recover anything.

Missing or retired records return HTTP 200 with absence indicators and null fields
for unknown facts; they do not report successful release. A tombstone only rejects
stale request reuse. Worker release confirmation is separate from the cache lease,
and `RELEASED` does not imply prefix eviction. Cross-process observations are not
an atomic global snapshot. The Router does not cache or aggregate these records.

Node health and descriptors share the Engine-loop/worker readiness and existing
gate/closing checks. New HTTP, begin and plan operations recheck readiness;
unavailable HTTP admission returns 503 with `pd_node_unavailable`. Existing
completion, abort and stop-confirmation handling does not require a functioning
compute engine, but still validates identity, plans and native stop proofs.

### Optional Decode Step Metrics

Set `PYPTO_SERVING_DECODE_METRICS_DIR` before starting each model server to collect lightweight worker JSONL records. Use a fresh directory per server run. This is disabled by default and does not require profiling.

Each record contains one decode batch's Host dispatch-to-result-consumption duration and per-request raw accepted-token counts, including any bonus token and before scheduler output-length clipping. Compute mean acceptance length as total accepted tokens divided by total request-verifies; count batch duration once, not once per request. The duration includes asynchronous completion waits and is not device kernel time.

Prepared synchronous and asynchronous paths exclude explicit input preparation. The `sync_unprepared` path may include preparation inside the executor; analyze it separately. Records also identify commands that schedule both prefill and decode. Compare like-for-like paths and batch sizes, and enable the same collection settings on all deployments being compared. The sink records no prompt or tensor data.

## Execution, extension and shutdown

The common Router refreshes PD descriptors through its existing background health monitor. It becomes ready only when a compatible healthy P/D pair exists. Ordinary session-affine routing is unchanged; PD retains round-robin pair selection without session pinning. The PD coordinator fixes a pair per request and sends two ordinary generation POSTs concurrently. P prepares input once; D reserves shared read-only prefix and writable suffix/state. P sends token IDs and generation/parser settings once; D derives its Prefix hashes locally from the agreed model layout. After each confirmed prefill chunk, P submits a rank-mapped transfer only when pages need copying. Empty chunks still confirm sequence progress without creating a native job or pinning source pages. Transfer-process communication and an independent progress channel overlap subsequent computation; taking a terminal result also retires its job record, without an extra command through the compute worker. D validates all required regions, commits through CacheManager, accepts the grammar seed, and adopts the request into ordinary speculative decode. Final request-local state is transferred even on a complete D prefix hit; output does not wait for P's source cleanup. Full-history compressed KV and index pages stream incrementally. Rolling target KV is sent at final handoff: its receive range covers the Decode tail and, where resident, the latest reusable Prefix checkpoint. The receiver validates that range and uses its actual publication floor, so uncopied older pages are never published. Physical ring periods and kernel shapes are unchanged. Final state and bootstrap hidden remain mandatory, including on a full D Prefix hit.

DSpark sizes each cache group from the tightest post-resident rank budget using
`--npu-memory-utilization` (default `0.90`), including filler/alignment, live rings,
in-flight replacement pages and bounded checkpoint retention. Ring periods and
kernel table limits do not change. Maximum context is a per-request limit, not
a promise that every concurrent request can fill it. D reserves only received
prompt pages and final state; its logical output limit does not preallocate future
Decode pages. Ordinary scheduling grows those tables per step. With no in-flight
work able to free capacity, an exhausted external request fails explicitly; it
never falls back to local Prefill recomputation.

P also captures the last 128 prompt tokens' target hidden states, without loading or running the drafter. Target-only P skips capture dispatches outside that window; a packed batch keeps the existing all-rank collective if any request needs capture. Ordinary K7 prefill is unchanged. The final asynchronous transfer includes this request-local bootstrap region, even on a complete D KV hit. D reconstructs absolute positions from the agreed prompt length and uses its own lease generation, then reuses ordinary terminal-prefill bootstrap before its first verification. This initializes D's local drafter with prompt history rather than an empty window. The fixed 128-row hidden region is 3 MiB per destination rank: 12 MiB for a TP4 cache group or 3 MiB for TP1, including short prompts. Bootstrap runs once at admission; steady-state decode keeps its existing asynchronous pipeline. The optional profiler span `pd.dspark.bootstrap` isolates this initialization cost.

`pd/adapter.py` owns model-specific regions, prefix rules, mapping and decode bootstrap; register another executor in `ADAPTERS`. `pd/transfer.py` defines the owner-side provider contract; register another implementation in `config.PROVIDERS`. `router/routing.py` provides node pools and routing policies; `pd/coordinator.py` filters compatible pairs and coordinates their execution inside the common Router. The Router never manages physical cache; providers never implement model semantics. New adapters/providers require their own layout, lifecycle and native validation; changing JSON alone cannot add them.

Terminal output waits for request retirement, including the local state-release acknowledgement, before the Router can admit a replacement. Normal Decode completion reuses Serving's FIFO worker-release ACK without an extra control barrier. Initial-token termination and cancellation without that ACK still explicitly discard reserved state. HTTP cancellation does not cancel the owned retirement task. A confirmed abort for a request that was never admitted consumes no capacity and authorizes no writes.

To shut down normally, stop admitting requests at the Router, let active requests
finish, then stop P before D. Confirm sender registrations and pins have retired
before freeing receiver memory. Each consumer drains native work and unmaps its
VMM imports before releasing export leases. Mooncake consumers unregister and
disconnect before unmapping. With [native HCCS](#native-hccs-on-a3), D keeps
its exports until P confirms unmapping.

An unconfirmed export, mapping cleanup, or native completion keeps that lease reachable; process/HTTP completion does not release it. Deterministic errors reclaim normally; uncertain native completion gates the affected node and retains its writable suffix/state and bootstrap slot, not healthy shared prefix. Recovery is manual/external: no automatic restart, transfer replay, or backend fallback. Before write authorization, a cached placement without receive-suffix capacity can be released and retried once through normal cold allocation; this is not a transfer retry. Do not equate a closed HTTP connection with stopped DMA.
