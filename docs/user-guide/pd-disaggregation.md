# Prefill/decode disaggregation

PD is opt-in. Without `--pd-role`, Serving does not load PD or Mooncake, create transfer services, or read the PD configuration. Prefix caching remains enabled by default in both modes.

## Requirements

P and D require identical model weights and compatible cache layouts. See
[Model-specific deployment](#model-specific-deployment) for supported models,
topologies, sampling modes, and provider requirements. Use Serving's pinned
PyPTO-Lib, which includes independent-head support from
[Lib PR #1542](https://github.com/hw-native-sys/pypto-lib/pull/1542) and the
matching checkpoint-publication ABI from
[Lib PR #1707](https://github.com/hw-native-sys/pypto-lib/pull/1707).

Use matching upstream PyPTO/Simpler builds with leased VMM Buffer exports (PyPTO #3397 and Simpler #3101). PyPTO must expose `alloc_tensor(exportable=True)`, `export_buffer`, and `release_export`; Simpler supplies `BufferMapping`. The Mooncake path uses the released SDK interfaces. `RunConfig` must support explicit `backend_type` and `execution_mode` fields.

Control protocol version 4 adds source/destination write admission for EPLB maintenance and separates the common replicated-page data contract from each node's local rank groups. All participants must use the same protocol version; older schemas are rejected. Every destination cache replica selects a complete source replica from the request's Prefill partition. Page/ring formats must remain compatible: this is replica mapping, not a general sharded-layout conversion.

Follow the SDK's normal source-build instructions with its matching runtime pin and required PTOAS version. The native Buffer integration requires PTOAS 0.74 with its matching SDK pin. Keep runtime revision checks enabled; a binary copied from another checkout is not a matching source installation.

The PD Router connects directly to configured node endpoints, ignoring ambient
HTTP proxy variables for its node clients. Health, generation and cancellation
must all reach the same internal nodes.

Install `python -m pip install -e '.[pd]'` in each environment. The Router only needs this extra, not PyPTO, model weights, or NPUs. Optional constrained tools use the ordinary [XGrammar deployment requirements](../models/deepseek-v4/tool-constraints.md).

Use the same `pd.provider` on the Router, P and D. On A3,
[Mooncake](#mooncake-on-a3) is the default; if P and D share a SuperPoD, you
can choose [native HCCS](#native-hccs-on-a3) (`"provider": "hccs"`, using
native Fabric V2) and skip the Mooncake installation and RoCE setup below.
On A5, use `"provider": "fabric_v2"` (also native Fabric V2; see
[DeepSeek V4.1 Flash on Ascend A5](../models/deepseek-v4/v41-deployment.md#deepseek-v41-flash-on-ascend-a5)).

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

## Model-specific deployment

Model-specific Prefill/Decode launch commands and constraints live in each model's deployment guide:

- [DeepSeek V4 Flash DSpark on A2/A3](../models/deepseek-v4/dspark.md#prefilldecode-disaggregation)
- [DeepSeek V4.1 Flash on A3](../models/deepseek-v4/v41-deployment.md#deepseek-v41-flash-on-a3)
- [DeepSeek V4.1 Flash on Ascend A5](../models/deepseek-v4/v41-deployment.md#deepseek-v41-flash-on-ascend-a5)

## Expert load balancing

See the [PD EPLB design assessment](../developer-guide/pd-eplb.md) for the
maintenance transaction, capacity policy and remaining acceptance gates.
DSpark launch options and the integration check are in [DSpark deployment](../models/deepseek-v4/dspark.md#pd-eplb).

## Configure and start

Copy [the minimal configuration](https://github.com/hw-native-sys/pypto-serving/blob/main/examples/pd.json), replace the example IPs, and use the same configuration on all processes. Each service/model has its own Router and node pools. Add replica entries with either role for multiple nodes; the policy defaults to round-robin over compatible healthy pairs. With multiple entries in one role, select the node using `--pd-node-id host:port` (or an explicit entry `name`).

On **each** model host, start one process with its appropriate role and port. See [Model-specific deployment](#model-specific-deployment) for each model's launch command.

P and D rings may differ in length. Handoff selects the model's required logical tail and checkpoint state, then maps each page through the two local tables; D receives directly into its reservation without copying or shrinking a ring at takeover. Full-history compressed KV and index suffixes retain their normal coverage, and final request-local state/bootstrap still transfers on a full KV hit. A model-contract fingerprint checks byte layouts and the matching/state policy. Revision-specific Host and device qualification is recorded in the [DDR offload PR validation](https://github.com/hw-native-sys/pypto-serving/pull/319).

When omitted, `--max-num-seqs` defaults to **16 on P** and **72 on D**.
The value configures both the local request limit and cache-pool planning;
an explicit `--max-num-seqs N` overrides the role default. It does not reserve
every request's maximum output length or guarantee that all in-flight requests
fit in HBM. Ordinary Serving keeps its default of 16.
Use separate compilation output directories for different deployments and
topologies when setting `PYPTO_PROG_BUILD_DIR`.

Each node independently accepts `--no-enable-prefix-caching`; all four P/D combinations are supported. No prefix mode belongs in JSON. P cache hits reduce computation; D hits reduce network traffic, independently.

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

Start the external Router with the **same** PD configuration file used by the
model nodes, wait for `/health` to report `ok`, and send a request using the
nodes' served model name (`--served-model-name`, or the model directory name if
omitted):

```bash
pypto-serving-router --replicas "$PD_CONFIG" --host 0.0.0.0 --port 8110
curl http://127.0.0.1:8110/health
curl -N http://127.0.0.1:8110/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"SERVED_MODEL_NAME","messages":[{"role":"user","content":"Tell me about the Forbidden City."}],"temperature":0,"max_tokens":128,"stream":true}'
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

### ServingBench request diagnostics

Diagnostics are off by default. When neither `PYPTO_SERVING_PD_DIAG=1` nor
`--servingbench-trace` is set, the serving processes do not open
`/pd_diag/v1/lines` and the diagnostic instrumentation does not change normal
behavior or performance.

Set `PYPTO_SERVING_PD_DIAG=1` **before starting each of the Router, Prefill and
Decode processes** to open `/pd_diag/v1/lines` and collect the ServingBench
ring. This switch alone does not write a trace file on exit. Keep the usual
model launch commands, platform, topology and runtime settings. Restart all
three processes with it unset to disable collection and remove the diagnostic
route. Restrict access to trusted clients because the route exposes request IDs,
hostnames and process metadata. When the Router is configured with
`--admin-token` (or `PYPTO_ROUTER_ADMIN_TOKEN`), its `/pd_diag/v1/lines` route
requires the same `Authorization: Bearer <token>` header as the admin routes.
Single-node Prefill and Decode serving has no admin-token concept, so its
diagnostic route stays open and must be restricted by network or deployment
policy.

An ordinary single-server launch also exposes the route when enabled. Mixed-role
workers do not emit the PD request breakdown. For single-server batch
measurements use the independent Decode Step Metrics setting above. The usual
Prometheus and JSON metrics routes remain available independently.

#### Save a local Perfetto trace at shutdown

Append `--servingbench-trace` to a single-machine HTTP, offline generate, or
participating PD Router, Prefill or Decode command (PD `--pd-role prefill` and
`--pd-role decode` commands accept it alongside `--model`). It enables the same
in-memory ServingBench ring and query collection for that process and its
workers, automatically opens `/pd_diag/v1/lines`, and writes
`profile_out/servingbench/<role>-<pid>-<ring-run>/trace.json` after an orderly
shutdown. Without this flag no trace is written; an existing
`PYPTO_SERVING_PD_DIAG=1` setting keeps the query route without writing a trace.

For single-machine HTTP and offline generation, tracing adds the real request
lifecycle and the available single-server instrumentation without a second
tracing system: `request.entry`, `tokenizer`, `add_request`, `hash`, scheduler
`schedule`, `schedule.*`, `schedule.queue_time`, `schedule.dispatch`, cache
lookup/allocation and `kv.ddr_restore`, `forward`, `worker.forward`, `sampling`,
`detokenizer`, `first_output`, `output_interval`, and `http_complete` or
`generate_complete`. Existing worker IPC and span names are reused.

`--servingbench-trace N` selects the **earliest N distinct logical requests**
in request-entry order that are still identifiable in the ring. A logical
request keeps all of its related events still retained in the ring; events are
not counted as requests and are written in their original ring sequence order.
For example, with N=50, if 100 logical requests remain, the export contains all
retained events for the 50 earliest entrants, not the first 50 raw records. A
bare `--servingbench-trace` exports all retained requests. If fewer than N
requests remain, all of them are kept; N must be positive. Records already
evicted by the fixed ring cannot be recovered. Requests completed out of order
are still ordered by entry time, retries of one Router request count once, and
shared batch/step events are trimmed to the selected members and carry
`shared_batch_size` plus the selected `request_steps`. Records without any
request ID stay only in the bare full export and are counted in
`unassigned_records`.

The export metadata records the selection (`selection`, `limit`,
`retained_requests`, `selected_requests`, `missing_requests`,
`order_unknown`, `missing_completion`, `unassigned_records`,
`incomplete_requests`, `possibly_truncated`, exported counts and sequence
bounds). Requests with an unknown entry order, no observed completion, or
possible loss from an overwritten or dropping ring are listed with reasons in
`incomplete_requests`; `possibly_truncated` is true whenever the ring dropped
any earlier records, and `dropped_records` / `drop_reasons` record oversized or
full-queue drops. Missing IDs and incomplete requests are never guessed
into another request.

For PD, the Router entry key is embedded in the request ID sent to Prefill and
Decode, so all three roles group retries and requests consistently and peers
can use the same entry order while their events are retained. The Router's
export is authoritative for the selected set. If an independent peer process
lacks some Router-selected events (for example after local eviction or a peer
restart), its local N cannot recreate them. Run Prefill and Decode bare to keep
their full retained rings, then derive verifiable per-role sidecars from the
Router trace and the original peer traces:

```bash
python -m pypto_serving.observability.servingbench_trace \
  profile_out/servingbench/router-1234-0123456789abcdef0123456789abcdef/trace.json \
  profile_out/servingbench/prefill-1234-0123456789abcdef0123456789abcdef/trace.json \
  profile_out/servingbench/decode-1234-0123456789abcdef0123456789abcdef/trace.json
```

Replace the PID and ring-run directory names with the three actual paths from
your run. If more than one Router trace exists, run the command once per Router
trace instead of passing a wildcard.

Each sidecar is written next to its peer trace as
`aligned-<router-run>.json`. Its metadata reports `selected_requests`,
`missing_requests`, `peer_limit` and the same incomplete-request markers. If a
peer was already locally limited, alignment can only include the subset still
present and marks the rest in `missing_requests`; it does not silently assume
the three local N selections agree.

Example single-machine and PD launches:

```bash
pypto-serving --model /path/to/Qwen3-14B --platform a2a3 --device 0 \
  --prompt 'Huawei is' --servingbench-trace 20

pypto-serving --model /path/to/Qwen3-14B --platform a2a3 --device 0 \
  --port 8899 --servingbench-trace

pypto-serving-router --replicas examples/pd.json --servingbench-trace 20

pypto-serving --model /path/to/dsv4-flash-dspark-w8a8 --served-model-name dsv4 \
  --backend npu --platform a2a3 \
  --devices 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
  --dp 4 --ep 16 --tp 4 --block-size 32 \
  --max-model-len 655360 --max-num-batched-tokens 8192 \
  --long-prefill-token-threshold 8192 \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7}' \
  --ring-heap 1073741824,1073741824,1073741824,1073741824 \
  --generate-config '{"max_new_tokens":131072,"temperature":0}' \
  --pd-config examples/pd.json --pd-role prefill --host 0.0.0.0 --port 8000 \
  --servingbench-trace

pypto-serving --model /path/to/dsv4-flash-dspark-w8a8 --served-model-name dsv4 \
  --backend npu --platform a2a3 \
  --devices 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
  --dp 4 --ep 16 --tp 4 --block-size 32 \
  --max-model-len 655360 --max-num-batched-tokens 2048 \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7}' \
  --ring-heap 1073741824,1073741824,1073741824,1073741824 \
  --generate-config '{"max_new_tokens":131072,"temperature":0}' \
  --pd-config examples/pd.json --pd-role decode --host 0.0.0.0 --port 8000 \
  --servingbench-trace
```

Omit `--pd-node-id` when the configuration has one node per role; set it to a
distinct configured node ID if a role has multiple entries. The PD examples use
DeepSeek V4 DSpark, which has a PD adapter; see
[DSpark deployment](../models/deepseek-v4/dspark.md#prefilldecode-disaggregation).

On orderly shutdown (including graceful SIGINT or SIGTERM), the API waits for
worker diagnostics and writes
`profile_out/servingbench/<role>-<pid>-<ring-run>/trace.json` under its working
directory. An empty ring logs a warning and creates no file. An undrained
receiver after five seconds logs an error and skips export. Forced termination
can lose the trace. Protect these files like the diagnostic route.

Open each file separately in Perfetto, or use the aligned sidecars for one
per-role selection. Each event has `args.seq`, `args.source` and the full
original JSON in `args.record`. File metadata includes the ring run, head,
overwrite count, retained and exported counts, exported sequence bounds, and
the selection and completeness markers above. Local intervals use monotonic
microseconds on synthetic lanes to show overlap. Records without both local
bounds appear as instants at emission. Use the raw clock fields for cross-host
analysis.

#### Read one source

Poll each source separately. For example, on the example Prefill port:

```bash
curl -i 'http://127.0.0.1:17101/pd_diag/v1/lines?max_bytes=65536'
curl -i "http://127.0.0.1:17101/pd_diag/v1/lines?run=$RUN&after=$LAST&max_bytes=65536"
```

When polling a Router started with `--admin-token` or
`PYPTO_ROUTER_ADMIN_TOKEN`, add the bearer header:

```bash
curl -i -H "Authorization: Bearer $TOKEN" \
  'http://127.0.0.1:8000/pd_diag/v1/lines?max_bytes=65536'
```

Use the previous response's `X-PD-Run` and `X-PD-Last-Seq` as RUN and LAST.
An empty run starts from the oldest retained record. HTTP 409 means the source
restarted. Reset its cursor and read again. Each line contains sequence number,
`pypto` and a version 2 JSON event separated by tabs. Stop paging at
`X-PD-Head-Seq`. A first record can exceed the requested page size so a reader
can advance. The maximum page setting is 4 MiB.

Each API process keeps a 24 MiB byte ring in memory. Compare the prior cursor
with `X-PD-First-Seq` to identify gaps. `X-PD-Overwritten` counts ring evictions
since startup. It excludes records over 64 KiB and drops at a full 256-entry
worker queue. Poll before stopping the processes.

#### Interpret events

* The Router forwards paired entry clocks and elapsed dispatch time. Its
  `pd_proxy_request` closes the request with Router E2E and TTFT, and
  `request_summary` carries usage and finish reason when available. Streaming
  TTFT starts at Router entry and ends at the first generated content. A
  non-streaming response only provides whole-response timing.
* Prefill measures resolution, tokenization, peer preparation, admission,
  prefix hashing, queueing, scheduling, lookup, allocation, dispatch, worker
  execution, forward, host sampling and DDR restoration when applicable.
  Shared steps carry request-local ordinals. Prefill TTFT ends at the first
  sampled ID. Final KV handoff runs from sample readiness to acknowledgement.
  Continuous chunk scheduling has no explicit resume boundary for a non-final
  handoff. Executor wall time includes waiting; separate device-side timing
  observations are not emitted.
* Decode measures resolution, preparation, KV wait, admission and first-token
  detokenization. The first three decode steps include forward, separate
  sampling where applicable and detokenization. The first three generated
  output intervals exclude empty and usage-only frames. Both nodes report
  HTTP completion. Fused sampling is marked on forward.
* Single-machine HTTP and offline traces use roles `mixed` and `offline` and the
  same event schema. Their `request.entry`/`http_complete` or
  `generate_complete` bracket one logical request; `tokenizer`, `add_request`,
  `schedule`, scheduler parts, cache restoration when applicable, forward,
  sampling, detokenization and output intervals describe the available stages
  between them.
* Use durations within their clock domain. The producer samples
  `emit_mono_ns` and `wall_ns` together to align buffered events. Keep host
  clocks synchronized for cross-host views.

#### Offline dashboards and collection tools

Offline ServingBench dashboards and collection tools are distributed
separately and are not part of this repository. The runtime
`/pd_diag/v1/lines` route, `--servingbench-trace` export and trace alignment
module above are the supported in-repository interfaces.

## Execution, extension and shutdown

The common Router refreshes PD descriptors through its existing background health monitor. It becomes ready only when a compatible healthy P/D pair exists. Ordinary session-affine routing is unchanged; PD retains round-robin pair selection without session pinning. The PD coordinator fixes a pair per request and sends two ordinary generation POSTs concurrently. P prepares input once; D reserves shared read-only prefix and writable suffix/state. P sends token IDs and generation/parser settings once; D derives its Prefix hashes locally from the agreed model layout. After each confirmed prefill chunk, P submits a rank-mapped transfer only when pages need copying. Empty chunks still confirm sequence progress without creating a native job or pinning source pages. Transfer-process communication and an independent progress channel overlap subsequent computation; taking a terminal result also retires its job record, without an extra command through the compute worker. D validates all required regions, commits through CacheManager, accepts the grammar seed, and adopts the request into ordinary speculative decode. Final request-local state is transferred even on a complete D prefix hit; output does not wait for P's source cleanup. Full-history compressed KV and index pages stream incrementally. Rolling target KV is sent at final handoff: its receive range covers the Decode tail and, where resident, the latest reusable Prefix checkpoint. The receiver validates that range and uses its actual publication floor, so uncopied older pages are never published. Physical ring periods and kernel shapes are unchanged. Final state and bootstrap hidden remain mandatory, including on a full D Prefix hit.

`pd/adapter.py` owns model-specific regions, prefix rules, mapping and decode bootstrap; register another executor in `ADAPTERS`. `pd/transfer.py` defines the owner-side provider contract; register another implementation in `config.PROVIDERS`. `router/routing.py` provides node pools and routing policies; `pd/coordinator.py` filters compatible pairs and coordinates their execution inside the common Router. The Router never manages physical cache; providers never implement model semantics. New adapters/providers require their own layout, lifecycle and native validation; changing JSON alone cannot add them.

Terminal output waits for request retirement, including the local state-release acknowledgement, before the Router can admit a replacement. Normal Decode completion reuses Serving's FIFO worker-release ACK without an extra control barrier. Initial-token termination and cancellation without that ACK still explicitly discard reserved state. HTTP cancellation does not cancel the owned retirement task. A confirmed abort for a request that was never admitted consumes no capacity and authorizes no writes.

To shut down normally, stop admitting requests at the Router, let active requests
finish, then stop P before D. Confirm sender registrations and pins have retired
before freeing receiver memory. Each consumer drains native work and unmaps its
VMM imports before releasing export leases. Mooncake consumers unregister and
disconnect before unmapping. With [native HCCS](#native-hccs-on-a3), D keeps
its exports until P confirms unmapping.

An unconfirmed export, mapping cleanup, or native completion keeps that lease reachable; process/HTTP completion does not release it. Deterministic errors reclaim normally; uncertain native completion gates the affected node and retains its writable suffix/state and bootstrap slot, not healthy shared prefix. Recovery is manual/external: no automatic restart, transfer replay, or backend fallback. Before write authorization, a cached placement without receive-suffix capacity can be released and retried once through normal cold allocation; this is not a transfer retry. Do not equate a closed HTTP connection with stopped DMA.
