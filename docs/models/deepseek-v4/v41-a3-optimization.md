# Optimizing DeepSeek V4.1 Flash serving on A3

A cached continuation can cost just 384 Prefill rows, send zero history
bytes to Decode, and still need a final state transfer. On the Decode side,
512 resident slots on a TP2 node allow at most 96 requests to advance in
one step. Counting hits or occupied slots alone misses both effects.

This guide follows W8A8 on two A3 nodes with 16 devices each, separate
Prefill (P) and Decode (D), and DSpark K5. Use the
[deployment guide](v41-deployment.md#deepseek-v41-flash-on-a3) for launch
and precompile commands. The [V4 Flash guide](v4-optimization.md) covers
an earlier cache design. The [V4.1 host optimization guide](v41-optimization.md)
covers the common scheduling and output paths.

The examples below distinguish hardware measurements, Host replays and
capacity calculations. They come from different builds. Compare variants
within each experiment and recheck the result on your deployment.

## Pick a measurement from the symptom

| Symptom | Measure first | What to vary |
| --- | --- | --- |
| A long continuation has high time to first token (TTFT) | P and D prefix lengths separately, P replay start, actual rows and forward count | Repeat on hot HBM, then after eviction with DDR enabled |
| P has idle groups while requests wait | Router admission, D reservations, P binding and per-pool page pressure | Hold physical slots fixed and vary how early work binds to a group |
| Handoff time grows as the service fills | Missing history, rank pairs, segments, native commands and final receipt | Keep bytes fixed and change physical page order |
| D looks full but emits few tokens | Reserved, ready and verified requests by DP group, plus total history per group | Hold batch size fixed and redistribute long contexts |
| Old streams slow down when new ones arrive | Adjacent completions, missed steps, joins, exits and full garbage collections | Replace a subset of steady streams with short requests |
| Inter-token latency (ITL) improves while total throughput falls | Client output lengths, effective concurrency, idle intervals and errors | Compare a fixed burst with a multi-turn trace |

### Follow the critical path

```text
Router   admit ------------------------------------------------------------> stream
P        tokenize -> wait for D -> choose DP -> restore -> chunk 1 -> final chunk
                         ^                                   |           |
P to D                   |                                history    tail + seed
                         |                                   |           |
D                 reserve pages + slot -> local LOAD ---------+-----------+-> verify
```

D reserves before P enters its compute queue. Once D has reserved writable
pages, its own DDR restore can run while P queues and computes. Each P
chunk can send completed history while later chunks run. D needs both the
last local restore and the validated transfer before it can adopt the
request. Measure the later of these completions. Adding their durations
counts overlap twice.

Correlate the request ID and binding with chunk ranges, the physical step,
DP group and ranks. Use one host clock for intervals or calibrate the clocks
across nodes. A shared step counts once for device utilization. Each stream
waiting on that step experiences its delay.

## 1. Count the Prefill rows that actually run

### Keep three positions for a cache hit

V4.1 stores global history from three C2A producers and one C1A producer.
One 128-row physical page covers 256 input tokens for C2A or 128 for C1A.
Each producer needs KV, KV scales, Indexer K and index scales. Only complete
history pages participate in prefix reuse. The sliding-window attention
(SWA) ring and compressor state belong to the active request.

For a prompt of length `L`, log the following positions in absolute tokens.
Intervals below exclude the upper endpoint.

- **P hit `H`** is the usable contiguous history, aligned to 256 tokens.
- **P start `S = max(0, H - 128)`** is where the first 20 layers resume.
  They replay `[S, H)` to rebuild private state and compute `[H, L)`.
  Keep the existing history read-only. The runner masks cache writes for
  replayed rows. Both ranges can use the same forward.
- **D hit `Hd`** determines which history D still needs. When `Hd < H`, P
  must send some history it reused without computing it again. When
  `Hd > H`, P can skip sending rows D already has, even if P recomputed them.

The last 20 layers have a separate optimization. With bounded Decoder
replay enabled, each chunk packs only its intersection with
`[max(0, L - 128), L)` for the late-layer queries. The early layers still
publish the global history needed across the prompt. Both halves run on
**P**. For a cold prompt split into 8,192 and 1 tokens, the two chunks
contribute 127 and 1 late-layer query rows. Check the packed row indices
for K5 taps and the final logit as well as the counts.

| Example | Result to check |
| --- | --- |
| `H = 24,576`, `L = 24,832` | Start at 24,448. Run 384 early-layer rows once, including 128 replay rows. |
| The first hot chunk cannot finish and has an 8,192-row budget | End on a 256-token boundary. Use 8,064 rows, of which 7,936 are new. Later full chunks use 8,192. |
| Both nodes hit the same 24,576 tokens | Skip that history on the wire. The final transfer still supplies the live window, C2A state and K5 draft KV. P sends the first output token in the control message. |

Count forwards alongside rows. In a Host replay of 2,622 successful
requests at concurrency 64, holding all hits fixed and reducing the
replay from 256 to 128 saved 304,384 early-layer rows. With an exclusive
8K budget, only **three** requests needed one fewer batch. Both replay
lengths usually advanced the same 7,936 new tokens in the first full chunk.

**Check accuracy separately.** Truncating the dependencies of many SWA
layers is approximate. A cold run can produce different logits. Check that
shared bytes stay unchanged, compare HBM and DDR restores at identical
boundaries, and assess quality against cold prompts. The switch
`--no-bounded-decoder-replay` changes the late-layer query selection.
The prefix replay rule is independent.

See the [A3 runner](../../../pypto_serving/model/deepseek_v41_a3/npu_runner.py),
[cache configuration](../../../pypto_serving/model/deepseek_v41_a3/serving_config.py)
and [bounded replay changes](https://github.com/hw-native-sys/pypto-serving/pull/499).

### Turn free HBM into usable history

On dedicated P, read the startup line containing `history_tokens_per_dp`.
Weights, persistent workspaces and the warmed runtime heap are already
reflected in the free-memory sample. P takes the smallest budget across
ranks and fits whole C2A/C1A page pairs after accounting for fixed pools
and sentinel pages.

```text
rank budget = floor(total bytes * utilization) - (total bytes - free bytes) - 2 GiB
```

Three changes affect different parts of this calculation.

1. **Pack history by producer.** A stored row takes 388 bytes across the
   four fields. C1A needs twice as many rows as each C2A producer. Giving
   all four the same maximum span would reserve 1,552 bytes per source
   token. Compact P storage needs `(1 + 3/2) * 388 = 970` bytes for a full
   aligned history per replica. At 1,048,576 tokens that is 970 MiB per
   replica. Keep state, scratch, padding and replication separate.
2. **Share temporary window storage.** For the 8K prefix-enabled P path,
   each slot keeps five tail pages and two alternating pages. One 64-page
   scratch area serves the batch. With eight slots per group this uses
   `8 * (5 + 2) + 64 = 120` pages instead of `8 * 66 = 528`, before the
   sentinel. Wait for the last scratch reader before reuse. A pending send
   holds its source pages independently.
3. **Measure each heap depth.** In a 16-rank TP4 P experiment covering
   8K chunks, an 8K + 1 tail, a packed batch and a 128K prompt, changing
   `4/4/4/2` to `4/4/4/1` GiB per rank freed about 1 GiB with matching
   logits. The `4/4/2/1` run exhausted ring 2 on the first 8K forward.
   Recheck per-depth peaks after changes to the graph or SDK. Total free
   memory alone cannot establish a safe heap size.

On dedicated D, the private ring uses at most three pages per slot,
independent of the token budget. The 128 visible tokens and a six-row
verification can cross three pages. History can still limit admission.
With TP2, 64 slots per group and `--max-model-len 8192`, all 64 slots
share only 32,768 history tokens. A fifth independent 7K prompt can run
out of history pages even with free slots. Log the limiting pool, free
and evictable pages, pins and pending writes before increasing the request
limit.

See [A3CacheLayout](../../../pypto_serving/model/deepseek_v41_a3/cache_pools.py)
and the [cache ownership guide](../../user-guide/kv-cache-offload.md#v41-flash-on-a3).

## 2. Place requests according to the memory tier

The [Router](../../../pypto_serving/pd/coordinator.py) applies
`pd.prefill_inflight_limit` before binding a P/D pair. A request inside
that window can already hold a D reservation while waiting for a P group.
P's early binding limit counts running **plus prepared** requests across
groups. Each group also has a physical slot limit. Binding every waiting
request early can fill the only group with a useful local prefix.

The policies below apply to dedicated K5 P with DP4, TP4, prefix caching,
DPLB off, 32 or 64 node-wide slots, 8,192 tokens per group and per request,
and the 256/128 alignment and replay rules. Check the startup log for
`[a3-prefill] binding_limit=... prefer_hbm=... short_turns=... tiered=...`.
Other configurations can select the generic scheduler.

| Working set | Placement decision | Diagnostic |
| --- | --- | --- |
| HBM only | Limit early binding to 16 across P. Prefer strong local hits. An idle group can win over a weak hit that saves no batch. | Log raw hits on every group **before** capacity filters. Compare arrival, selection and actual dispatch. |
| Shared DDR history | Bind up to the physical slot count. Rank feasible candidates by estimated time to finish. | Record queued work, existing LOADs, missing bytes, STORE backlog and the last rank to finish the restore. |

If a long hit disappears, check whether it was evicted while waiting,
filtered out by a full group, or lost to a different feasible placement.
Check the pool that rejected the request. A private SWA ring can reuse
pages it owns. Charging a full replacement ring on each continuation
can reject a valid hit even when enough history pages remain.

Keep the admission and cache experiments separate. In one historical
128-client trace with a 64-slot D, 6,938 requests led to 18,116 dispatch
attempts. A Router replay eliminated 11,178 capacity retries by counting D
slots earlier. Depending on the assumed arrival delays, the estimated mean
TTFT moved from 15.55 s to either 15.82 s or 15.17 s. Counting a request
while it was still tokenizing could leave D idle. That early slot limit
remained experimental. The service keeps the backend capacity checks and
releases references to rejected prompts.

### Charge only the exposed part of a restore

For a P candidate, estimate queued compute `W`, time until all LOAD
readers are ready `R`, and remaining compute `C` in the same units.
The scheduler compares `max(W, R) + C` in rounds. Only
`max(0, R - W)` of the restore extends the wait. A shared LOAD still
takes time to finish even if the new reader adds no transfer bytes.

For example, a group with three queued rounds, a hot hit and one round
left finishes in four. Another group with one queued round, two rounds
to restore the same hit and one round left finishes in three. Recheck
this decision when the model, transfer backend or step duration changes.
The estimates in [the A3 adapter](../../../pypto_serving/model/deepseek_v41_a3/pd_adapter.py)
guide placement. Publication requires actual completion.

Keep continuations moving while bounding the wait for cheap hits. In
[the P scheduler](../../../pypto_serving/pd/scheduler.py), a long prompt
with at least 65,536 rows of initial work can yield after four chunks
if it still needs more than a chunk. Only already-bound, ready prefix
hits that finish in the available batch qualify for this turn. The long
request keeps its pages. Count turns, wait percentiles and wasted batch
space before relaxing the bound.

### Separate storage bytes, reader bytes and time to publication

With [local DDR offload](https://github.com/hw-native-sys/pypto-serving/pull/515),
only complete C1A/C2A history persists in DDR. TP4 stores one replica.
All four destination ranks must confirm the restore. TP2 D keeps both
copies by default. Before enabling single-copy TP2, compare each payload,
index and scale **byte for byte** across the two ranks on the intended
build. Similar generated answers cannot establish this invariant.

In a four-card, weight-free TP4 probe, a 512K history LOAD took 472 ms
in the backend and 727 ms from page selection through publication.
That is about 0.70 GB/s of unique history or 2.80 GB/s across four
readers for the complete operation. Use the first rate with logical
history bytes when predicting readiness. Record both timestamps.

D can [load its local prefix](../../../pypto_serving/serving/memory/tiering/cache.py)
into reserved pages and let P write the disjoint suffix at the same
time. Joining an existing LOAD, moving to
another group, or replacing an HBM hit with a DDR hit can increase H2D
traffic without saving an equal number of network bytes. To isolate
the effect, freeze D placement and compare the *additional* history
covered by DDR over the HBM-only hit. Then allow placement to change.

In a Host replay of 1,837 requests at concurrency 64 with 800 GB per
node, changing D placement while keeping parallel restoration reduced
D H2D from 112.18 to 68.66 GB. Mean time to P completion and D local
readiness **increased from 1.415 to 1.431 s**. The busiest group carried more work.
This replay omitted network and client delivery. It illustrates why the
[Decode score](../../../pypto_serving/pd/load_balancing.py) considers
load as well as restore bytes.

## 3. Diagnose slow handoffs at fixed payload size

For one rank pair, one full **nonterminal** 8K chunk with zero D hit
carries `8,192 * 970 = 7,946,240` history bytes. The three C2A producers
contribute 32 pages each and C1A contributes 64. Four fields per page
give `(3 * 32 + 64) * 4 = 640` page ranges. With adjacent source and
destination pages these can become **16** contiguous segments, one per
producer and field. A TP2 destination has two receiving ranks. Always
report the rank-pair count and whether bytes are logical or aggregated.

| Stage | What to check |
| --- | --- |
| [Plan construction](../../../pypto_serving/pd/planner.py) | Keep source and destination paired. Sort pairs together and merge only when *both* ends advance contiguously. Clip the final partial page to valid rows and skip protected D history. |
| [Native HCCS](../../../pypto_serving/pd/hccs.cpp) | The sender can combine at least three compatible, equally strided ranges into a 2D copy. Count actual commands separately from Plan segments. Include synchronization in elapsed time. |
| [Handoff](../../../pypto_serving/pd/service.py) | Check the final private state and all rank receipts. P releases its send references after confirmed transfer. D also waits for its local LOAD before publishing the request. |

If both page lists run backwards, sorting the pairs can recover a
contiguous transfer. If only one runs backwards, independently sorting
the two lists silently changes which tokens reach each destination.
Test both orders, random permutations, unequal P/D hits and a prompt
ending one token past a chunk boundary.

In a [native HCCS](https://github.com/hw-native-sys/pypto-serving/pull/517)
Host comparison, page-pair coalescing and native batch preparation cut
median CPU work for the full 8K example from 1.99 to 0.49 ms for
contiguous pages, and from 13.88 to 3.52 ms for random pairs.
The harness ran planning, encoding, validation and submission in sequence
with warm mappings and stubbed DMA. Measure the link separately using
real copies. For overlapping writes divide total bytes by the **union**
of active intervals and label the result as aggregate bandwidth.

A cancellation removes a reader. It cannot prove that a native write
stopped. Exercise both completion orders, one cancelled reader of a shared
LOAD, and a lost acknowledgement. Keep uncertain destinations and their
source references protected. See the [PD lifecycle](../../user-guide/pd-disaggregation.md#execution-extension-and-shutdown)
and [DDR ownership rules](../../user-guide/kv-cache-offload.md#ownership-boundaries-and-pressure).

## 4. Find what limits Decode progress

### Separate residency, execution width and load

The [fused graph selector](../../../pypto_serving/model/deepseek_v41_a3/lib_loader.py)
and [scheduler](../../../pypto_serving/serving/sched/scheduler.py) impose
separate limits. At K5 a full verification uses six rows per request.
Use the graph's supported width even if arithmetic suggests another
request could fit.

| Dedicated D with device Engram | Resident slots per DP at node limit 512 | Fused graph rows | Requests per DP per step | Node-wide upper bound per step |
| --- | ---: | ---: | ---: | ---: |
| DP16 × TP1 | 32 | 32 | 5 | 80 |
| DP8 × TP2 | 64 | 80 | 12 | 96 |

Smaller configurations can select smaller graphs. TP2 supports two and
four requests on the 16- and 32-row graphs. With asynchronous scheduling,
check the selected capacity, device Engram and the startup record for
`fused_moe=True packed_routed_weights=True` when using FusedMoE. A
precompile for the wrong role or slot count can miss the intended graph.
The [TP2 implementation](https://github.com/hw-native-sys/pypto-serving/pull/528)
and [residency changes](https://github.com/hw-native-sys/pypto-serving/pull/527)
let an imported request keep its pages and state across turns.

Track each partition's reserved count, arrival progress, ready count,
verified count and total history. A full registration table can coexist
with little executable work. When the step limit binds, the scheduler
rotates dispatched requests behind those still waiting. Preserve the
request's DP, state slot and page ownership. If local preemption removes
a scheduled Decode, refund the consumed step slot exactly once.

With `pd.decode_prefix_balance` enabled on the K5 prefix path and DPLB
off, TP2 favors groups below their step width before comparing hit and
load. If all groups reach that width, placement can still proceed subject
to capacity. Within a class, congestion costs at most one 8K chunk of
hit credit. TP2 also counts each 256K of assigned history as one
additional request when breaking ties. TP1 uses the prefix and load
score without that soft cap or history adjustment.

**Hold batch size fixed to test imbalance.** In a TP1 experiment with
64 requests and four per group, a uniform 128K workload completed full
steps every 77.22 ms. Replaying a mixed length distribution with 1.17%
more total input and three prompts over 500K gave 83.84 ms. Neither
steady interval had a gap over 150 ms. The longest request and group
imbalance changed together. To separate them, keep the same prompt
lengths and vary only how the longest ones are distributed. Check the
slowest rank before attributing a collective wait to the collective.

### Check the width bound to the graph

For short requests on a 1M deployment, inspect the index table width
passed to Lib. The A3 runner's `_decode_index_views` reuses the current
slot's contiguous storage. For the 8,192/4,096-page C1A/C2A layout it
rounds the largest live table up to 128 pages and applies floors of
4,224 and 768 pages respectively. The floors preserve Lib's scoring and
selection branches. Keep the full storage and fallback, and test mixed
lengths, slot reuse and lengths on both sides of a selection boundary.

In a TP1 service test, eight-step windows alternated between full and
narrow views in an A/B/B/A cycle. With 32 requests of 16K each, seven
pairs of stable windows showed mean paired step times of 112.99 and
105.68 ms. The slowest rank's device interval fell by a similar amount
while inter-step device gaps stayed near 0.3 ms. This Serving change
reduced work inside the graph.

### Look between results, then inside the slow intervals

Use [Decode step metrics](../../user-guide/pd-disaggregation.md#optional-decode-step-metrics)
for a first pass. Set `PYPTO_SERVING_DECODE_METRICS_DIR` to a fresh
directory on D. For a short diagnostic, `PYPTO_A3_TIMING_LOG` enables
[model timing](../../../pypto_serving/model/deepseek_v41_a3/timing.py).
Keep detailed [profiling](../../developer-guide/profile.md) off for
throughput runs.

For one worker, compute the gap between consecutive `end_ns` values.
The two asynchronous slots can overlap. In one 200-batch trace the mean
dispatch-to-result span was 109.80 ms, yet adjacent submissions averaged
58.02 ms. Dividing 109.80 by the acceptance length would charge overlapped
time twice. Neither timestamp measures pure device computation.

1. Track consecutive step IDs **within each request's active interval**.
   A small D batch during a gap between sessions affects throughput.
   A skipped step or a global stall during generation affects the ITL of
   every stream that waited.
2. For a long gap, separate the previous result to next command, command
   to submit, submit to result, and result to client. Subtract overlap
   using the union of earlier in-flight work. Missing timestamps require a
   focused trace. Host wait time alone cannot identify a slow kernel.
3. Split by steady steps, joins, exits, simultaneous joins and exits,
   control commands and fallback paths. Compare with nearby steps at
   similar batch size and history. Inspect old streams as well as new ones.
4. Sum `accepted_tokens` over request-verifications and divide by their
   count. These raw advances include any bonus token and precede output
   clipping. Check useful advances against client token counts after
   removing P's first token once per request. A streamed frame can carry
   several tokens.

A TP1 test kept 48 long streams active and replaced 16 short streams as
they finished. For the same 48 prompts, the first 2,048 outputs averaged
25.21 ms/token in a single burst and 29.35 ms/token with replacements,
measured at D step boundaries. Mean raw progress rose from 3.09 to 3.15.
Thirteen intervals exceeded 800 ms. On average 791 ms elapsed between
the previous result and the worker's command timestamp. Nearby
reservations warranted a closer look. The trace could not attribute the
entire gap to any single call.

### Keep unrelated work off the critical path

- **Long requests.** Measure prompt parsing and tokenization separately
  from reservation. [P tokenization](../../../pypto_serving/pd/integration.py)
  uses a bounded pool. Keep CPU threads available to dispatch already
  prepared steps. On repeated capacity errors, count attempts per request
  and retained prompt objects. A traceback can keep an entire prompt alive.
  Reuse packed token arrays across prefix lookups and avoid converting
  long token lists to JSON through a Python loop during handoff. In a
  7,572-request Host replay these and related DDR changes cut mean D API
  thread CPU time for prefix lookup, reservation, handoff digest and reclaim
  from 26.33 to 13.74 ms. Measure how much of that time delayed dispatch.
- **Host pauses.** On D with active tiering, the service defers full
  garbage collection until requests and LOADs drain. For a short test,
  correlate `PYPTO_SERVING_GC_DEBUG=1` timestamps with visible stalls.
  Also check process memory through a sustained busy period.
- **Joins and exits.** The [worker](../../../pypto_serving/serving/server/serving_worker.py)
  can reclaim outputs in FIFO order while dispatch continues. A dedicated
  fused D can consume the imported seed directly for eligible requests.
  Simultaneous arrival and release need disjoint IDs and safe state slots.
  Preserve fallback for conflicting reuse, missing seeds, constraints
  and host-dependent tokens.
- **Output.** Place the Router near D to keep streaming local. Parsed
  content can reach the client while release is pending. Preserve the
  release acknowledgement before terminal usage and completion. Read
  through `[DONE]` and check errors, cancellation and resource retirement.

In a six-wave TP1 test, the median device gap on steps with only new
arrivals dropped from 23.37 to 0.34 ms after allowing eligible joins
to overlap execution. Median Host submit time rose from 28.53 to
31.20 ms. More of that work ran during the previous step. Optimizing
the duration of `submit` alone would have missed this improvement.

## 5. Reproduce the symptom before choosing a fix

Use the smallest test that exercises the suspected dependency. Keep
Serving, Lib, SDK, model, sampling, thinking level and topology fixed
within a comparison.

1. **Cache and handoff.** Warm all four P groups with unrelated prefixes
   and drain. Send four independent 24,576-token prompts at each of 0, 1
   and 2 seconds. Generate 256 tokens with temperature zero and EOS
   ignored. As each first-wave request finishes, append its actual output
   to its prompt and send that continuation immediately. Verify token IDs
   across the join. The 12 cold requests should each exercise three 8K
   chunks. Inspect the four continuations' actual P/D hits and LOAD bytes.
   In one 16-request run all four hit 24,576 on both nodes and neither
   node loaded a byte from DDR. To test restoration, force natural HBM
   eviction with independent prefixes and confirm a nonzero LOAD.
2. **Decode.** Compare a hot burst, the same length histogram assigned to
   different groups, and repeated short arrivals over long streams. Match
   prompt hashes, output cutoffs and active intervals. Check correctness
   at the 127/128/129 and 255/256/257 boundaries, partial tails, state-slot
   reuse, shared LOAD cancellation and shutdown.
3. **Service.** Restart between configurations. Verify a streaming chat
   response, reasoning, usage and finish status. After communication warmup
   and drain, let the AgentX scenario run its own trace warmup and timed
   phase in the same process. Use fresh artifacts for each run.

### Read an AgentX result

The following example uses AIPerf 0.13.0 with the AgentX scenario and the
[WEKA trace dataset](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126/tree/23f152f6f0f9399a85901b89a6458def0ef16729).
Set `ROUTER_URL` to the Router base URL, `MODEL_DIR` to the tokenizer
directory, and `ARTIFACT_DIR` to a new output directory. The service
registers the model as `dsv41` and uses high thinking. Record the dataset
revision resolved by the client.

```bash
C=64
aiperf profile \
  --scenario inferencex-agentx-mvp --url "$ROUTER_URL" \
  --model dsv41 --tokenizer "$MODEL_DIR" --endpoint-type chat \
  --public-dataset semianalysis_cc_traces_weka_062126 \
  --concurrency "$C" --use-server-token-count --streaming \
  --extra-inputs ignore_eos:true temperature:1.0 top_p:1.0 \
  --cache-bust first_turn_prefix --benchmark-duration 3600 \
  --random-seed 42 --artifact-dir "$ARTIFACT_DIR" --ui simple
```

Read the formal phase of `profile_export_aiperf.json` and
`profile_export.jsonl`. Check the recorded sampling parameters,
successful requests, cancellations, errors and skipped contexts.
Report TTFT, the first-to-second-token interval, mean and P90 ITL,
per-user output rates with and without the initial wait, and total input
and output rates. Include reasoning in TTFT when the first reasoning
token starts the stream. Time to visible answer is a separate measure.

One historical run used the [large A3 deployment](v41-deployment.md#deepseek-v41-flash-on-a3)
with DP4 × TP4 P (64 slots), DP8 × TP2 D (512 slots), 1M context,
device Engram, prefix caching, HCCS, 512 GB of DDR per node and D FusedMoE.
This was a pre-merge build (Serving `8fd791a7`, Lib `019d61f8`).
At requested concurrency 64 the client reported 3,334 successes, six
cancellations and one error. The following measurements describe **the
same run**.

| Observation | Interpretation |
| --- | --- |
| 20.40 effective HTTP requests, 18.93 effective Decode requests, mean D batch 18.87 | Conversation dependencies and idle intervals limit offered work. Multiplying the per-user rate by 64 overestimates total throughput. |
| 59.05 ms mean adjacent D completions, 2.92 useful tokens per request-step | The steady estimate is about 20.2 ms/token. Check missed steps, clipping and delivery before using it as a client estimate. |
| 23.76 ms mean client ITL, 20.42 ms when weighted by generated intervals | Each short turn gets a full vote in the request mean. Compute the weighted diagnostic as total post-first-token time divided by the sum of `output_tokens - 1` for eligible requests. |
| 3,367,000 output tokens, 925.00 tokens/s | The measured phase including drain lasted about 3,640 seconds. The 3,600-second submission window gives a different denominator. |

At concurrency 96 on the same build, effective Decode concurrency rose
to 38.86. Mean ITL rose to 28.96 ms while total output rose to 1,532.94
tokens/s. The client completed 6,028 requests with 18 cancellations and
one error. The two runs reached different turns in the trace.

Use a saturated burst to measure execution capacity and the multi-turn
trace to measure service under the target demand. A faster step can
coexist with lower aggregate throughput when fewer requests are active.
Check both before changing a scheduling policy.
