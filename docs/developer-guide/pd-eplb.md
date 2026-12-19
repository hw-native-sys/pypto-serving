# EPLB with prefill/decode disaggregation

The EP16 P TP4 / D TP1 stress check with EPLB on both nodes passed all 24 requests against
the disabled reference, with 11 Prefill and 57 Decode commits during the check.
Eight repeats of each of three prompts produced identical text. Streaming
cancellation retired the source pin and destination reservation, subsequent
generation matched, and node descriptors remained stable. The disabled two-way
KV control also passed those checks. Four bounded baseline workloads completed 512 requests
with zero errors and 128 output tokens each. The same seeded corpus matched
between concurrency 2 and 16 at both nominal input lengths, 128 and 1024.
The matching enabled suite also passed all 512 requests, with every text and
output length equal to the disabled reference. Its capture interval recorded
205 P and 1452 D commits, with no safe-point installation deferrals. A separate
cancellation after subsequent D output confirmed a live IN_USE reservation
before disconnect, then retirement, matching recovery and stable descriptors.
Under the aggressive two-dispatch maintenance settings, throughput fell by
about 23%-28% across the four workloads. These single-replay stress measurements
do not establish benefit under production/default cost gates. The homogeneous
TP4/DP4/EP16 disabled control also passed 24 repeated/streamed requests and all
512 requests in the four bounded baseline workloads. All 256 paired texts and
token lengths matched between concurrency 2 and 16, and descriptors stayed
stable. Its P-only enabled short comparison passed all 24 requests against that
control, across 12 P commits and no D commits. All 512 longer responses also
matched, and active-D cancellation/recovery passed. That capture recorded
192 P commits and no D commits. Throughput changes ranged from -3.4% to +3.2%
versus the homogeneous disabled control; one replay does not establish stable
benefit. The D-only homogeneous check also passed 24 repeated/streamed responses
and all 512 benchmark comparisons, with active-D cancellation/recovery and stable
descriptors. It recorded 47 D commits in the short check and 1405 in the benchmark
capture, with no P commits. Throughput fell by 17.4%-22.0% against the homogeneous
disabled control under the same aggressive maintenance policy. The homogeneous
both-enabled stage passed the same 24 short and 512 benchmark comparisons and
active-D cancellation/recovery. Its short check recorded 12 P and 50 D commits;
the benchmark capture recorded 207 P and 1384 D commits, with no installation
deferrals. Throughput fell by 14.9%-20.3% against the disabled control. These
measurements also use one replay and frequent maintenance. The remaining role/topology,
in-flight DMA/failure and timing cases remain open.

The first homogeneous frozen stage passed the 24-request short check but failed
the longer comparison: one of 512 responses was empty in the nominal input-128,
concurrency-16 workload; all other outputs matched the disabled reference.
Decode logged a scheduling rejection because KV blocks could not be allocated
and external Prefill could not be recomputed locally. Each role retained its
single learned migration. This is a failed acceptance gate; the available log
does not identify the depleted cache group or establish a numerical migration
error. A separate diagnostic replay reproduced the rejection and captured five
active requests in partition 0: its CSA state and inner-state pools each had
344 owned pages and no free pages; the other three partitions each retained
all 344 pages free. Prefix-hit admission had no per-partition request cap,
while pool planning budgeted four requests per partition.

DSpark CLI and runner-generated cache specs now set
`max_requests_per_partition = ceil(max_num_seqs / attention_partitions)`. The
existing allocator skips saturated partitions during prefix lookup and admits
cold requests elsewhere. The total concurrency, cache rings, context bound and
memory target are unchanged. Host regression covers hot-prefix admission and
K7 growth of all 16 requests on EP8/EP16 with TP1/TP4. The device measurements
above predate this admission fix. A new baseline and all five homogeneous
controls use their own reference to verify output equivalence and measure the
final behavior; the failed runs remain retained. The post-fix disabled control
has now passed the 24-request short check and all 512 benchmark requests, with
zero errors and 65,536 output tokens. All texts and token lengths also matched
the prior disabled reference, including the 256 comparisons between concurrency
2 and 16. Both roles recorded zero migrations; cancellation/recovery and stable
descriptors passed in the short check. Post-fix enabled/frozen and EP8 acceptance
remain open.

The first EP16 P TP4 / D TP1 device check completed 24 requests and committed
12 Prefill and 57 Decode migrations, but failed strict repeated-output comparison.
Serial JSON requests also reproduced the variation. The original-kernel control
with EPLB disabled completed 24 requests, with zero migrations on both nodes,
but also failed repeated-output comparison. Each prompt appeared eight times;
the three prompts produced 7, 7 and 2 distinct texts respectively. Variation
therefore also exists without EPLB; the earlier dynamic check cannot establish
its cause. The two-way control above retains the same model, topology and
bounded workload. Separately, the shared KV projection's four-way FP32 atomic
sum reproduced 2 and 12 different outputs over 16 identical
device runs at 32 and 257 rows respectively. The two-way candidate was bitwise
stable at both shapes, and all 64 dispatches retained the original golden checks.
The shared operator now uses two partial sums.
The component and full-model controls support this fix for the measured inputs
and deployment. They do not establish equality for all batch geometries or
production workloads. Enabled checks continue to use the fixed disabled reference.

## Design assessment

The existing EPLB sequence remains suitable: collect valid target-model load,
plan on the CPU, drain local computation, migrate resident experts, upload every
rank's tables, and publish a local generation. PD adds a second independent
condition: native KV writes must be safely excluded during the migration.
Reclaiming inference outputs does not prove native DMA completion.

P and D can optimize independently because expert placement is local execution
metadata. Transferred KV, recurrent checkpoints and bootstrap hidden state have
logical model semantics. Their compatibility depends on the model/cache contract
and rank mapping, rather than the physical location of an expert. This property
is supported by the bounded EP16 P TP4 / D TP1 comparison across actual migrations.
The remaining role/topology cases still require their own output comparisons.

| Decision | Reason and consequence |
| --- | --- |
| Independent controllers and generations | P optimizes Prefill work; D optimizes normal Decode work. Neither node waits for the other's generation. |
| Stable cache/hidden regions | Expert migration changes target weight contents and maps without changing registered region addresses, sizes or fingerprints. Existing KV and prefix entries retain their normal lifetime. |
| Serialize migration with native KV DMA | No backend overlap guarantee has been established. Admission closes before the drain check and remains closed through table publication. |
| Independent progress on both roles | Completion, cancellation and permit retirement can proceed while the compute lane waits for maintenance. |
| Fixed drafter placement | Target statistics, replicas and migration do not include drafter experts. D bootstrap does not enter its normal Decode sample window. |
| Stop after partial installation | There is no rollback transaction for partially overwritten expert banks. Affected executors stop new computation and transfer admission while retaining confirmed cleanup paths. |

## Role and topology policy

P uses TP4 with EP8 or EP16. D accepts TP1 or TP4 with EP8 or EP16; independent
LM-head TP4 remains part of the DSpark PD deployment. Both public launchers use
K7, with target-only Prefill internally on P. The TP1 path has configuration and
real-module ABI coverage and the bounded EP16 asymmetric device pass above.
Homogeneous TP4 disabled, P-only, D-only and both-enabled controls passed the
bounded checks above; frozen and EP8 device acceptance remain open.

An omitted sample phase resolves to the node role. An explicit conflicting phase
is rejected. Windows and intervals count selected-phase dispatches, not requests
or generated tokens. Each sample owns the placement snapshot used at submission;
stale generations cannot feed a newly published layout.

Replica counts and migration budgets may differ. The current bounded dual-node
check uses EP16, P with 16 extra physical expert slots across the EP group, and D
with no extra slots. This exercises replication on P and pure rearrangement on D.
These stress settings are not a production recommendation.

## Maintenance and transfer transaction

```mermaid
flowchart TD
    A[CPU candidate ready] --> B[Check age, generation, cooldown and estimated benefit]
    B --> C[Stop new local compute submissions]
    C --> D[Drain compute, output reclaim and statistics]
    D --> E[Close local incoming and outgoing DMA admission]
    E --> F[Independent progress retires existing native writes]
    F --> G{Safe within wait budget?}
    G -- no --> H[Defer before any weight write]
    G -- yes --> I[Revalidate candidate]
    I --> J[Migrate six expert tensors]
    J --> K[Upload maps on all local ranks]
    K --> L[Publish local generation and reopen admission]
    J -- failure --> M[Poison executor and DMA gate]
    K -- failure --> M
```

The execution lane is the sole maintenance owner. D bootstrap and target-model
submissions use that lane and check the same transfer gate. CPU preparation and
communication progress remain separate from this compute boundary.

Every nonempty transfer reserves an outgoing source permit before asking D for
write authorization. D reserves an incoming permit before acknowledging a plan.
When D is busy, P returns its outgoing permit before retrying. This prevents a
waiting sender from indefinitely holding a permit that its own maintenance needs.
Already accepted transfers can submit and complete through independent progress;
closing admission does not cancel their permits.

P retires its permit only after definitive native completion or a known safe
rejection. D retires its permit after validated completion or confirmed source
stop. An HTTP disconnect, timeout, missing reply or compute completion cannot
prove that native writes stopped. Uncertain transfers retain their permits and
existing pin/quarantine ownership. Maintenance therefore postpones or fails
instead of borrowing or releasing their regions.

Control protocol version 5 carries this admission handshake and Agent Session Scheduling metadata. All participants
must use the same version. EPLB generation is deliberately absent from the
transfer contract; PD boot, allocation and lease generations retain their own
meaning. The PD Router uses direct internal HTTP connections, so ambient proxy
variables cannot redirect node health, generation or cancellation operations.

## Capacity and cost policy

Physical expert capacity is fixed before compilation and weight allocation.
Replica weights, maps, counters, maintenance receive windows and scratch are
resident before the cache free-memory snapshot. Provider, bootstrap and ring
resources must also fit each node's independent memory budget. No migration may
borrow a registered or leased KV region.

For the current INT8 storage layout, a six-tensor expert occupies
`3 * D * I + 4 * (2 * I + D)` bytes: three flattened INT8 weight matrices and
three FP32 scale arrays. Receive payload per rank is this size multiplied by
local physical slots, in addition to synchronization and runtime overhead.
`max_migration_bytes` limits a plan's payload; it is not an HBM capacity limit.
The existing free-memory admission remains necessary.

The wait budget covers output drain and transfer exclusion before installation.
A timeout there defers the candidate. Once writes start, failure is fatal rather
than an ordinary timeout/retry. Candidate age and generation are checked again
at the maintenance boundary. Cooldown limits successive pauses. A configured
successful-rebalance cap freezes the learned placement and stops load collection.

The amortization gate compares predicted gain over a configurable horizon with
previously measured maintenance pause, scaled by payload size and a margin.
Its selected-phase dispatch wall-time estimate includes more than MoE kernel
execution and can overestimate recoverable savings. It is a scheduling heuristic,
not evidence of net benefit. The first migration has no measured pause history.
Production tuning requires separate measurements on P and D.

After selecting the target expert set for a layer, the CPU planner solves a
rank assignment that maximizes retained expert slots. It then places retained
experts in their previous slots. Rank relabeling leaves the predicted load
objective unchanged and reduces the payload accounted by `layer_move_plan`.

Each source rank walks its own list of changed slots. Up to eight workers
share the outgoing copies. The rank signals its peers after all six tensors
for every outgoing slot have reached their receive windows. Once every rank
has finished reading, workers install the local slots in parallel. A second
per-rank signal follows the last install. Ranks with empty lists take part in
both barriers. The worker publishes the generation after all ranks have
completed the transfer and received their mapping updates.

On A2/A3 EP16, a one-layer W8A8 swap of all 272 slots (256 remote) took
102.30 ms with one copy worker per rank and 25.50 ms with the parallel
implementation. For two remote slots the times were 14.87 ms and 14.84 ms.
The input used 256 logical experts, 16 redundant experts and deterministic
weights with the checkpoint's 4,096 hidden and 2,048 intermediate units.
Each time is the median of 12 warm blocking worker calls. Control upload
and readback checks ran outside the timer. The cold call also allocates
persistent communication windows.

## Verification and remaining gates

Host tests cover role configuration, selected-phase collection, TP1/TP4 kernel
argument contracts, concurrent maintenance/progress, prefix combinations, busy
receiver retry, unknown native completion quarantine, partial-install failure,
and cleanup after a fatal executor result. Related feature regression recorded
534 passes with one known hanging async test excluded; the TP1 configuration/ABI
suite recorded 35 passes. These suites overlap and must not be added together.
A further 26 HTTP/coordinator checks pass after the direct PD client fix.

The current physical check uses a context bound of 2048 and frequent maintenance.
Its driver compares repeated and streamed output, verifies multiple commits
within the measured run, compares node descriptors, cancels a live stream, checks
source-pin/destination-reservation retirement, and tests subsequent generation.
The disabled and combined asymmetric controls passed the bounded check and
four longer workload comparisons; active D cancellation also passed.
The broader role/topology and failure/timing matrix is pending. See the commands in the
[deployment guide](../user-guide/pd-disaggregation.md#expert-load-balancing).

Acceptance still requires physical output/acceptance comparisons across different
P/D layouts and generations, prefix reuse, cancellation and recovery; the disabled,
P-only, D-only, both and learned-then-frozen controls; and the supported homogeneous
and asymmetric topologies. Performance measurements must distinguish idle/active
KV transfer and simultaneous/staggered maintenance. Retain raw TTFT, request-mean
TPOT tails, handoff times, migration/drain pauses, throughput and memory peaks.
Short correctness probes and host fault injection do not establish these results.

## Implementation map

| Contract | Main implementation |
| --- | --- |
| Role, topology and independent cost limits | `config/types.py::EplbConfig` |
| Snapshot ownership, age, cooldown and publication | `model/common/eplb/{controller,runtime}.py` |
| Compute drain, maintenance deadline and fatal cleanup | `serving/server/serving_worker.py` |
| Incoming/outgoing permits and exclusive DMA gate | `pd/maintenance.py::TransferGate` |
| Permit reservation, native completion and owner lifetime | `pd/worker.py::WorkerRuntime` |
| Remote authorization, retries, confirmed stop and quarantine | `pd/service.py::Service` |
| D bootstrap submission guard | `pd/adapter.py::DSparkExtension` |
| Fatal health/admission and request cleanup | `serving/engine/async_engine.py` |

No new public PyPTO/Simpler interface is required by this implementation. It
continues to require the PD owner-service, allocation-retain and completion
interfaces documented in the deployment guide.

## Deferred optimizations

The original port was measured on the skew dataset (4 loads x 512 requests, 16
redundant experts, one-shot rebalance). The enabled configuration pays a 2.28%
token-weighted static cost with no migration, and the rebalance recovers 2.74%
in steady state, so the net steady-state gain is approximately zero; the first
measured load additionally carries the 9 s maintenance pause.

The current DSpark kernel selects replicas in dispatch and publishes sampled
counts in the task that finalizes the receive counts. The runtime binds a
resident output on steps that skip collection. With per-step diagnostics off,
it requests counters only for dispatches that can contribute to the next
planning window. At the default 128-sample window and 1,024-step interval,
two intervals of successful sequential dispatches require 256 counter
readbacks. The CPU planner prepares the changed-slot routes and table updates
before the worker enters maintenance.

DeepInfer distributes layer histories and solves each layer on its EP owner.
Serving has a single CPU planner per executor. In the four-load A2/A3 replay
below, all ten candidates committed. Planning took 0.92 to 1.51 s and the
oldest candidate at readiness was 1.77 s into a 60 s age budget. The A2/A3
implementation therefore concentrates on fused routing, selective counter
readback and compact transfers within the exclusive maintenance period.
[DeepInfer EPLB implementation](https://github.com/deepseek-ai/DeepInfer/tree/68f0edbe7f273b2465303b014a5b763b0d3643df/deepinfer/model_executor/eplb)

An EP16 P TP4 / D TP1 replay on the 43-layer W8A8 checkpoint ran the same
512 distinct prompts four times per configuration, generating 32,768 output
tokens in each configuration. Both fixed configurations kept a positive migration budget,
used a step interval larger than the entire replay and logged zero commits.
The disabled run took 1,275.86 s, fixed placement with 16 redundant experts
took 1,283.60 s, and fixed placement with zero redundant experts took 1,297.47 s.
Weighting each load's relative cost per output token by its token count gives
+0.59% and +1.67%, respectively. The four loads shared one server start per
configuration. Independent, interleaved restarts measure run-to-run variation.

With the parallel transfer and default 128/1,024 window and interval, a
both-enabled replay generated the same 32,768 tokens in 1,264.56 s. A separate
disabled control on the same build took 1,299.52 s. Throughput increased from
25.22 to 25.91 output tokens/s (+2.76%) in this single paired run. All 2,048
responses matched the disabled reference text, token usage and finish reason.
Prefill committed once and Decode committed nine times. Their first pauses
were 532 ms and 804 ms, respectively. The following eight Decode pauses took
99 to 155 ms. An additional 512-request hot-set shift also matched. A 24-request
check on the Prefill host observed a submitted transfer still pinned after
disconnect and verified that both nodes subsequently released its resources.

1. **Static-cost reduction.** The target is at most 1% token-weighted overhead.
   The historical increase in median TPOT was 0.43-1.38 ms. Compare enabled
   fixed placement with disabled serving at zero and 16 redundant experts.
   Record the physical slot count, aligned metadata width, actual KV page
   capacity and maintenance workspace reserve in each run.
2. **Frozen placement before serving.** Calibrate with a representative
   workload in a separate short-lived process, dump the committed mapping, and
   start the serving engines with that mapping as the initial placement. Do not
   warm up inside the measured session: retained prefix-cache blocks and decode
   KV blocks reduce the KV headroom under the 3 GiB reserve, and repeated
   prompts can turn later requests into prefix-cache hits. This requires a
   committed-placement dump, a startup option to load an initial placement, and
   a calibration entry separate from the measured run.
3. **Placement quality.** The one-shot plan leaves `balance` at 0.831 (peak
   rank load 1.20x the mean). A global or cross-layer placement solver, and a
   zero-redundancy control that avoids the 17th slot, are the two directions to
   compare against the current temporal greedy plus b-matching repair.
4. **Rank-aligned concentration.** The skew dataset concentrates experts but
   spreads them across ranks (pre-migration peak 2.84x the mean). A placement
   experiment that concentrates the hot experts on one rank measures the
   single-rank blocked case and the recovery available from replication.
5. **Kernel-side EPLB path.** Measure dispatch and expert computation at the
   active token counts of the serving graph, including the extra local slot
   in the target and the fixed layout of the drafter.
6. **Measurement protocol.** Freeze the layout before the timed loads and
   report the first load separately from the steady state. Verify that the
   measured loads' KV metrics (`kv_cache_usage`, `prefix_cache_hits`,
   `preemptions`) match the no-warm-up baseline before accepting a timing.
