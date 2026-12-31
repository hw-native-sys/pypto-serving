# Optimizing DeepSeek V4 Flash Serving on A3

For long, multi-turn requests, first count how many prompt tokens Prefill actually
executes. Then find the gaps between useful batches. On A3, a cache miss could
add dozens of forward passes, a limit on pending sends could cost an entire
batch, and copying one unused tensor back to the host could cost hundreds of
milliseconds **per batch**. Each needed a different fix.

This guide follows the W8A8 [DSpark](dspark.md) path from a single service to
separate Prefill (P) and Decode (D) nodes. It covers Serving decisions and the
interfaces to Lib that made them possible.

## Compare A3 settings

Check the CLI for the build you are testing. Four P groups with 16 slots
each need `--max-num-seqs 16` when the flag is per DP group. The historical
V4.1 A3 runs used a node-wide flag and passed 64 for the same capacity.
Both models use `--max-num-batched-tokens 8192` for an 8K budget per group.

| Explicit PD setting | V4 Flash DSpark | [V4.1 Flash](../deepseek-v41/a3-optimization.md) |
| --- | --- | --- |
| `--max-num-seqs` | Per DP group | See [flag scope by build](../deepseek-v41/a3-optimization.md#check-the-scope-of-each-setting) |
| `--max-num-batched-tokens` | Per DP group | Per DP group |
| P prefix recovery | Resume at a usable checkpoint | Replay up to 128 tokens before the history hit |
| Local DDR | Compressed history, index and checkpoint data | Complete C1A/C2A history with indices and scales |
| PD sampling | Greedy only | Greedy or stochastic |
| Speculative Decode | K5 or K7 | K5 |

## Where to look first

| Symptom | First measurement | Intervention that helped |
| --- | --- | --- |
| TTFT jumps with concurrency and D has small batches | P tokens recomputed per request, D reservations waiting for the first P transfer plan | Preserve usable checkpoints, limit early page commitments, restore evicted prefixes when DDR is available |
| The third chunk skips a batch | Gap from the second forward result to the third submit, free pages and outstanding sends | Account for transfer pins independently of the two compute slots |
| Device work looks short but each P forward is slow | Last rank's input staging, execution and output validation, bytes in each direction | Keep the activation in HBM, upload a compact embedding, overlap the next upload |
| A ready batch waits while later requests are inspected | Scheduler CPU before dispatch and time until the worker sees the batch | Dispatch ready work first, then prepare future requests |
| New streams stall while old ones generate | D reservation round trip, first-to-second output gap, old stream gaps | Prepare private state early and run device bootstrap immediately before the first Decode step |
| The client waits after D finishes | Last D result, last response event and P cleanup timestamps | Release the response once its data dependencies are satisfied |

Numbers below come from historical runs, some with local builds. Compare
**within** a row or experiment. Absolute values depend on the build used.
Controlled replays, whole-stack comparisons and host-only measurements answer
different questions. Their speedups do not add up. The measurements use
time to first token (TTFT) and time per output token after the first (TPOT).

For a code review, start with these files under `pypto_serving/`.

| Question | Implementation |
| --- | --- |
| What is ready to run now, and what can wait? | `pd/scheduler.py` in `_schedule_waiting`, `_choose_placement` and `prepare_after_dispatch` |
| Which pages are required to restart? | `model/deepseek_dspark/cache_capacity.py`, `cache_offload.py` and `serving/memory/tiering/manager.py` |
| What crosses the host/device boundary? | `model/deepseek_dspark/prefill_staging.py`, `prefill_activation.py` and `npu_runner.py` |
| What prevents the next step from starting? | `serving/engine/async_engine.py` and `serving/server/serving_worker.py` |

## 1. Follow one request through the service

```text
Router      accept ---- reserve on D ---- enqueue on P --------------------- stream to client
                              |               |                                   ^
P                             |             choose DP --> restore if needed       |
                              |               |                                   |
P compute                     |             chunk 1 ---- chunk 2 ---- final chunk + first token
P transfer                    |                write KV ---- write KV ---- final state + tail
                              |                                               |
D                       hold pages + drafter slot ------------------------ handoff
D compute                                                                    bootstrap --> verify --> ...
```

The Router carries control messages and responses. Transfer owners write the
payload directly into D's reserved buffers. A D reservation can be held through
the entire P queue, restore and forward. Count **reserved**, **handed off** and
**actually verifying this step** separately. A full reservation table can
coexist with an almost idle Decode engine.

### Start with the physical work

The earlier [MTP path](mtp-internals.md) established the value of
[overlapping preparation with reclaim](https://github.com/hw-native-sys/pypto-serving/pull/147)
and [building cache metadata in batches](https://github.com/hw-native-sys/pypto-serving/pull/216).
In its 32-sequence profile, median Decode preparation fell from 12.74 to
5.85 ms and Prefill preparation from 22.44 to 11.10 ms. These measurements
belong to MTP. The [DSpark runner](https://github.com/hw-native-sys/pypto-serving/pull/213)
applied the same ideas to a different execution layout.

- [Pack Prefill](https://github.com/hw-native-sys/pypto-serving/pull/237)
  within the physical shape and retain the per-request offsets. Count real rows,
  padding and the last row used for each request's logits separately.
- Keep [LM-head state](https://github.com/hw-native-sys/pypto-serving/pull/249)
  on device. [Build Decode metadata in batches](https://github.com/hw-native-sys/pypto-serving/pull/250)
  in the selected execution slot. Reuse stable table rows only while the
  request, page mapping and row extent still match. Refresh live positions and
  invalidate stale padding when the batch shrinks.
- [Overlap independent preparation](https://github.com/hw-native-sys/pypto-serving/pull/269)
  with the previous step. Keep each slot alive through its last reader. Bind
  leases, sampling constraints and other mutable state at the point of use.

These are foundations. The historical runs did not isolate a tokens/s gain for
each one. [Prepacked weights](dspark.md#optional-prepacked-target-weights)
and [JIT cache reuse](../../developer-guide/jit-cache.md) reduce startup work.
Time cold start, warm restart and warmed inference separately. Prepacked
sidecars must match the weight layout. A reusable compiled program still
needs to bind the actual devices and buffers at startup.

### Split P and D for the right workload

[Independent topologies](https://github.com/hw-native-sys/pypto-serving/pull/278)
and the [unified Router](https://github.com/hw-native-sys/pypto-serving/pull/291)
let P use wide tensor parallelism for long chunks while D processes more
sequences in parallel. In an early 32-device K=7 replay of 160 requests, P
stayed DP4 × TP4. Moving D from DP4 × TP4 to DP16 × TP1 with LM-head TP4
reduced mean TPOT from 46.30 to 35.48 ms and increased
output from 142.46 to 177.88 tokens/s. Two ordinary replicas delivered
248.13 tokens/s with 58.93 ms TPOT in that study. Admission limits differed.
Choose the service layout against the latency target and offered traffic.

Early PD prototypes also paid for thousands of fragment descriptions per
request. In a host replay, compact encoding reduced one 3,014-fragment
control message from 1,217,444 to 53,392 bytes. Together with batched
completion polling, acknowledgements and other control changes, mean cold
TTFT at concurrency eight fell from 18.58 to 12.74 s for 1,024 input and
128 output tokens. Once data movement and compute dominate, repeat the
measurement before optimizing metadata again. A later metadata-only replay
delivered 453.67 and 453.49 tokens/s at the same offered rate.

## 2. Avoid recomputing the prompt

### A usable prefix needs a restart point

With [grouped caching](https://github.com/hw-native-sys/pypto-serving/pull/246)
and [PD prefix reuse](https://github.com/hw-native-sys/pypto-serving/pull/303),
P and D benefit independently.

| Consumer | What makes a hit usable | Work saved |
| --- | --- | --- |
| P | Continuous compressed KV (`cmp_c4`, `cmp_c128`) and index data, plus the rolling `ori` window and HCA, CSA and CSA-inner state at a valid checkpoint | Forward passes up to the restart point |
| D | Compatible compressed history and index pages already present on D | P-to-D history bytes for those pages. Final rolling data, state and bootstrap inputs still have to arrive |

For example, four families of requests shared **48,000** input tokens. With an
8,192-token checkpoint interval the first branch in each family could resume at
40,960 and replayed 7,040 shared tokens. Publishing the observed branch point
allowed later branches to resume at 48,000. Of 40 requests, four were cold,
four used the periodic checkpoint and 32 used the exact shared boundary.

| Frozen workload | Actual P tokens executed | Native MiB/request | Mean TTFT |
| --- | ---: | ---: | ---: |
| 48,000 shared tokens | 1,960,160 → 260,320 | 347.49 → 90.87 | 22.74 → 3.86 s |
| 64,512 shared tokens after priming | 786,480 → 19,504 | 412.86 → 29.63 | 32.69 → 1.85 s |

These runs used different machine pairs and software revisions. The direct
evidence is the number of saved rows and bytes. Cold traffic paid a small
overhead and hot-case TPOT barely moved (28.91 → 29.17 ms).

Validate what the kernel **actually wrote** at a restart point. For example,
a compressor publishing only the tail of a tile may leave an earlier
checkpoint inside that tile incomplete. An allocated page and a processed
token count do not prove that the required state rows were materialized.

### Size and evict each physical pool deliberately

Compressed history, index, rolling windows and states have separate page
pools. An abundance of one cannot cover a shortage of another. Size state
rings for the live window and compressor requirements. On D, avoid loading
weights only P uses. Together with heap and retention changes, one deployment
increased D cache budget from 8.75 to 24.92 GiB per device. The same traces
already fit, so hit rates and transfer bytes stayed flat. Capacity pays off
when it moves a real eviction boundary.

On release, place eligible tail pages ahead of earlier shared pages **within
the release batch**. Batch checkpoint invalidation and list operations. Keep
eviction priority approximate and lookup validity exact. Losing one checkpoint
can still leave history usable from another checkpoint or DDR. An unreferenced
page may still be a cache hit. A page pinned by compute or transfer cannot be
reassigned just because the request left the HTTP queue.

### Let DDR extend the useful working set

[DDR offload](https://github.com/hw-native-sys/pypto-serving/pull/319),
[native shared buffers](https://github.com/hw-native-sys/pypto-serving/pull/342)
and [cross-DP reuse](https://github.com/hw-native-sys/pypto-serving/pull/362)
address three different costs.

1. Allocate and register the host pool once. Copy owners use compact span
   descriptions and direct asynchronous 2D copies. Combine pages or layers
   according to layout. A batch size cap is an upper bound, so a small transfer
   can start immediately. Keep the source pinned until completion.
2. Share compatible entries by content across DP groups on the same node.
   Preserve TP lane correspondence. Restore only missing pages into exclusively
   held destinations. Publish a hit after every required part is complete.
3. Probe candidates without mutating the cache. Reserve enough space in **each**
   pool for both the restore and first chunk. Batch replacement-policy updates
   after selection. Avoid rescanning the full prefix on every retry.

In the original STORE diagnostic, one owner spent 31.39 ms on buffer creation
and registration versus 10.36 ms on copy and stream synchronization. This
was a good reason to move registration to startup before tuning DMA size.

After natural HBM eviction, a P request restored 24,448 tokens from DP1 to DP0
(680.52 MB). D restored 24,576 tokens from DP4 to DP8 (153.08 MB). A mixed D
hit copied only 49.43 MB. Replaying the same requests hot added no LOAD bytes.
This is a stronger check than seeing a directory hit or a fast HTTP response.

One 500K-token hot lookup illustrates the CPU cost even when no LOAD is needed.
Sharing the DDR boundary lookup across candidate groups within one decision
and batching LRU updates reduced host replay time from 220 to 32 ms. In a
separate three-repeat device comparison with scheduling changes included,
mean P queue entry to first batch fell from 315 to 46 ms. Both versions hit
499,840 tokens. The corresponding 16-request cold-heavy test was essentially
flat at 12.38 → 12.40 s TTFT.

**Two tempting alternatives failed the end-to-end test.** Packing reached
over 30 GB/s for the contiguous copy but roughly 2 GB/s including gather and
scatter in one prototype. Two copy streams barely changed a fragmented mixed
workload (154.80 → 154.91 ms) and hurt a 256 MiB-per-direction case
(24.71 → 47.37 ms). Keep the copy owner asynchronous with respect to compute.
Measure queue, planning, submission, completion and unpin separately before
adding streams.

## 3. Keep the next Prefill chunk moving

### Separate compute slots, transfer pins and response completion

In the [pipelined PD path](https://github.com/hw-native-sys/pypto-serving/pull/342),
two compute slots let the host prepare batch B while batch A runs. A completed
chunk can still have pages pinned for transfer. Treating two slots as a limit
of two outstanding chunks made this sequence possible.

```text
                         batch n       batch n+1      batch n+2      batch n+3
Fixed send limit         chunk 1       chunk 2        other work     chunk 3
Reason to wait                         chunk 1 still sending + chunk 2 in use

Page/queue accounting    chunk 1       chunk 2        chunk 3
Transfer pins                          [chunk 1 until confirmed]
                                         [chunk 2 until confirmed ...]
```

Prioritize continuation on its original group. Charge queued and outstanding
sends against send capacity. Check free and safely evictable pages, including
copy-on-write needs. If one group is short, hold that request and let other
groups run. Transfer completion releases the transfer reference. The compute
reference has its own lifetime.

In two 16-request traces with the same small P pools, **9 of 12 → 0 of 12**
cold requests had another batch between their second and third chunks. The
mean second-result to third-submit gap fell from **1,284 to 28 ms**. A slow
receiver can still apply real backpressure.

Apply the same reasoning to the response. Once D has accepted the handoff, P
can finish independent local cleanup off the client path. In a 12-request
trace, the difference between the client's first-to-last content interval and
D's first-dispatch-to-last-reclaim span fell from 2.753 to 0.086 s. D's own
span changed only from 3.510 to 3.480 s. Keep the transfer confirmation and
source lifetime checks even when the response no longer waits for cleanup.

The same logic applies to publishing output. With asynchronous scheduling,
[deferred publishing](https://github.com/hw-native-sys/pypto-serving/pull/456)
can put the next dispatch ahead of detokenization and parsing. Check which
deployment actually uses a detokenizer process. A separate process adds IPC,
and delayed publication can affect client-visible gaps even if the NPU is busy.

### Remove bytes before trying to hide them

The original Prefill input/output tensor `x_hc` held four FP32 copies of
each input embedding. At 8,192 rows and hidden size 4,096 that is
`8192 × 4096 × 4 lanes × 4 bytes = 512 MiB` per rank. The host uploaded and
read back **8 GiB each way** across 16 ranks. The next chunk starts from its
own embeddings. The host needs the sampled result, and the drafter needs a
specific hidden tail captured separately. Neither consumes the full returned
activation.

The first experiment kept `x_hc` in HBM. A synthetic-weight replay used a real
16K KV prefix and the next 8K chunk, one active DP group and the same compiled
forward. Medians over three timed repetitions show where the time went.

| Interval (ms) | Host input/output | Resident FP32, serial upload |
| --- | ---: | ---: |
| Host staging through result, including upload | 1,104.98 | 740.17 |
| L3 submit through result | 1,059.48 | 677.79 |
| Last returning rank, runner execution | 654.75 | 657.97 |
| Last returning rank, validation including readback | 229.33 | 0.02 |

The execution time stayed almost flat. Moving upload outside L3 changed the
timing boundary, so the first row is the fairest comparison. Next, uploading
into an alternate slot while the current forward ran reduced the interval for
**two** adjacent chunks from 1,512.02 to 1,460.31 ms.

[Serving #415](https://github.com/hw-native-sys/pypto-serving/pull/415)
combined the resident workspace from
[#413](https://github.com/hw-native-sys/pypto-serving/pull/413) with the
compact input from [#416](https://github.com/hw-native-sys/pypto-serving/pull/416) and
[Lib #2092](https://github.com/hw-native-sys/pypto-lib/pull/2092). The four
lanes are identical **at input**. Upload one BF16 row and expand it on device.
That costs 64 MiB per rank, 1 GiB per node and no full activation readback.
Two compact input slots overlap the next upload with compute. The shared
expanded workspace must wait for its final reader, including tail capture
when required. Clear stale padding when reusing a shorter slot.

The merged Lib pin also includes [long-context Prefill kernels](https://github.com/hw-native-sys/pypto-lib/pull/2140)
and [K=5 bootstrap row alignment](https://github.com/hw-native-sys/pypto-lib/pull/2189).
The three-way replay below predates that final pin.

| Same 16 prompts and continuations | FP32 two slots | BF16 serial | BF16 two slots |
| --- | ---: | ---: | ---: |
| Mean TTFT (ms) | 6,589 | 6,539 | 6,304 |
| Exposed P host preparation, sum over 12 batches (ms) | 370 | 168 | 72 |
| Mean TPOT (ms) | 15.60 | 15.01 | 14.99 |

All three produced matching text and four verified P restores. The last two
columns isolate the smaller incremental benefit of overlapping BF16 uploads.
One shared output missed a requested marker, so text parity alone does not
establish model accuracy.

Compare like batch shapes. In the BF16 trace, one group executing 8K took
728 ms and four groups executing 32K averaged 1,062 ms. The physical upload
size was unchanged. Useful input throughput rose from about 11K to 31K tokens/s.
The groups share EP16 expert work. A longer forward under load alone cannot
identify an individual slow operator.

### Dispatch ready work before preparing later requests

In the same PR, P first packs continuations and ready requests. It can still
fill space in this batch. Work useful only to **future** batches, such as
checking alternate groups, reserving pages and issuing restores, follows
worker dispatch on the same engine thread. An immediately runnable HBM hit
covering at least a chunk can skip the wider search when even the best
possible restore cannot reduce the number of remaining rounds.

On the 16-request replay, pre-dispatch scheduling CPU totaled 209.52 → 121.05 ms.
Mean TTFT moved 6.346 → 6.234 s, and 3.671 → 3.308 s on the four continuations.
Mean P forward time stayed near 916 ms. TPOT moved 14.89 → 15.28 ms. This
change saved time before dispatch and left real restores overlapping compute.

## 4. Make Decode admission cheap without interrupting generation

### Measure how often a request makes progress

In an early 160-request replay, asynchronous control, handle reuse, range-based
transfer plans, a smaller state handoff and a smaller D token budget together
cut P-to-D application bytes from 247.03 to 10.97 GB. D went from having no
batch in flight for 25.53% of the measured interval to 0.19%. Mean host step
duration **increased** from 162 to 174 ms, but consecutive completions for
the same request came 216 → 121 ms apart. TPOT fell 77.14 → 42.71 ms with
almost unchanged acceptance. Steps can overlap. Count the time between
completions as well as the duration of each step.

### Reserve early and keep bootstrap next to the first step

[Decode admission and preparation](https://github.com/hw-native-sys/pypto-serving/pull/362)
can handle a host-only state reservation while an older batch awaits result
reclaim. Prepare the first batch's private metadata in an available slot.
Run device bootstrap immediately before that batch's first verification on the
same worker. A separate bootstrap submission competed for shared scratch and
introduced another scheduling gap.

| 16 generating streams plus 44 arrivals | Original | Separate bootstrap | Host preparation, adjacent bootstrap |
| --- | ---: | ---: | ---: |
| New stream mean TTFT (ms) | 696.37 | 577.56 | 614.45 |
| New stream first-to-second SSE segment P95 (ms) | 350.95 | 454.82 | 341.92 |
| Whole run output (tokens/s) | 510.10 | 507.93 | 490.47 |

With adjacent bootstrap, mean reservation time fell from 186.56 to 60.72 ms.
All 41 arrival waves finished host preparation before the preceding result
returned. This helped admission latency. Whole-run TPOT barely changed
(41.32 → 41.12 ms) and throughput fell 3.8%. Track existing streams as well
as new ones when evaluating an admission change.

Before ranking D groups by prefix hit, check page capacity and **drafter slots
in that group**. A targeted test held 16 slots on the hot group and placed
the 17th request elsewhere. With all 256 held, the next request waited and
woke on release. A temporary refusal before placement can return to the
Router queue, moving from position 5 toward 1 under the original deadline.
The current Router can also [queue before dispatch](../deepseek-v41/a3-optimization.md#identify-where-admission-stopped)
when D reports a running limit. Count those waits separately from retries.

In a combined placement and admission revision at C128, drafter lease errors
fell from 79 to zero and `503 no_available_backend` responses from 219 to zero.
More requests completed, changing the population used for latency percentiles.
TTFT P95 fell 793 → 563 s while the median rose 293 → 351 s. There were still
134 drain cancellations and one disconnect. The formal run did not exercise
the full-queue retry branch, which required the targeted test above.

### Separate host waits from useful Decode work

Split `submit()` into predecessor wait, host graph construction and dispatch.
Split `result()` into remaining execution, native completion and host delivery.
In one trace 52.56 of 83.64 ms in submit waited for prior work. Much of the
previous result tail already overlapped the next graph. Summing those waits
would overstate the saving available from a host rewrite.

Measure **tokens accepted per step** alongside step latency. For
two matched requests with 512 input and 128 output tokens each on ordinary
Serving, switching from K=7 to K=5 reduced host step time from 251 to 244 ms
but reduced raw accepted tokens from 7.72 to 6.00. TPOT rose
18.67 → 23.16 ms. Tune K on representative prompts and concurrency.

## 5. Choose a scheduling policy for the available memory

### DDR enabled

For feasible P groups, estimate the earliest finish. Earlier compute and a
new restore can overlap, so start with the **larger** of remaining group work
and queued restore time, then add the remaining compute rounds. Charge only
the missing bytes. Assigning a request starts its asynchronous restore and
holds pages. Other groups can proceed. A restored request joins its group's
compute queue when its own KV and state are ready, even if another restore
started earlier.

Compare capacity settings on the **same** working set. These paired one-hour
AgentX runs used the same build, model, machines, thinking setting and
workload configuration. Each arrow goes
from DDR off to **800 GB per node**. Prefix caching stayed enabled throughout.

| Concurrency | P token-weighted hit rate | Mean TTFT (s) | Total output (tokens/s) |
| ---: | ---: | ---: | ---: |
| 32 | 93.91% → 95.97% | 6.35 → 5.45 | 404.47 → 421.56 |
| 64 | 31.00% → 96.08% | 445.99 → 14.66 | 103.68 → 676.73 |
| 128 | 8.62% → 91.49% | 1,159.38 → 198.35 | 117.67 → 534.37 |

At C32, HBM already held most reusable history. At C64, matching 69 turns by
trace, turn and input length showed mean P recomputation falling from about
199K to 5.7K tokens. D hit 98.83% in both matched sets. The extra work fed to
D raised mean inter-token latency (ITL) across the run from 24.12 to 36.78 ms
while total output increased more than sixfold. **A faster ITL can mean a
starved Decode engine.** Closed-loop traffic also changes which turns finish
within the hour. At C64, 338 requests succeeded with DDR off and 2,276 with
DDR on. The two runs had two and three errors respectively, with 59 and 20
additional requests cancelled at drain. The throughput ratio describes the
whole workload.

### HBM only and the registration barrier

A later 16-request regression shows why a faster forward can lose end to end.
Mean summed P forward time per request fell 202 ms, but P queue entry to first
forward grew 655 ms. Seven of eleven subsequent batches missed the previous
batch's scratch-release time, up from zero. Mean TTFT rose 652 ms. Measure
the delay **before** the first forward, between chunks and after the last one.

**Current worker behavior.** Since [#459](https://github.com/hw-native-sys/pypto-serving/pull/459),
the [worker](../../../pypto_serving/serving/server/serving_worker.py) registers
fresh IDs while reclaiming earlier results. A command waits at the registration
barrier if any new ID is still cached or pending Prefill or Decode reclaim.

**V4 HBM-only policy.** [#442](https://github.com/hw-native-sys/pypto-serving/pull/442)
limits running plus prepared requests for grouped, chunked P with prefix
caching on, DDR off and DPLB off. The [PD setting](../../../pypto_serving/pd/config.py)
`pd.prefill_hbm_admission_limit` defaults to eight across the node. Requests
waiting globally hold no P pages. V4 prefers a long reusable local prefix,
but an idle group can win when the hit would be replayed or saves only one
alignment block without saving a chunk. V4.1 uses its own placement policy.

For example, a 256K prompt with a reusable 248K prefix needs one 8K chunk
on its home group and 32 chunks on a cold group. Waiting one round can be
cheaper than immediately occupying an idle group. The scheduler can fill
that group with a request that finishes this round. It allows one bypass
per round, shrinks the five-request lookahead after each bypass and resets
the window when the head changes.

In a later HBM-only C64 comparison on the same machine pair, P hits rose
20.82% → 75.13%, recomputation fell 119,971 → 33,285 tokens/request, mean TTFT
fell 325.93 → 105.51 s and output rose 135.30 → 361.57 tokens/s. D hits stayed
near 96%. For 86 matched turns with bounded timestamp uncertainty, about 93%
of the TTFT saving preceded the first transfer plan. That interval includes
queueing, preparation and first-chunk work. **This is whole-stack evidence.**
Serving, Lib and the runtime changed. The measured build used 16 admissions
during warmup and eight during measurement. The merged policy applies its limit
from startup. The run needed additional cleanup after measurement.

Link verification, retry and failure retirement in #442 need
separate reliability checks. A faster healthy-path benchmark cannot establish
safe handling of a lost completion.

## 6. Repeat the investigation on a new revision

### Freeze the shape and change one variable

Record model and tokenizer revisions, Serving, Lib, PyPTO, Simpler, compiler,
accelerator variant, physical page counts per pool, K, thinking mode and
the exact build used for each run. Start from the
[PD deployment guide](../../user-guide/pd-disaggregation.md) and
[offload guide](../../user-guide/kv-cache-offload.md).

The late K=5 experiments used 16 devices per node, EP16 and asynchronous
scheduling. Check the argument scope for the revision under test.
[#404](https://github.com/hw-native-sys/pypto-serving/pull/404) changed
explicit batch and sequence limits to **per DP partition**.

| Role | Topology | Historical node totals, tokens / sequences | Equivalent explicit per-DP budgets |
| --- | --- | ---: | ---: |
| P | DP4 × TP4, 8,192-token chunk | 32,768 / 16 | 8,192 / 4 |
| D at C32 or C64 | DP16 × TP1, LM-head TP4 | 768 / 128 | 48 / 8 |
| D at C128 | Same D topology | 768 / 256 | 48 / 16 |

With K=5, each full verification uses six positions. A budget of 48 allows
eight full verifications per group per step. Some of the sixteen admitted
sequences can therefore be waiting for compute while holding pages and slots.

### Use the smallest workload that can disprove the claim

1. **Transfer or kernel change.** Warm up, build 16K of real KV, then time
   two adjacent 8K chunks. Compare one active group with four. Record bytes
   per rank and wall time from preparation through the final result.
2. **Scheduling or cache change.** Warm all four groups and drain. Send four
   independent 24,576-token prompts at each of 0, 1 and 2 seconds, with 256
   output tokens each. As each first-wave request finishes, immediately
   replay its prompt plus its actual output. These four continuations bring
   the total to 16. One useful small-pool run had 393 pages per compressed
   history/index pool per P group and 50 GB of DDR per node. Calibrate from
   actual pages. Verify natural eviction, restore bytes, checkpoint boundary,
   resumed position and output parity. Also replay hot and check for zero
   extra LOAD bytes.
3. **Decode admission.** Keep 16 streams generating while 44 new ones join.
   Check actual overlap, time to first and second segments, and gaps in the
   old streams. A single burst cannot exercise repeated admission.
4. **Service throughput.** Restart between settings and use the
   [V4 client sequence](#run-the-v4-agentx-workload) below. Match conversation
   turns as well as aggregate rates.

### Run the V4 AgentX workload

The [paired DDR runs](#ddr-enabled) used AIPerf 0.12.0 with the
`inferencex-agentx-mvp` scenario and this
[WEKA dataset revision](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126/tree/23f152f6f0f9399a85901b89a6458def0ef16729).
Use the topology above, P/D memory utilization 0.90/0.95, thinking high,
greedy sampling and detailed tracing off. Set `--kv-offload-bytes` on
**each** node to 0 or 800000000000. Export `ROUTER_URL` (base URL without
`/v1` or a trailing slash), `MODEL_DIR` (the V4 tokenizer directory) and
`ARTIFACT_DIR` (a fresh output directory). Register the model as `dsv4`.

Warm the four P groups in parallel from a Serving environment.

```bash
python - <<'PY'
import json
import os
from concurrent.futures import ThreadPoolExecutor

import httpx
from pypto_serving.model.tokenizer import load_tokenizer

tokenizer = load_tokenizer(os.environ["MODEL_DIR"])
line = "A library catalogue records titles, authors, editions, shelf marks, and reference notes.\n"
ids = [tokenizer.encode(f"v4-warm-{i}.\n" + line * 1700)[:16384] for i in range(4)]
assert len({tuple(row[:128]) for row in ids}) == 4
prompts = [tokenizer.decode(row, skip_special_tokens=False) for row in ids]
assert all(len(row) == 16384 and tokenizer.encode(p) == row for p, row in zip(prompts, ids))

def warm(prompt):
    body = dict(model="dsv4", prompt=prompt, max_tokens=256, seed=1024,
                temperature=0, stream=True, ignore_eos=True)
    response = httpx.post(os.environ["ROUTER_URL"] + "/v1/completions",
                          timeout=600, trust_env=False, json=body)
    response.raise_for_status()
    data = [s[5:].strip() for s in response.iter_lines() if s.startswith("data:")]
    assert data[-1] == "[DONE]"
    events = [json.loads(s) for s in data[:-1]]
    assert all("error" not in event for event in events)
    usage = events[-1]["usage"]
    assert (usage["prompt_tokens"], usage["completion_tokens"]) == (16384, 256)
    assert events[-2]["choices"][0]["finish_reason"] == "length"

with ThreadPoolExecutor(max_workers=4) as pool:
    list(pool.map(warm, prompts))
PY
```

Confirm four distinct P groups in the logs and drain both nodes. Check
that a streaming chat response includes reasoning, usage and `[DONE]`.

```bash
curl -fsSN --noproxy '*' "$ROUTER_URL/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"dsv4","stream":true,"max_completion_tokens":192,"messages":[{"role":"user","content":"Find the smallest positive integer divisible by 18, 24 and 45. Give a brief answer."}]}'
```

Drain again. In the AgentX client environment run **one** profile
command. The scenario schedules its own trajectory warmup before the
3,600-second profiling phase. Verify both phases in `logs/aiperf.log`.

```bash
C=64  # Set to 32 for the other stock-client run.
aiperf profile \
  --scenario inferencex-agentx-mvp --url "$ROUTER_URL" \
  --model dsv4 --tokenizer "$MODEL_DIR" --endpoint-type chat \
  --public-dataset semianalysis_cc_traces_weka_062126 \
  --concurrency "$C" --use-server-token-count --streaming \
  --extra-inputs ignore_eos:true --cache-bust first_turn_prefix \
  --benchmark-duration 3600 --random-seed 20260707 \
  --max-context-length 1048576 --no-gpu-telemetry \
  --request-timeout-seconds 14400 --artifact-dir "$ARTIFACT_DIR" --ui simple
```

**Historical C128 exception.** Both DDR-on and DDR-off runs used a modified
client that paused issuance only during warmup at 96 in-flight requests.
Each completed 146 warmup requests and then measured at concurrency 128.
Record stock `C=128` runs separately because their warmup pacing differs.
The [V4.1 example](../deepseek-v41/a3-optimization.md#read-an-agentx-result) uses a
different seed and explicit stochastic sampling. V4 DSpark PD rejects
`temperature:1.0`.

### Read the trace without double counting

- Join request ID and chunk range to physical step, DP group, rank and run
  epoch. A shared batch counts once for device occupancy. Calibrate clocks
  before subtracting timestamps across hosts. Compare late continuations from
  their own arrival time. A faster D can send the continuation back earlier
  while P is still busy.
- For each preparation, intersect its interval with the **union** of earlier
  useful execution intervals. Divide total overlap by total preparation time.
  Report exposed milliseconds too. A host-visible submit-to-result window
  includes runtime and IPC time. Label it separately from device execution.
  Check when input, pages, previous scratch reader and the worker were all
  ready to find the dependency that delayed the next launch.
- Count actual P forward rows, native transfer bytes, D verification width,
  accepted tokens and successful outputs. Report failures and end-of-window
  cancellations. With thinking enabled, TTFT includes reasoning. Time to
  first visible answer (TTFO) needs its own sample count.
- Compare tracing off, light event timing and tracing off again. In one
  36-request check, steady host steps averaged 102.15, 102.64 and 101.82 ms
  respectively. Use [detailed profiling](../../developer-guide/profile.md)
  only on short replays.
  Drain transfers and requests, stop Router, P and D in order, and verify
  worker exit, released device memory and the backing storage of the DDR pool.
