# DeepSeek V4.1-Flash optimizations

## Sliding-window indices during prefill

For a prefill segment with scratch storage and more than one query token,
`prepare_swa_window_metadata` builds one sequence of cache addresses. The
sequence starts with the visible history in the ring and continues with the
current tokens in scratch storage. Adjacent queries share most of these
addresses in their 128-token causal windows.

Short windows at the beginning are left-aligned and padded with `-1`.
Once a full window is available, each subsequent query takes a 128-entry
slice starting one position later. The final window of up to 128 scratch
entries carries the destinations used to restore the ring. Single-token
segments and segments without scratch storage use the existing per-query path.

## Resident RoPE tables during DSpark decode

The worker uploads the drafter's cosine and sine tables during initialization.
When recurrent decode receives those same two host tensor objects, it binds
the resident device tables directly. If either input is a custom tensor, or
resident DSpark buffers are unavailable, decode binds both supplied inputs.
Both optimizations are selected automatically when their conditions hold.

## DSpark decode host critical-path and ZOS optimization

With asynchronous Zero-Overhead Scheduling (ZOS) enabled across the PyPTO
runtime and Simpler shared-domain ordering, the NPU can overlap `step N`
execution with host preparation for `step N+1`. On long-context DSpark decode
workloads, host-side Python scans, per-block cache pinning, full page-table
staging, and eager device drains on request completion can exceed the NPU step
budget and re-serialize dispatch.

### First principles

Five principles guide the decode host optimizations across both steady-state
and dynamic arrival/exit serving:

1. **Pipeline-hiding inequality (`T_host(step N+1) <= T_npu(step N)`).**
   Asynchronous scheduling eliminates NPU dispatch bubbles only when the entire
   host critical path fits inside one NPU step and avoids mid-pipeline global
   synchronization. Any superlinear per-step host scan or synchronous device
   wait turns overlapped `chip.run.bind` calls back into serialized launches.
2. **Incremental maintenance over full recomputation (`O(B * L)` to `O(B + Delta)`).**
   Across consecutive decode steps, almost all metadata over `B` active requests
   and `L` historical KV pages stays unchanged: each request appends at most one
   new page per step, rotates at most a fixed sliding window, and only
   occasionally shifts rows on arrival or exit. Maintaining incremental state
   decouples decode host latency from context length.
3. **Lifetime-matched synchronization and accounting granularity.**
   Synchronization and profiling granularity should match the mutation scope of
   the underlying resource:
   - Sliding-window KV cache groups rotate or copy-on-write per step and keep
     per-block reference pinning (bounded by the small window size).
   - Full-history KV cache groups are append-only until request completion or
     preemption, so they can be fenced at request-ownership plus visible-length
     granularity instead of iterating every block on every step.
   - Tracing spans for snapshot retain and release are batched at step
     granularity rather than emitted once per request.
4. **Decouple logical ownership reclamation from device state reset.**
   When a request finishes or aborts while unrelated decode steps are still in
   flight, two resources have different reuse deadlines: CPU logical ownership
   (KV page ownership in the ledger, Engram host history, and in-flight upper
   bounds) must be released immediately in `O(1)` so surviving requests can
   reuse freed KV blocks, whereas device hardware state slots only need to be
   cleared before a subsequent prefill reallocates that slot. Deferring the
   hardware reset removes global pipeline drains on dynamic exits.
5. **Single source of truth and strict failure boundaries.**
   Avoid redundant validation across layers, keep shadow staging caches strictly
   consistent with physical device/host buffers across every mutation and error
   path (including slot-0 buffer aliasing and partial-write failures), clone
   caller-owned mappings before storing them, enforce exact `int` page types,
   and propagate permanent device wait/reset failures immediately as
   `ExecutorFatalError`.

### Implementation summary

| Optimization | Code boundary | Mechanism and dynamic-serving invariants |
| --- | --- | --- |
| Incremental ledger indices and `O(1)` in-flight bounds | `pypto_serving/model/deepseek_v41/task_args.py` (`RequestLedger`) | Maintain incremental `_non_sliding_index` and `_sliding_index` ownership maps plus `_in_flight_max_adv` / `_in_flight_min_adv` counters instead of rescanning all active requests on every step. `begin_decode` copies caller-owned `pages` into a fresh `MappingProxyType`. |
| Exact-range request pinning and batched snapshot spans | `pypto_serving/serving/memory/kv_cache.py` (`KvCacheManager`, `_RequestPinToken`), `pypto_serving/serving/sched/scheduler.py` (`Scheduler`) | Pin full-history KV groups with per-request `_RequestPinToken` objects that track each live snapshot's visible block count (`live_snapshots`) and isolate same-ID re-admission. Blocks appended after all live snapshots are freed immediately on release or out-of-order snapshot completion; sliding-window groups keep exact per-block pins. `Scheduler` batches `cache.snapshot.retain` and `cache.snapshot.release` into one span per step. |
| Deduplicated and incremental page-table validation | `pypto_serving/model/deepseek_v41/npu_runner.py` (`V41ModelRunner.prepare_decode`, `validate_page_tables`, `decode_requests`) | Skip redundant validation inside `decode_requests(validate_pages=False)` when `prepare_decode` has already validated the step, and incrementally validate only newly appended pages when the continuation prefix matches, checking exact `type(page) is int` to reject `bool` or `float`. |
| Per-slot incremental DSpark table staging | `pypto_serving/model/deepseek_v41/resident_resources.py` (`V41ResidentResources._stage_dspark_tables`, `_stage_dspark_decode`, `reset_request`, `close`) | Cache per-`buffer_slot` staged table slices using zero-copy NumPy views and precomputed `draft_rows`. Dynamic row shifts and vacated slots automatically rewrite changed entries and clear trailing rows with `-1`; partial write errors invalidate the cache entry; `reset_request` clears both physical draft rows and shadow cache entries (including `decode_slots[0]` aliasing); scalar decode metadata is staged via NumPy views with greedy sampling no-op avoidance. |
| Deferred hardware slot reset on dynamic exits | `pypto_serving/model/deepseek_v41/npu_runner.py` (`V41ModelRunner.release_finished_requests`, `_flush_deferred_resets_locked`), `task_args.py` (`detach_for_deferred_reset`, `finish_deferred_reset`) | When unrelated decode steps are in flight, detach finished requests' KV page ownership and Engram host state immediately and quarantine their hardware slots in `_deferred_resets`. Flush quarantined slots with a single `bindings.wait` at the next idle boundary or before prefill, re-checking state after waiting and propagating failures as `ExecutorFatalError`. |

### Measured impact

Verified on four Ascend 950DT cards (`TP1/DP4/EP4`, DSpark `K=3`,
`--max-num-seqs 8`) with the shared-domain ordering fix in PyPTO (`#3790`),
comparing before and after the decode host-path optimizations on a `4k`-token
input, concurrency-32, 128-output-token workload:

| Metric | Baseline | Optimized | Change |
| --- | --- | --- | --- |
| Overlapped `chip.run.bind` events (4 ranks) | 12 | 196 | 16.3x |
| Decode-to-decode overlap rate | 33.3% (5/15) | 84.3% (70/83) | +51.0 pp |
| Decode-to-decode NPU bubble (median) | 8.72 ms | 0.33 ms | 26.4x lower |
| `_stage_dspark_decode` host time (median) | 1.814 ms | 0.238 ms | 7.6x faster |
| `dispatch_decode - worker.submit` host gap (median) | 5.205 ms | 0.589 ms | 8.8x faster |
| `cache.snapshot.retain` per step | ~1.15-2.85 ms | 0.063 ms | ~37x faster |

Dynamic-serving correctness was additionally verified under a 60-request mixed
stress suite combining variable prompt lengths, shared prefix-cache hits,
mid-flight client aborts, and post-stress sanity checks (48/48 normal requests,
4/4 aborts, and 8/8 sanity requests passed without KV leaks or state
corruption), alongside unit regression coverage in
`tests/unit/model/deepseek_v41/test_decode_host_optimizations.py`.

### Scope and cross-model boundary

The `task_args.py`, `npu_runner.py`, and `resident_resources.py` changes are
scoped to `pypto_serving/model/deepseek_v41/`. The `KvCacheManager` and
`Scheduler` changes live in the shared serving layer:

- Single-pool models (such as Qwen3) do not use multi-group cache snapshots and
  continue along the unchanged single-pool path.
- Other multi-group models (such as DeepSeek V4 MTP) transparently inherit
  exact-range request pinning for full-history groups and step-batched snapshot
  spans while preserving per-block pinning for sliding-window groups and
  deferred-free semantics.
