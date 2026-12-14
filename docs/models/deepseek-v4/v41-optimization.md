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
execution with host preparation for `step N+1` across ping-pong decode slots.
On long-context and high-concurrency DSpark decode workloads, host-side Python
scans, per-block cache pinning, full page-table staging, eager device drains on
request completion, per-request tensor extraction, and in-process output
detokenization/parsing can exceed the NPU step budget and re-serialize
dispatch.

### First principles

Six principles guide the end-to-end decode host optimizations across both
steady-state and dynamic arrival/exit serving:

1. **End-to-end pipeline-hiding inequality (`T_host(step N+1) <= T_npu(step N)`).**
   Asynchronous scheduling eliminates NPU dispatch bubbles only when the entire
   host critical path — spanning worker completion (`consume_dspark_decode_outputs`),
   worker-to-engine result IPC, scheduler update and next-step scheduling,
   engine-to-worker command IPC, worker preparation (`prepare_decode`), and
   runtime bind — fits inside one NPU step without mid-pipeline global
   synchronization. When `T_host` exceeds `T_npu`, ping-pong slots slip out of
   phase (for example overlapping only one of two slots or re-serializing
   `chip.run.bind` completely).
2. **Isolate non-critical output publishing from the scheduling critical path and GIL.**
   Incremental detokenization, `stop_strings` checks, reasoning/tool-call
   parsing, and step-level observability updates do not affect the next step's
   batch composition or KV cache allocations (only `scheduler.update_from_output`
   and scheduling worker frees for already-finished requests do). Deferring
   output publishing and step-level metrics until after `_try_dispatch_step`
   hides them behind the next NPU launch, and offloading detokenization/parsing
   to a dedicated child process (`DetokenizerClient` / `DetokenizerEngine`)
   removes CPython GIL contention against `multiprocessing.Queue`'s background
   `QueueFeederThread`. Keeping `input_queue` as a standard non-blocking
   `multiprocessing.Queue` preserves timeout/abort responsiveness under large
   payloads or stalled workers while allowing step commands to flush promptly.
   Within each speculative step batch (`K=3`), coalescing a request's burst into
   a single emitted output item (while still checking `stop_strings` and feeding
   the output parser token-by-token internally) cuts main-process delivery and
   SSE chunk fan-out by roughly `3x`, and skipping redundant plain
   detokenization when an output parser is active without `stop_strings` avoids
   decoding each token twice.
3. **Incremental maintenance over full recomputation.**
   Across consecutive decode steps, most metadata over `B` active requests and
   `L` historical KV pages stays unchanged: each request appends at most one new
   page per step, rotates at most a fixed sliding window, and only occasionally
   shifts rows on arrival or exit. Maintaining incremental ledger indices,
   in-flight advance counters, and per-slot staged table caches removes repeated
   full-history scans and full-table copies on every step (while remaining
   linear copies such as scheduler page-list snapshots and continuation prefix
   checks stay lightweight).
4. **Lifetime-matched synchronization, accounting, and host-crossing granularity.**
   Synchronization, tracing, and Python-to-C++ crossings should match the
   mutation scope of the underlying resource:
   - Sliding-window KV cache groups rotate or copy-on-write per step and keep
     per-block reference pinning (bounded by the small window size).
   - Full-history KV cache groups are append-only until request completion or
     preemption, so they can be fenced at request-ownership plus visible-length
     granularity instead of iterating every block on every step.
   - Tracing spans for snapshot retain and release are batched at step
     granularity rather than emitted once per request.
   - Compact CPU output tensors (`accepted_counts`, `active_widths`,
     `last_sampled`, `accepted_ids`) are converted once per step via `.tolist()`
     instead of indexing per request, and `HostEngram.append_raw_tokens`
     validates 1D Python `int` sequences directly without allocating a CPU
     PyTorch tensor per request.
5. **Decouple logical ownership reclamation from device state reset.**
   When a request finishes or aborts while unrelated decode steps are still in
   flight, two resources have different reuse deadlines: CPU logical ownership
   (KV page ownership in the ledger, Engram host history, and in-flight upper
   bounds) must be released immediately without waiting for the device pipeline
   to drain so surviving requests can reuse freed KV blocks, whereas device
   hardware state slots only need to be cleared before a subsequent prefill
   reallocates that slot. Deferring the hardware reset removes global pipeline
   drains on dynamic exits.
6. **Single source of truth and strict failure boundaries.**
   Avoid redundant validation across layers, keep shadow staging caches strictly
   consistent with physical device/host buffers across every mutation and error
   path (including slot-0 buffer aliasing and partial-write failures), clone
   caller-owned mappings before storing them, enforce exact `int` page types,
   preserve per-token `stop_strings` and parser-error delivery ordering across
   the detokenizer process boundary, and propagate permanent device wait/reset
   failures immediately as `ExecutorFatalError`.

### Implementation summary

| Optimization | Code boundary | Mechanism and dynamic-serving invariants |
| --- | --- | --- |
| Incremental ledger indices and `O(1)` in-flight bounds | `pypto_serving/model/deepseek_v41/task_args.py` (`RequestLedger`) | Maintain incremental `_non_sliding_index` and `_sliding_index` ownership maps plus `_in_flight_max_adv` / `_in_flight_min_adv` counters instead of rescanning all active requests on every step. `begin_decode` copies caller-owned `pages` into a fresh `MappingProxyType`. |
| Exact-range request pinning and batched snapshot spans | `pypto_serving/serving/memory/kv_cache.py` (`KvCacheManager`, `_RequestPinToken`), `pypto_serving/serving/sched/scheduler.py` (`Scheduler`) | Pin full-history KV groups with per-request `_RequestPinToken` objects that track each live snapshot's visible block count (`live_snapshots`) and isolate same-ID re-admission. Blocks appended after all live snapshots are freed immediately on release or out-of-order snapshot completion; sliding-window groups keep exact per-block pins. `Scheduler` batches `cache.snapshot.retain` and `cache.snapshot.release` into one span per step. |
| Deduplicated and incremental page-table validation | `pypto_serving/model/deepseek_v41/npu_runner.py` (`V41ModelRunner.prepare_decode`, `validate_page_tables`, `decode_requests`) | Call `decode_requests(..., validate_pages=False)` to skip initial page validation, validate the returned request pages once in `prepare_decode` via `validate_page_tables` before resource preparation, and validate only newly appended tail pages when the continuation prefix matches while checking exact `type(page) is int` to reject `bool` or `float`. |
| Per-slot incremental DSpark table staging | `pypto_serving/model/deepseek_v41/resident_resources.py` (`V41ResidentResources._stage_dspark_tables`, `_stage_dspark_decode`, `reset_request`, `close`) | Cache per-`buffer_slot` staged table slices using zero-copy NumPy views and precomputed `draft_rows`. Dynamic row shifts and vacated slots automatically rewrite changed entries and clear trailing rows with `-1`; partial write errors invalidate the cache entry; `reset_request` clears both physical draft rows and shadow cache entries (including `decode_slots[0]` aliasing); scalar decode metadata is staged via NumPy views with greedy sampling no-op avoidance. |
| Deferred hardware slot reset on dynamic exits | `pypto_serving/model/deepseek_v41/npu_runner.py` (`V41ModelRunner.release_finished_requests`, `_flush_deferred_resets_locked`), `task_args.py` (`detach_for_deferred_reset`, `finish_deferred_reset`) | When unrelated decode steps are in flight, detach finished requests' KV page ownership and Engram host state immediately and quarantine their hardware slots in `_deferred_resets`. Completing an in-flight decode decrements the in-flight count and notifies waiters without flushing; quarantined slots remain unavailable until a later entrypoint flushes `_deferred_resets` (prefill flushes before allocating slots, and idle release/close paths flush with a single `bindings.wait`), re-checking state after waiting and propagating failures as `ExecutorFatalError`. |
| Batched DSpark output consumption and Engram host fast path | `pypto_serving/model/deepseek_v41/resident_resources.py` (`V41ResidentResources.consume_dspark_decode_outputs`), `pypto_serving/model/deepseek_v41/engram.py` (`HostEngram.append_raw_tokens`) | Materialize compact CPU DSpark output tensors once per step with `.tolist()` instead of indexing tensors per request, and validate 1D Python `int` lists/tuples directly in `append_raw_tokens` (falling back to tensor conversion for other inputs) without per-request CPU tensor allocations. |
| Dedicated detokenizer child process, coalescing, and deferred step metrics | `pypto_serving/serving/engine/detokenizer.py` (`DetokenizerEngine`, `DetokenizerClient`), `pypto_serving/serving/engine/async_engine.py` (`ReplicaEngineCore._process_step_output`, `_flush_deferred_publish`, `_detok_delivery_loop`) | Defer output publishing and step-level `stat_logger.record_iteration` / `_record_scheduler_stats()` until after `_try_dispatch_step` queues the next step. Offload incremental detokenization, `stop_strings` truncation, and reasoning/tool-call parsing to a spawned child process while keeping `input_queue` as non-blocking `mp.Queue`, coalesce speculative bursts to one emitted item per request per step, skip redundant plain detokenization when an output parser runs without `stop_strings`, and fall back to in-process publishing when no external detokenizer is active. |

### Measured impact

#### Worker-side decode host path (`4k` input, `C32`, `--max-num-seqs 8`)

Verified on four Ascend 950DT cards (`TP1/DP4/EP4`, DSpark `K=3`,
`--max-num-seqs 8`) with the shared-domain ordering fix in PyPTO (`#3790`),
comparing before and after the worker-side decode host-path optimizations on a
`4k`-token input, concurrency-32, 128-output-token workload:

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

#### Engine-side detokenizer offload and output consumption (`C64`, `--max-num-seqs 16`)

Verified on four Ascend 950DT cards (`TP1/DP4/EP4`, DSpark `K=3`,
`--max-num-seqs 16`) serving 64 concurrent streaming chat requests with
reasoning parsing enabled, comparing before and after offloading detokenization
and batching `consume_dspark_decode_outputs`:

| Metric | Before offload | After offload | Change |
| --- | --- | --- | --- |
| Host critical path (`node.complete -> next node.dispatch`) | 25.17 ms | 16.36 ms | -8.81 ms (-35.0%) |
| `scheduler.process_step_output` | 10.53 ms | 1.45 ms | 7.3x faster |
| `consume_dspark_decode_outputs` | 2.04 ms | 1.17 ms | 1.7x faster |
| Bidirectional `chip.run.bind` overlap | 46% (slot 1 only) | 85% (slots 0 and 1) | +39 pp |
| 64-stream mean TPOT (throughput) | 30.22 ms (35.02 tok/s) | 28.01 ms (39.72 tok/s) | +13.4% throughput |

### Scope and cross-model boundary

The `task_args.py`, `npu_runner.py`, `resident_resources.py`, and `engram.py`
changes are scoped to `pypto_serving/model/deepseek_v41/`. The `KvCacheManager`,
`Scheduler`, `ReplicaEngineCore`, and `DetokenizerClient` changes live in the
shared serving layer:

- Single-pool models (such as Qwen3) do not use multi-group cache snapshots and
  continue along the unchanged single-pool path, while transparently benefiting
  from offloaded async detokenization, burst coalescing, and deferred step
  metrics when `--async-scheduling` is enabled.
- Other multi-group models (such as DeepSeek V4 MTP) transparently inherit
  exact-range request pinning for full-history groups, step-batched snapshot
  spans, and offloaded async detokenization while preserving per-block pinning
  for sliding-window groups and deferred-free semantics.
