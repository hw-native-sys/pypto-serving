# DeepSeek V4.1-Flash prefill and DSpark decode optimizations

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

## MoE blocks and input uploads during prefill

Prefill processes up to 192 token rows per MoE block. The worker selects
the MoE kernels for that block size separately from the decode kernels.
The full prefill graph binds its own embeddings. The worker reuses the
packed input row mapping and skips the residual and pre-mix uploads used
by segmented execution.

## Graph selection for short prefill batches

With a prefill capacity of 512 rows, the worker selects a 192-row graph
when every DP partition has at most 192 input rows. If any partition
exceeds that limit, the worker selects the full graph. Four-card workers
use the full graph for both cases to avoid retaining a second communication
window.

## Decode capacity per DP partition

Set `PYPTO_V41_DECODE_BATCH_PER_DP` before starting the worker to select
the maximum number of requests per DP partition. The default is 12 and
the supported range is 1 through 12. Each request reserves six token rows
for DSpark K5. For example, a capacity of four requests requires 24 rows,
which the worker rounds up to 32 for the MoE kernels. Size the partition
for the maximum number of requests it must serve concurrently.

[Benchmark results and measurement conditions](https://github.com/hw-native-sys/pypto-serving/issues/369)
