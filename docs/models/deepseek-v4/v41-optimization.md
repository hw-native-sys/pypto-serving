# DeepSeek V4.1-Flash prefill windows and drafter RoPE tables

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
