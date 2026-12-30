# DeepSeek V4.1 Flash Deployment

This page documents Prefill/Decode disaggregated deployment for DeepSeek V4.1 Flash. See [Prefill/decode disaggregation](../../user-guide/pd-disaggregation.md) for the shared PD mechanism, configuration and lifecycle.

## DeepSeek V4.1 Flash on A3

Use an Ascend `W8A8_DYNAMIC` DeepSeek V4.1 checkpoint (I8 or BF16 Q-A/KV) with
Serving's `pypto-lib` submodule (`models/deepseek_v4_1_flash_w8a8`). Each
16-device PD node uses EP16 — symmetrically with TP4/DP4 on both nodes (shown
below), or asymmetrically with TP4/DP4 Prefill and `--tp 1 --dp 16` or
`--tp 2 --dp 8` Decode — in target-only mode or with DSpark K5
(`--speculative-config '{"method":"dspark","num_speculative_tokens":5}'`).
Configure [Mooncake](../../user-guide/pd-disaggregation.md#mooncake-on-a3)
(`"provider": "mooncake"`, default) or
[native HCCS](../../user-guide/pd-disaggregation.md#native-hccs-on-a3)
(`"provider": "hccs"`, native Fabric V2) on both hosts using a shared PD
configuration with one Prefill replica and one Decode replica; Mooncake
installation and RoCE setup are only required for the `mooncake` provider. On
each host, set `PD_ROLE` to its configured role and `PD_PORT` to the matching
port.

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
For a two-host deployment, start the Router on the Decode host with the
same PD configuration and direct clients to its listening port. This keeps
the Decode-to-Router stream local. The final content delta may arrive
before the release acknowledgement. Read through `[DONE]` to receive the
finish reason and any requested usage, and to detect late errors.

For a larger D-first reservation window with A3 W8A8, K5 and Prefix Cache,
set `--max-model-len 1048576 --engram-storage device` on both nodes.
Choose one Decode topology below. `--max-num-seqs` counts requests across
the node. The token budget is per DP partition.

| Node | Parallelism | `--max-num-seqs` | `--max-num-batched-tokens` | Slots per DP |
| --- | --- | ---: | ---: | ---: |
| P | `--dp 4 --tp 4 --ep 16` | 64 | 8192 | 16 |
| D | `--dp 16 --tp 1 --ep 16` | 512 | 256 | 32 |
| D | `--dp 8 --tp 2 --ep 16` | 512 | 512 | 64 |

Set `--long-prefill-token-threshold 8192` on P. Set `capacity` to 512,
`prefill_inflight_limit` to 64 and `decode_prefix_balance` to true in the
shared `pd` configuration. Each D partition schedules up to five requests
on the TP1 32-row graph or twelve on the TP2 80-row graph per step.
Other requests retain their cache and state and have priority on the next step.

The slot count limits residency. Admission also requires free or evictable
KV pages. For these D configurations, the C1A and C2A pools per partition
cover two maximum-length sequences on TP1 or four on TP2, rounded to pages.
Reusing `--max-model-len 8192` from the small example limits a TP2 partition
to 32,768 history tokens across all 64 slots. The private Decode SWA ring
uses at most three pages per slot regardless of the batch token budget.

For CPU precompilation, run the matching command on each host with the
same checkpoint and Lib revision as the service. The explicit phase avoids
compiling the other node's graphs. The D examples assume
`PYPTO_V41_A3_FUSED_MOE=1` at service startup. Omit `--fused-moe` for the default.

```bash
# P
python -m pypto_serving.model.deepseek_v41_a3.precompile --checkpoint "$MODEL_DIR" \
  --tp 4 --dp 4 --ep 16 --request-slots 16 --phase prefill --capture-prefill-tail --engram-storage device
# D, TP1
python -m pypto_serving.model.deepseek_v41_a3.precompile --checkpoint "$MODEL_DIR" \
  --tp 1 --dp 16 --ep 16 --request-slots 32 --phase decode --dspark --engram-storage device --fused-moe
# D, TP2
python -m pypto_serving.model.deepseek_v41_a3.precompile --checkpoint "$MODEL_DIR" \
  --tp 2 --dp 8 --ep 16 --request-slots 64 --phase decode --dspark --engram-storage device --fused-moe
```

Native cache pages hold 128 stored rows: 256 source tokens for C2A (`ratio=2`)
and 128 source tokens for C1A and SWA (`ratio=1`). Prefix reuse covers C2A and
C1A at 256-token alignment. On the final chunk, P hands off the rolling window,
recurrent state (`STATE_CAPACITY=8`), and private `draft_kv` (for DSpark K5)
over the native data plane; both providers share the same native cache layout.
The first token is carried in the control-plane handoff metadata
(`Plan.first_token`). Greedy and stochastic (`temperature`, `top_p`; default
`temperature: 1.0`, `top_p: 1.0`; `top_k` is rejected) requests read device
`sampled_ids` directly; host-only controls such as grammar constraints and
stop-token masks fall back to host logits. D rebuilds the request's Engram
history and continues decoding. Two-slot ping-pong async Decode pipelining is
used for target-only Decode and for DSpark K5 with TP1 or TP2 and
device-resident Engram (`--engram-storage device`); symmetric TP4/DP4 Decode
falls back to synchronous Decode when K5 is enabled, even if
`--async-scheduling` is passed. Use `--no-async-scheduling` on both nodes for a
synchronous run.

For V4.1 A3, Prefill replays the last 128 tokens of a nonempty prefix
hit to rebuild private sliding-window state. Hits and nonterminal chunks
end at 256-token C2A page boundaries. With an 8192-token budget, a hot
nonterminal first chunk processes 8064 rows, including the replay. This
is an approximate recovery of multi-layer state. It can change logits
relative to a cold prompt. Only the compressed history and index pages
are shared between requests. The Decode placement option
`pd.decode_prefix_balance` defaults to `false`. On TP2 it first prefers
partitions with room in the next step. All partitions remain eligible when
every group is busy. Within the same class, Decode trades up to one chunk
of prefix reuse for less load. TP2 counts each 262,144 tokens of assigned
history as one extra request when breaking ties.
On A3, enabling DPLB disables this Decode prefix-balancing scorer, so
`pd.decode_prefix_balance` has no effect while DPLB is enabled.

Either A3 node can use its own [DDR history pool](../../user-guide/kv-cache-offload.md)
with prefix caching. With DDR enabled, Decode reserves the full prompt and
immediately starts loading missing prefix pages. Prefill can write the
disjoint suffix and final private state while the LOAD runs. Decode waits
for both completions before it adopts the request. With
`pd.decode_prefix_balance`, equal prefix and load scores favor the group
that needs fewer bytes restored from DDR. For equal restore sizes, Decode
prefers the group that can reuse more in-flight LOAD bytes.

By default TP2 Decode stores both peers' history separately. Only after
verifying byte-identical C1A and C2A payloads, indices and scales across TP
peers on the target deployment, set `PYPTO_V41_A3_TP2_REPLICATED_HISTORY=1`
on D to store one copy. Both peers must finish restoring it before Decode.

To use the V4.1 A3 W8A8 fused target MoE, pass `--fused-moe` with
`--phase decode` to `pypto_serving.model.deepseek_v41_a3.precompile` (or set
`PYPTO_V41_A3_FUSED_MOE=1`) and set `PYPTO_V41_A3_FUSED_MOE=1` on the dedicated
Decode service. The default is `0`. Passing `--fused-moe` without
`--phase decode` raises `ValueError`. The enabled graph uses NZ routed weights
and supports at most 64 owned rows per rank (covering fused DSpark `cap=80` /
12 requests per DP group under TP2/DP8, where each rank owns at most 36 target
rows). The DSpark drafter retains its own ND expert weights. Prefill and mixed
workers ignore the `PYPTO_V41_A3_FUSED_MOE=1` environment variable. Check the
Decode startup log for `fused_moe=True packed_routed_weights=True` before
benchmarking.

### A3 data-parallel load balancing

Add `--enable-dplb` to both A3 nodes to balance admission by active request
count and complete logical KV length across the DP partitions. Each node keeps
a request on the partition selected for its local Prefill or Decode steps; the
PD handoff maps the Prefill partition to a Decode partition that Decode
reserves independently, so their numeric partition IDs may differ. The
`window`, `c2a`, and `c1a` cache groups are allocated atomically in that
partition, so the A3 runner receives one consistent partition and page-table
namespace.

The policy is useful when prompts have different lengths. A long prompt is
placed on the feasible partition with the smaller logical KV load. A short
prompt fills the partition with fewer active requests. Prefix hits remain
partition-local, and hit length breaks ties after the estimated Prefill work.

```bash
task-submit --device auto --device-num 16 --run \
  'pypto-serving --model "$MODEL_DIR" --platform a2a3 --devices "$TASK_DEVICE" \
     --tp 4 --dp 4 --ep 16 --pd-config "$PD_CONFIG" --pd-role "$PD_ROLE" \
     --enable-dplb --host 0.0.0.0 --port "$PD_PORT" --max-model-len 8192 \
     --max-num-seqs 16 --max-num-batched-tokens 4096 --async-scheduling'
```

Use the same flag on Prefill and Decode so both sides apply the same admission
policy. DPLB does not migrate an active request's KV pages between partitions,
and a request does not move between DP partitions on the same node.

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

The stock A5 CI pins lack these hooks and are not directly compatible with
`examples/a5_pd/prepare_sdk_overlay.py`. The overlay expects Simpler's chip
service code from [Simpler #3231](https://github.com/hw-native-sys/simpler/pull/3231)
paired with a compatible PyPTO revision whose `distributed_runner.py` matches
its patch points; it patches a private SDK copy and stops immediately if the
source layout differs.

```bash
export PYPTO_A5_PD_FABRIC_BUILD="$PWD/build/a5-fabric"
python examples/a5_pd/prepare_fabric.py "$PYPTO_A5_PD_FABRIC_BUILD"
python examples/a5_pd/prepare_sdk_overlay.py "$PWD/build/a5-fabric-sdk"
export PYTHONPATH="$PWD/build/a5-fabric-sdk${PYTHONPATH:+:$PYTHONPATH}"
export HCCL_HOST_SOCKET_PORT_RANGE=auto
export HCCL_NPU_SOCKET_PORT_RANGE=auto
```

`pd-a5.json` declares one Prefill and one Decode replica and selects the
Fabric V2 provider. Replace the example addresses with the two hosts and keep
each port equal to the `--port` its node is started with.

```json
{
  "replicas": [
    {"host": "192.0.2.10", "port": 8000, "role": "prefill"},
    {"host": "192.0.2.20", "port": 8000, "role": "decode"}
  ],
  "pd": {"provider": "fabric_v2"}
}
```

Without `pd.provider`, the configuration defaults to Mooncake and V4.1 A5 PD
refuses to start.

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
the [cache offload guide](../../user-guide/kv-cache-offload.md#local-ssd-tier-for-a5-v41).

For DSpark speculative decoding, add
`--speculative-config '{"method":"dspark","num_speculative_tokens":3}'`
to both model commands. A5 supports draft widths from K1 through K7 (`1` to `7`);
P and D must use the same speculative configuration. Prefill sends the private
draft window in the final transfer. Decode initializes its local draft state
after the received cache is confirmed, then continues with its regular proposal
and verification steps.
