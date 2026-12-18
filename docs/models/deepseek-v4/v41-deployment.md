# DeepSeek V4.1 Flash Deployment

This page documents Prefill/Decode disaggregated deployment for DeepSeek V4.1 Flash. See [Prefill/decode disaggregation](../../user-guide/pd-disaggregation.md) for the shared PD mechanism, configuration and lifecycle.

## DeepSeek V4.1 Flash on A3

Use an Ascend `W8A8_DYNAMIC` DeepSeek V4.1 checkpoint (I8 or BF16 Q-A/KV) with
Serving's `pypto-lib` submodule (`models/deepseek_v4_1_flash_w8a8`). Both PD nodes
use TP4, DP4 and EP16 on 16 devices. Configure Mooncake and RoCE on both hosts
as described in [Requirements](../../user-guide/pd-disaggregation.md#requirements), using a shared PD configuration with one Prefill replica and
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
window, recurrent state (`STATE_CAPACITY=8`), and first token directly from
`exportable=True` native caches over Mooncake RDMA. Greedy requests read device
`sampled_ids` directly; stochastic requests fall back to host logits. D rebuilds the request's Engram history and continues
decoding with 2-slot ping-pong pipelining. Use `--no-async-scheduling` on both
nodes for a synchronous run.

## DeepSeek V4.1 Flash on Ascend A5

Use separate Prefill and Decode hosts in the same SuperPoD and set
`"provider": "fabric_v2"` in the shared PD configuration. Each instance
uses TP1 with matching DP and EP sizes of 4 or 8 and greedy sampling.
Use the same speculative configuration on both nodes.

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
  --max-model-len 8320 --max-num-batched-tokens 1024 \
  --enable-chunked-prefill --long-prefill-token-threshold 1024 \
  --no-enable-prefix-caching --generate-config '{"temperature":0}' \
  --pd-config pd-a5.json --pd-role prefill --host 0.0.0.0 --port 8000
```

On the Decode host, use `--pd-role decode` and its configured port. For eight
devices, use `--dp 8 --ep 8` and the assigned devices. Start the Router with the
same file. After draining, stop the Router, Prefill, then Decode.

The example runs with prefix caching disabled. To use DDR on either model node,
replace `--no-enable-prefix-caching` with `--enable-prefix-caching` and set a
positive `--kv-offload-bytes` budget. To extend either node's cache to SSD, follow
the [cache offload guide](../../user-guide/kv-cache-offload.md#local-ssd-tier-for-a5-v41).

For DSpark K3, add `--speculative-config '{"method":"dspark","num_speculative_tokens":3}'`
to both model commands. Prefill sends the private draft window in the final
transfer. Decode initializes its local draft state after the received cache is
confirmed, then continues with its regular proposal and verification steps.
