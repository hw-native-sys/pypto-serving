# DeepSeek V4

PyPTO Serving runs DeepSeek V4 Flash from a converted W8A8 checkpoint. Choose the execution path that matches your device topology and decoding workload:

| Path | Devices | Parallelism | Decode |
| --- | --- | --- | --- |
| [MTP](mtp.md) | 8 | `--dp 8 --ep 8 --tp 1` | Autoregressive or MTP speculative decoding. |
| [DSpark](dspark.md) | 8 or 16 | TP4, with `--dp 2 --ep 8` or `--dp 4 --ep 16` | Target-only K=0 or DSpark speculative K=5/K=7. |
| [V4.1 Flash](v41-deployment.md) | A5: 4 or 8; A3: 16 | A5: `--tp 1` with matching `--dp`/`--ep`; A3: `--ep 16` with `--tp 4 --dp 4` (or `--tp 1 --dp 16` or `--tp 2 --dp 8` on Decode) | A5: target-only K=0 or DSpark K=1..7; A3: target-only or DSpark K=5. |

MTP and DSpark use the [checkpoint conversion](mtp.md#checkpoint-conversion). MTP and DSpark have separate optional prepacked sidecars for their own weight layouts ([MTP prepacked weights](mtp.md#prepacked-weights), [DSpark prepacked weights](dspark.md#optional-prepacked-target-weights)). For the client workflow, see [Tool Calling](../../user-guide/tool-calling.md); for structural constraints on DSpark K=7, see [Tool Constraints](tool-constraints.md).

## Performance on A3

- [V4 Flash](v4-optimization.md) covers checkpoint reuse, Prefill staging and Decode admission.
- [V4.1 Flash](v41-a3-optimization.md) explains bounded replay, DDR and PD overlap, Decode step limits and how to interpret multi-turn measurements.

## Function Tool Format

DeepSeek V4 encodes tool definitions and history in its DSML message format. It accepts text messages with system, user, developer, assistant, and `latest_reminder` roles. Tool results are encoded in the original assistant call order even if the client supplies results out of order. The parser preserves DSML parameter types without schema-based coercion or guessed JSON repairs.

Tool-history argument values cannot contain the reserved `</｜DSML｜parameter>` delimiter, including inside nested JSON values. Tool-result content cannot contain `</tool_result>`. These inputs return HTTP 400 before generation because they would break the model's history encoding. In unconstrained `auto`, a model-generated function name can be absent from the request's declared tools; clients must validate names and arguments before execution.

## Token Limit Behavior

`min_tokens` is honored in autoregressive decoding without speculative MTP and in DSpark. Speculative MTP accepts the field but currently uses an effective minimum of zero. With DSpark structural constraints, EOS can be emitted before `min_tokens` when the grammar allows no other token, so a constrained request cannot stall on an empty token set.

Implementation details are in [MTP Internals](mtp-internals.md) and [DSpark Internals](dspark-internals.md).
