# Qwen3.5-0.8B

The text model runs on one Ascend A2/A3 or A5 NPU. Its 24 layers share the
[hybrid Qwen runner](qwen3-8-27b.md#shape-and-cache-constraints) with
Qwen3.8-27B. Each request owns state for 18 Gated DeltaNet layers and
paged K/V for six full-attention layers.

On A2/A3, packed prefill requires an effective chunk size of 2048 or
4096 tokens. On A5, packed prefill can produce non-finite logits, so
the runner processes prompts one token at a time through the decode
kernel. This increases prompt latency but allows smaller token budgets
such as `--max-num-batched-tokens 1024`.

## Checkpoint and kernels

Use a Qwen3.5-0.8B directory containing `config.json`, tokenizer files
and either `model.safetensors` or `model.safetensors.index.json` with
its referenced shards. The loader reads BF16 text weights, ties the
vocabulary head to the embeddings and uses pypto-lib to pack the W8A8
projections.

Select a pypto-lib checkout that provides `QWEN3_5_0_8B` in
`models/qwen3_8_27b_w8a8/config.py`. Older submodule revisions with
only the 27B kernels require an override.

```bash
export PYPTO_LIB_ROOT=/path/to/pypto-lib
export PYPTO_QWEN35_MODEL_DIR=/path/to/Qwen3.5-0.8B
export OMP_NUM_THREADS=8
```

## Offline generation

Set `DEVICE_ID` to the allocated device. Use the same capacity options
for [HTTP serving](../user-guide/online-serving.md) with
`--host 127.0.0.1 --port 8000` in place of the prompt and generation options.

```bash
pypto-serving \
  --model "$PYPTO_QWEN35_MODEL_DIR" --platform a2a3 --device "$DEVICE_ID" \
  --tp 1 --ep 1 --max-model-len 4096 --max-num-seqs 2 \
  --max-num-batched-tokens 2048 --long-prefill-token-threshold 2048 \
  --block-size 128 --no-enable-prefix-caching \
  --prompt 'The capital of France is' \
  --generate-config '{"max_new_tokens": 8, "temperature": 0.0}'
```

## Accuracy test

Short prompts can run entirely through the one-token decode kernel.
The test submits two 1024-token prompts to `AsyncLLMEngine` to exercise
packed prefill, then checks eight greedy tokens per request. Run it from
the serving repository root with the variables above.

```bash
python -m pytest -q -s tests/test_qwen35_accuracy.py
```

The accuracy workflow downloads `Qwen/Qwen3.5-0.8B` from Hugging Face into
`${CI_CACHE_ROOT}/models/Qwen3.5-0.8B` and sets `PYPTO_QWEN35_MODEL_DIR` to
that directory for the test.
