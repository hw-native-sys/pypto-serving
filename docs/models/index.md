# Models

Choose the checkpoint and device topology before following a deployment command. The rows describe supported paths, not interchangeable CLI presets.

| Path | Checkpoint | Devices and placement | Decode | HTTP tools |
| --- | --- | --- | --- | --- |
| [Qwen3-14B](qwen3-14b.md) | Hugging Face style checkpoint | Single device; TP for offline runs; DP replicas for HTTP serving | Standard generation | Function tools without structural constraints |
| [Qwen3.5-0.8B](qwen3-5-0-8b.md) | BF16 text weights with tied embeddings | One A2/A3 device, TP1 and EP1 | Hybrid GDN and full-attention decode | No registered tool parser |
| [Qwen3.8-27B W8A8](qwen3-8-27b.md) | Eco-Tech Qwen3.8-27B W8A8 | Single device per replica; TP and EP must both be one | Hybrid GDN and full-attention decode; no speculative decoding | No registered tool parser |
| [GLM-5.3-Flash](glm53.md) | Published Flash W8A8 | 8 or 16 devices, overlapped TP8/EP8/DP1 or TP16/EP16/DP1 | Chunked prefill and decode; up to 16 requests | No registered tool parser |
| [DeepSeek V4 MTP](deepseek-v4/mtp.md) | Converted Flash W8A8 | 8 devices, overlapped DP8/EP8/TP1 | Autoregressive or MTP speculative | Function tools without structural constraints |
| [DeepSeek V4 DSpark](deepseek-v4/dspark.md) | Converted Flash W8A8 | 8 devices, DP2/EP8/TP4; or 16 devices, DP4/EP16/TP4 | Greedy target-only K=0 or speculative K=5/K=7 | Function tools; [structural constraints](deepseek-v4/tool-constraints.md) |
| [DeepSeek V4.1 Flash](deepseek-v41/deployment.md) | A5: V4.1 Flash checkpoint; A3: Ascend `W8A8_DYNAMIC` | A5: 4 or 8 devices, TP1 with DP=EP; A3: 16 devices, EP16 (TP4/DP4, or TP1/DP16 and TP2/DP8 on Decode) | A5: target-only K0 or DSpark K1-K7; A3: target-only or DSpark K5 | Function tools |

All listed paths support offline generation through `--prompt` and HTTP completions/chat completions. DeepSeek V4 DSpark currently requires greedy sampling; prefix caching and request limits depend on the path and speculative mode. See each deployment guide for those limits, [Offline Inference](../user-guide/offline-inference.md) and [Tool Calling](../user-guide/tool-calling.md) for common workflows, and the [CLI Reference](../cli-reference/pypto-serving.md) for shared arguments.
