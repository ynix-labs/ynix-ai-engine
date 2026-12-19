# Runtime performance status

Manual streaming check on 2026-12-19, using `Huihui-Qwen3-4B-Instruct-2507-abliterated.Q4_K_M.gguf` from `%USERPROFILE%\Documents\Models`, served by the Ynix AI Engine on an AMD Radeon RX 580 2048SP (driver 31.0.21927.6001).

Request: `/v1/chat/completions`, greedy sampling, 8 output tokens, streaming enabled.

| Measurement | Result |
|---|---:|
| Time to HTTP/SSE headers | 0.02 s |
| Baseline time to first generated token | 58.55 s |
| Time to first token after replacing queue-wide idle with a submission fence | 49.20 s |
| Time from first token to completion after the change | 13.08 s |
| Approximate decode rate after the change | 0.61 tokens/s |

The stream delivered chunks as tokens were generated and ended with `finish_reason: length` and `[DONE]`. Replacing `vkQueueWaitIdle` with a fence improved this sample's time to first token by about 16%; decode throughput remained effectively unchanged.

## Sustained Vulkan benchmark and reference

`Ynix AI Engine.exe benchmark` keeps one runtime/model instance loaded, repeats deterministic greedy generation, reports prefill/decode tokens per second and counts Vulkan batch calls, individual matvec calls, and CPU fallbacks. On the RX 580, three runs of an 8-token `Oi` response produced these steady-state means (first run excluded):

| Model | Prompt tokens | Ynix prefill | Ynix decode | Vulkan batch calls | Vulkan matvec calls | CPU fallbacks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Huihui Qwen3 4B | 9 | 5.04 tokens/s | 5.71 tokens/s | 1,152 | 1,168 | 0 |
| Qwen2.5 Coder 3B | 30 | 6.20 tokens/s | 6.99 tokens/s | 2,664 | 2,701 | 0 |

The same GGUF files on the same RX 580 were run with the local `llama.cpp` CLI (`-n 8 --temp 0 -st -dev Vulkan0 -ngl all --no-warmup --perf`). It reported generation rates of 20.8 tokens/s for Qwen3 and 24.4 tokens/s for Qwen2.5. The Ynix decode path is therefore about 3.6x and 3.5x slower, respectively. These are short GPU smoke benchmarks, not a full performance suite; prompt formatting differs between CLIs, so prefill rates are not directly compared. The Ynix repeated runs returned identical greedy IDs and reported zero CPU matvec fallbacks, confirming that these measurements used the Vulkan backend. `benchmark` excludes model construction from its per-run times and excludes the first run from the steady mean.

The measured gap remains a major optimization target. The current runtime still crosses the CPU/GPU boundary after each dependent projection and uses GEMV for prompt prefill; fused transformer-layer kernels and batched prefill are not implemented. Peak RAM/VRAM, longer contexts, and controlled multi-run comparison remain open.

## Parallel Vulkan GEMV smoke check

On 2026-12-19, the Q4_K/Q6_K shader was changed from one serial invocation per output row to a 256-lane workgroup reduction per row. The CPU and Vulkan fixture test passed on the RX 580 after rebuilding the embedded SPIR-V. I then generated eight greedy tokens for `Oi` with each GGUF using the CLI:

| Model | First run | Repeat run | First four IDs |
| --- | ---: | ---: | --- |
| Huihui Qwen3 4B | 15.55 s | 7.20 s | `81096 0 26525 232` |
| Qwen2.5 Coder 3B | 15.92 s | 9.43 s | `42719 1953 0 45674` |

These wall times include CLI startup, GGUF mapping, prompt prefill, and token generation. The faster repeat also benefits from driver-side pipeline caching. They are smoke checks, not controlled throughput benchmarks, and cannot be directly compared with the earlier HTTP measurement. Both models were rerun after the UTF-8 fix; their output no longer ends with a replacement glyph when the token limit splits a character, because the incomplete final byte sequence is dropped. Neither model is yet competitive with mature runtimes: decode throughput, controlled prefill/decode benchmarks, memory peaks, and longer outputs remain to be measured and optimized.
