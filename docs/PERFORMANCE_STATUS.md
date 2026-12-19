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

The stream delivered chunks as tokens were generated and ended with `finish_reason: length` and `[DONE]`. Replacing `vkQueueWaitIdle` with a fence improved this sample's time to first token by about 16%; decode throughput remained effectively unchanged. This is a smoke measurement from one short request, not a benchmark suite. Prompt prefill and decode throughput still need major optimization before the engine is competitive with mature runtimes.
