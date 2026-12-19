# API streaming

`POST /v1/chat/completions` and `POST /v1/completions` accept `"stream": true` and return Server-Sent Events. Each generated token is sent as an OpenAI-compatible chunk; the response ends with a final `finish_reason` chunk and `data: [DONE]`.

Example:

```powershell
$body = @{
  model = 'Huihui-Qwen3-4B-Instruct-2507-abliterated.Q4_K_M'
  messages = @(@{ role = 'user'; content = 'Oi' })
  max_tokens = 32
  stream = $true
} | ConvertTo-Json -Depth 8

curl.exe -N http://127.0.0.1:8080/v1/chat/completions `
  -H 'Content-Type: application/json' -d $body
```

Streaming makes generated text visible before the full response finishes. It does not change token throughput. This server currently handles one request at a time, so a long generation delays other requests until it completes.
