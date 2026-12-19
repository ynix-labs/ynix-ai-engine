# 🌊 Respostas em fluxo na API

[← Índice da documentação](README.md) · [API HTTP](API.md) · [Desempenho](PERFORMANCE_STATUS.md)

Os endpoints `POST /v1/chat/completions` e `POST /v1/completions` aceitam `"stream": true` e retornam eventos Server-Sent Events (SSE). Cada token gerado é enviado em um bloco compatível com a API OpenAI. Ao terminar, o servidor envia um bloco final com `finish_reason` e o marcador `data: [DONE]`.

Exemplo:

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

O fluxo permite que o texto apareça antes de a resposta completa terminar, mas não aumenta a velocidade de geração dos tokens. No momento, o servidor processa uma solicitação por vez; uma geração longa faz as demais aguardarem até sua conclusão.

## Validação dos modelos-alvo

Em 19/12/2026, os dois modelos-alvo da v1.0 foram executados pelo servidor local. Para cada um, enviei a mesma conversa duas vezes com amostragem greedy e `max_tokens: 4`: uma com `stream: true` e outra sem streaming. O texto concatenado dos eventos SSE foi idêntico ao campo `message.content`; ambos retornaram `finish_reason: "length"`, e o fluxo terminou com `data: [DONE]`.

| Modelo | Texto recebido | Igual ao modo normal | `finish_reason` | `[DONE]` |
|---|---|---:|---|---:|
| Huihui Qwen3 4B | `Oi! 😊` | Sim | `length` | Sim |
| Qwen2.5 Coder 3B | `Olá! Como` | Sim | `length` | Sim |

Essa verificação cobre a integração HTTP/SSE e a equivalência do texto no limite configurado. Ela não substitui as comparações de logits, testes longos de geração nem benchmarks de desempenho descritos no [roadmap](../ROADMAP.md).

## 🔗 Navegação

[API HTTP](API.md) · [Desempenho](PERFORMANCE_STATUS.md) · [Roadmap](../ROADMAP.md) · [Índice](README.md)
