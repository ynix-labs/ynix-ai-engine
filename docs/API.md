# 🌐 API HTTP

[← Índice da documentação](README.md) · [Respostas em fluxo](STREAMING.md) · [Requisitos e compilação](REQUIREMENTS.md)

## Iniciar o servidor

```powershell
$model = Join-Path $env:USERPROFILE 'Documents\Models\Huihui-Qwen3-4B-Instruct-2507-abliterated.Q4_K_M.gguf'
& '.\build\Ynix AI Engine Server.exe' --model $model --host 127.0.0.1 --port 8080
```

O servidor mantém o modelo carregado e processa uma solicitação de geração por vez. O bind padrão é `127.0.0.1`, acessível apenas localmente.

## Endpoints

| Método e rota | Descrição |
|---|---|
| `GET /health` | Estado do servidor e do modelo carregado. |
| `GET /api/tags` | Lista o modelo carregado em uma estrutura inspirada na API do Ollama. |
| `GET /v1/models` | Metadados do modelo no formato da API OpenAI. |
| `POST /v1/completions` | Geração de texto a partir de um prompt. |
| `POST /v1/chat/completions` | Geração a partir de uma lista de mensagens. |

Em `/v1/models`, `id`, `object` e `owned_by` ficam no nível principal. Os metadados GGUF aparecem uma vez em `metadata`, agrupados por arquitetura, contexto e tokenizer.

## Exemplo de geração em conversa

```powershell
$body = @{
  model = 'Huihui-Qwen3-4B-Instruct-2507-abliterated.Q4_K_M'
  messages = @(@{ role = 'user'; content = 'Olá, o que você consegue fazer?' })
  max_tokens = 32
  temperature = 0
} | ConvertTo-Json -Depth 8

Invoke-RestMethod http://127.0.0.1:8080/v1/chat/completions `
  -Method Post -ContentType 'application/json' -Body $body
```

Para receber a resposta token por token, adicione `stream = $true` ao corpo e siga o [guia de SSE](STREAMING.md).

As duas rotas de geração aceitam `temperature`, `top_k`, `top_p`, `max_tokens` e `seed`. Temperatura `0` seleciona greedy; `top_k = 0` desativa esse corte e `top_p` precisa estar no intervalo `(0, 1]`. `seed` é opcional e usa `0` quando omitida; enviar o mesmo modelo, prompt, parâmetros e seed reproduz a mesma sequência na mesma build, backend e hardware. Como o JSON é lido por meio de valores IEEE-754, o seed precisa ser um inteiro entre `0` e `9007199254740991` para não perder precisão.

## Acesso pela rede

Para aceitar conexões de outras máquinas, configure `--host 0.0.0.0` e forneça uma chave com `--api-key`. O servidor exige a chave para esse bind. A engine não termina TLS; use um proxy reverso com TLS e regras de rede apropriadas ao expor o serviço fora do computador local.

```powershell
& '.\build\Ynix AI Engine Server.exe' `
  --model $model --host 0.0.0.0 --port 8080 --api-key 'SUBSTITUA-POR-UMA-CHAVE'
```

## Navegação

[Respostas em fluxo](STREAMING.md) · [Desempenho](PERFORMANCE_STATUS.md) · [Modelos compartilhados](SHARED_MODELS.md) · [Roadmap](../ROADMAP.md)
