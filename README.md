# Ynix AI Engine

Engine de inferencia local, iniciada como projeto C++20 independente.

## Alvo inicial

- GGUF e arquitetura Qwen3, validada primeiro com `Huihui-Qwen3-4B-Instruct-2507-abliterated.Q4_K_M.gguf`.
- CPU e GPU Radeon RX 580 via Vulkan, com execucao hibrida quando necessario.
- Segundo alvo de compatibilidade: Qwen2.5 Coder 3B.

Os projetos locais compartilham `Documents\Models`; consulte [docs/SHARED_MODELS.md](docs/SHARED_MODELS.md). O estado atual de streaming e desempenho medido está em [docs/PERFORMANCE_STATUS.md](docs/PERFORMANCE_STATUS.md).

## Estado

A engine lê cabeçalhos GGUF, preserva dados do tokenizer, indexa tensores e mapeia pesos sem copiar o arquivo inteiro para outro buffer de RAM. Há um caminho incremental CPU para Qwen2/Qwen3 que compõe embeddings, projeções, RMSNorm, SiLU, softmax, RoPE, atenção GQA, KV cache e logits de saída. O backend Vulkan executa GEMV quantizado Q4_K/Q6_K na GPU e agrupa projeções independentes para reduzir sincronizações, com fallback CPU para operações/tensores não executados na GPU. O tokenizer BPE e as CLIs `generate`, `benchmark`, `score` e `score-raw` estão incluídos. Os quatro primeiros IDs greedy foram comparados com `llama.cpp` nos dois modelos-alvo; o benchmark local agora mede prefill/decode e detecta variação de IDs entre repetições. A taxa de decode medida na RX 580 ainda fica cerca de 3,5 vezes abaixo da referência; tolerâncias numéricas completas, templates além dos casos cobertos, terminação em sequências longas, planejamento de VRAM e modo híbrido completo permanecem em andamento.

O runtime e os kernels sao implementados neste projeto e nao carregam outra engine de inferencia.

## Compilar (Windows)

```powershell
cmake -S . -B build-gcc -G Ninja `
  -DCMAKE_C_COMPILER=V:/Dev/scoop/apps/mingw/current/bin/gcc.exe `
  -DCMAKE_CXX_COMPILER=V:/Dev/scoop/apps/mingw/current/bin/g++.exe `
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-gcc
```

## Inspecionar um modelo

```powershell
$model = Join-Path ([Environment]::GetFolderPath('MyDocuments')) 'Models\Huihui-Qwen3-4B-Instruct-2507-abliterated.Q4_K_M.gguf'
$chatmlPrompt = "<|im_start|>user`nOi<|im_end|>`n<|im_start|>assistant`n"
& ".\build-gcc\Ynix AI Engine.exe" inspect $model --validate
& ".\build-gcc\Ynix AI Engine.exe" inspect "caminho\modelo.gguf" --tensors
& ".\build-gcc\Ynix AI Engine.exe" tokenize "caminho\modelo.gguf" "Ola mundo"
& ".\build-gcc\Ynix AI Engine.exe" generate "caminho\modelo.gguf" "Ola, quem e voce?" 16
& ".\build-gcc\Ynix AI Engine.exe" generate "caminho\modelo.gguf" "Ola" 16 --perf
& ".\build-gcc\Ynix AI Engine.exe" benchmark "caminho\modelo.gguf" "Ola" 32 3
& ".\build-gcc\Ynix AI Engine.exe" score "caminho\modelo.gguf" "Ola" 5
& ".\build-gcc\Ynix AI Engine.exe" vulkan-info
& ".\build-gcc\Ynix AI Engine.exe" score-raw "caminho\modelo.gguf" $chatmlPrompt 5 "81096,0"
& ".\build-gcc\Ynix AI Engine.exe" dump-logits-raw "caminho\modelo.gguf" $chatmlPrompt "81096,0" "$env:TEMP\logits.f32" --context 4096
& ".\build-gcc\Ynix AI Engine.exe" diagnostics
& ".\build-gcc\Ynix AI Engine Server.exe" --model $model --host 127.0.0.1 --port 8080
```

`score` avalia o prompt usando o template de conversa do runtime. `score-raw` avalia o texto literal sem inserir template e pode anexar IDs (`suffix_token_ids_csv`), evitando retokenizá-los; esses dois comandos imprimem os maiores logits e logprobs. `dump-logits-raw` grava o vetor final completo como F32 little-endian; use `-` no argumento de prompt para avaliar somente os IDs fornecidos.

O parser nao carrega os dados dos pesos para um buffer separado. Arquivos GGUF e executaveis ficam fora do controle de versao por `.gitignore`.

O executável `Ynix AI Engine Server.exe` oferece somente API HTTP e processa uma geração por vez. `GET /api/tags` lista o modelo carregado em uma estrutura inspirada na API do Ollama. `GET /v1/models` segue o formato OpenAI: `id`, `object` e `owned_by` ficam no nível principal; os metadados extras aparecem uma única vez em `metadata`, organizados em `architecture`, `context` e `tokenizer`, além de tamanho, parâmetros e quantização. O servidor também atende `GET /health`, `POST /v1/chat/completions` e `POST /v1/completions`. Por padrão, aceita conexões apenas em `127.0.0.1`. Para aceitar conexões de outras máquinas, use `--host 0.0.0.0 --api-key "uma-chave-longa"`; configure firewall/rede e TLS em um proxy reverso antes de expor o serviço à internet. Os endpoints de geração aceitam `stream: true` e enviam eventos SSE por token, terminando com `data: [DONE]`. O servidor mantém o modelo carregado, mas atende uma geração por vez; veja [docs/STREAMING.md](docs/STREAMING.md).

O cache de pesos Vulkan usa por padrão até 75% da memória local reportada pelo dispositivo. Configure um teto explícito em MiB com `--gpu-memory-limit-mib 4096`; projeções que excederem o orçamento usam o caminho CPU, formando o modo híbrido por tensor. O teto limita o cache de pesos, não inclui buffers temporários do Vulkan. Falhas de alocação do driver também recorrem à CPU.

Consulte `/v1/models` na mesma porta informada ao iniciar `Ynix AI Engine Server.exe`. Se a porta 8080 já estiver ocupada, inicie o Ynix em outra porta, como 8082, e use essa porta na URL. Verifique o processo que está escutando na porta: campos como `status.args`, `preset`, `memory` e `owned_by: llamacpp` vêm do `llama-server`, não do Ynix. O Ynix não lê arquivos de presets de outros servidores.

Exemplo para consultar os metadados da API:

```powershell
Invoke-RestMethod http://127.0.0.1:8080/v1/models | ConvertTo-Json -Depth 8
Invoke-RestMethod http://127.0.0.1:8080/api/tags | ConvertTo-Json -Depth 8
```

Consulte [ROADMAP.md](ROADMAP.md) para os criterios que definem quando a engine esta completa e [docs/MODEL_COMPATIBILITY.md](docs/MODEL_COMPATIBILITY.md) para a matriz de modelos testados.
