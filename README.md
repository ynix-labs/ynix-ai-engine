# Ynix AI Engine

Engine de inferencia local, iniciada como projeto C++20 independente.

## Alvo inicial

- GGUF e arquitetura Qwen3, validada primeiro com `Huihui-Qwen3-4B-Instruct-2507-abliterated.Q4_K_M.gguf`.
- CPU e GPU Radeon RX 580 via Vulkan, com execucao hibrida quando necessario.
- Segundo alvo de compatibilidade: Qwen2.5 Coder 3B.

## Estado

A engine lê cabeçalhos GGUF, preserva dados do tokenizer, indexa tensores e mapeia pesos sem copiar o arquivo inteiro para outro buffer de RAM. Há um caminho incremental CPU para Qwen2/Qwen3 que compõe embeddings, projeções, RMSNorm, SiLU, softmax, RoPE, atenção GQA, KV cache e logits de saída. O tokenizer BPE e as CLIs experimentais `generate`, `score` e `score-raw` estão incluídos. A geração greedy de quatro tokens foi comparada com `llama.cpp` nos dois modelos-alvo e coincidiu em IDs; a distribuição numérica completa, templates de conversa além dos casos cobertos e terminação em sequências longas ainda precisam de validação. A execução pode ser lenta na CPU. Vulkan e modo híbrido ainda faltam.

O runtime e os kernels sao implementados neste projeto e nao carregam outra engine de inferencia.

## Compilar (Windows)

```powershell
cmake -S . -B build-gcc -G Ninja `
  -DCMAKE_CXX_COMPILER=V:/Dev/scoop/apps/mingw/current/bin/g++.exe `
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-gcc
```

## Inspecionar um modelo

```powershell
$model = Join-Path $env:USERPROFILE 'Documents\YnixCode\Huihui-Qwen3-4B-Instruct-2507-abliterated.Q4_K_M.gguf'
$chatmlPrompt = "<|im_start|>user`nOi<|im_end|>`n<|im_start|>assistant`n"
& ".\build-gcc\Ynix AI Engine.exe" inspect $model --validate
& ".\build-gcc\Ynix AI Engine.exe" inspect "caminho\modelo.gguf" --tensors
& ".\build-gcc\Ynix AI Engine.exe" tokenize "caminho\modelo.gguf" "Ola mundo"
& ".\build-gcc\Ynix AI Engine.exe" generate "caminho\modelo.gguf" "Ola, quem e voce?" 16
& ".\build-gcc\Ynix AI Engine.exe" score "caminho\modelo.gguf" "Ola" 5
& ".\build-gcc\Ynix AI Engine.exe" score-raw "caminho\modelo.gguf" $chatmlPrompt 5 "81096,0"
& ".\build-gcc\Ynix AI Engine.exe" diagnostics
& ".\build-gcc\Ynix AI Engine Server.exe" --model $model --host 127.0.0.1 --port 8080
```

`score` avalia o prompt usando o template de conversa do runtime. `score-raw` avalia o texto literal fornecido sem inserir template e pode anexar IDs de tokens gerados (`suffix_token_ids_csv`), evitando retokenizar esses IDs. Ambos imprimem os maiores logits e logprobs para diagnóstico.

O parser nao carrega os dados dos pesos para um buffer separado. Arquivos GGUF e executaveis ficam fora do controle de versao por `.gitignore`.

O executavel `Ynix AI Engine Server.exe` oferece somente API HTTP e processa uma geracao por vez. `GET /api/tags` lista o modelo carregado em uma estrutura inspirada na API do Ollama. `GET /v1/models` segue o formato OpenAI: `id`, `object` e `owned_by` ficam no nivel principal; os metadados extras aparecem uma unica vez em `metadata`, organizados em `architecture`, `context` e `tokenizer`, alem de tamanho, parametros e quantizacao. O servidor tambem atende `GET /health`, `POST /v1/chat/completions` e `POST /v1/completions`. Por padrao, aceita conexoes apenas em `127.0.0.1`. Para aceitar conexoes de outras maquinas, use `--host 0.0.0.0 --api-key "uma-chave-longa"`; configure firewall/rede e TLS em um proxy reverso antes de expor o servico a internet. A API nao tem streaming ainda.

Exemplo para consultar os metadados da API:

```powershell
Invoke-RestMethod http://127.0.0.1:8080/v1/models | ConvertTo-Json -Depth 8
Invoke-RestMethod http://127.0.0.1:8080/api/tags | ConvertTo-Json -Depth 8
```

Consulte [ROADMAP.md](ROADMAP.md) para os criterios que definem quando a engine esta completa e [docs/MODEL_COMPATIBILITY.md](docs/MODEL_COMPATIBILITY.md) para a matriz de modelos testados.
