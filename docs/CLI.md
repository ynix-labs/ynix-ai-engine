# 💻 Interface de linha de comando

[← Índice da documentação](README.md) · [Requisitos e compilação](REQUIREMENTS.md) · [README do projeto](../README.md)

Os exemplos abaixo usam `%USERPROFILE%\Documents\Models` como local compartilhado dos GGUF. Ajuste o nome do arquivo ou defina `$model` com outro caminho existente.

```powershell
$model = Join-Path $env:USERPROFILE 'Documents\Models\Huihui-Qwen3-4B-Instruct-2507-abliterated.Q4_K_M.gguf'
$engine = '.\build\Ynix AI Engine.exe'
```

## Inspeção e tokenizer

```powershell
& $engine inspect $model --validate
& $engine inspect $model --metadata
& $engine inspect $model --tensors
& $engine tokenize $model 'Olá, mundo!'
```

`inspect --validate` verifica a estrutura do GGUF e os limites dos tensores. `--metadata` mostra os metadados e `--tensors` lista tensores e tipos. `tokenize` exibe os IDs produzidos e o texto decodificado.

## Geração e benchmark

```powershell
& $engine generate $model 'Olá, quem é você?' 32 --ids --perf
& $engine benchmark $model 'Olá' 32 3
& $engine benchmark $model 'Olá' 16 4 --gpu-memory-limit-mib 1
```

`generate` recebe o modelo, o prompt e o limite de tokens de saída. As opções `--ids` e `--perf` exibem, respectivamente, os IDs gerados e as medições de prefill/decode, além do uso de Vulkan e dos fallbacks para CPU.

`benchmark` recebe o modelo, o prompt, o limite de tokens e a quantidade de repetições. Mantém um runtime carregado, usa amostragem greedy e interrompe com erro se os IDs variarem entre repetições. O limite de repetições é 100.

Cada rodada também separa submissões Vulkan e esperas de fence do prefill e do decode. `Decode steps` conta os forwards incrementais; divida `Decode waits` por esse valor para ver a média de esperas por token. `Weight uploads` contabiliza submissões que contêm cópias de pesos para o cache Vulkan; essas cópias podem compartilhar o command buffer com a projeção que as consome. A primeira rodada inclui carregamento e aquecimento, por isso o benchmark também apresenta a média sustentada sem a primeira rodada.

`GPU attention batches` conta dispatches em lote do shader causal; `GPU attention tokens` conta as linhas de consulta processadas nesses lotes. `CPU attention tokens` conta tokens cuja atenção foi calculada no caminho CPU, inclusive quando o cache GPU não coube no orçamento ou o caso não é suportado.

`--gpu-memory-limit-mib` também pode ser usado no benchmark para repetir medições com fallback por falta de espaço no cache de pesos. Informe primeiro o limite de tokens e o número de repetições, depois a opção.

Ao final, `benchmark` também informa o pico de working set e de memória privada do processo, o peso residente no cache Vulkan e o pico das alocações device-local feitas pelo engine. A métrica Vulkan conta as alocações `VkDeviceMemory` da própria engine e não inclui outros processos nem mostra a ocupação total da placa.

Para limitar o cache de pesos Vulkan e exercitar mais o caminho CPU:

```powershell
& $engine generate $model 'Olá' 8 --gpu-memory-limit-mib 1 --perf
```

O limite se aplica ao cache de pesos Vulkan, não aos buffers temporários. Consulte [Desempenho](PERFORMANCE_STATUS.md) antes de interpretar essas medições.

## Avaliação e logits

```powershell
& $engine score $model 'Olá' 10
& $engine score-raw $model '<|im_start|>user`nOi<|im_end|>`n<|im_start|>assistant`n' 10 '506'
& $engine dump-logits-raw $model '-' '506' "$env:TEMP\logits.f32" --context 64
$chatml = "<|im_start|>user`nOi<|im_end|>`n<|im_start|>assistant`n"
$suffix = '506,123'
& $engine dump-logits-raw $model $chatml $suffix "$env:TEMP\decode.f32" --context 128 --incremental --layer-trace "$env:TEMP\decode.layers"
& $engine diagnose-first-layer-qkv $model 10767
```

`score` aplica o template de conversa do modelo. `score-raw` usa o prompt literal e pode anexar IDs de token sem retokenizá-los. `dump-logits-raw` grava o vetor completo em F32 little-endian; use `-` no lugar do prompt para avaliar somente os IDs informados. `--incremental` avalia o prompt em lote e depois processa cada ID do sufixo no decode token a token. `--layer-trace` exige `--incremental` e grava, após um cabeçalho de três inteiros little-endian (versão, número de layers, hidden size), os hidden states F32 no fim de cada layer para o último ID do sufixo. A captura adiciona memória e cópias; sem essa opção, não ocorre. A [validação numérica](NUMERICAL_VALIDATION.md) documenta os comparadores disponíveis.

`diagnose-first-layer-qkv` compara Q/K/V Vulkan e CPU com a mesma ativação produzida por embedding e RMSNorm CPU para o token informado. Ele ajuda a separar erro de GEMV de divergências posteriores dentro da layer; requer Vulkan ativo.

## Diagnóstico de GPU

```powershell
& $engine vulkan-info
& $engine diagnostics
```

`vulkan-info` mostra o dispositivo Vulkan selecionado, tamanho do heap local, orçamento, uso e disponibilidade reportados por `VK_EXT_memory_budget` quando suportado, além do limite efetivo do cache de pesos. Sem a extensão, usa o tamanho do heap como fallback e informa que o orçamento dinâmico não está disponível. `diagnostics` mostra a quantidade de workers da CPU e se o backend Vulkan foi inicializado.

## Navegação

[API HTTP](API.md) · [Compatibilidade de modelos](MODEL_COMPATIBILITY.md) · [Validação numérica](NUMERICAL_VALIDATION.md) · [Roadmap](../ROADMAP.md)
