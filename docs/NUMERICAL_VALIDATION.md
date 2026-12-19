# 🧪 Validação numérica de referência

[← Índice da documentação](README.md) · [Compatibilidade de modelos](MODEL_COMPATIBILITY.md) · [Desempenho](PERFORMANCE_STATUS.md)

Este registro acompanha comparações do runtime CPU com `llama.cpp`, usado apenas como referência local de desenvolvimento. A engine não depende do llama.cpp para executar modelos.

## 🔬 Procedimento

- Modelos GGUF no diretório compartilhado `%USERPROFILE%\Documents\Models`.
- Referência: `llama-server` local, em CPU (`-ngl 0`), com seleção greedy (`temperature=0`) e sem penalidade de repetição.
- Para isolar o template, os prompts de geração foram enviados pelo endpoint `/completion` como ChatML literal e as sequências foram comparadas por ID.
- Os metadados `rms_norm_eps` e `rope_freq_base` são lidos diretamente dos GGUFs.

Para repetir a comparação em uma máquina de desenvolvimento:

```powershell
.\scripts\validate_tokenizer.ps1 `
  -ReferenceTokenizer "caminho\llama-tokenize.exe" `
  -Qwen3Model "caminho\Huihui-Qwen3-4B-Instruct-2507-abliterated.Q4_K_M.gguf" `
  -Qwen25Model "caminho\Qwen2.5-Coder-3B-Instruct-abliterated-Q4_K_M.gguf" `
  -Qwen35Model "caminho\Huihui-Qwen3.5-4B-Claude-4.6-Opus-abliterated.Q4_K_M.gguf"
```

O script executa 23 prompts nos modelos Qwen3, Qwen2.5 e, opcionalmente, Qwen3.5 contra o binário externo `llama-tokenize.exe`. Nesta rodada, os três modelos passaram (69/69 pares). A lista inclui acentos, emoji, CJK, pontuação, espaços e ChatML com quebras de linha reais. O comparador é opcional e não é usado pelo build nem pelo runtime Ynix. O teste unitário permanente cobre as regras Qwen2 com vocabulário sintético; a cobertura completa de Unicode e bytes segue aberta. A pré-tokenização Qwen2 difere da GPT-2 genérica registrada em `tokenizer.ggml.model`; o identificador relevante é `tokenizer.ggml.pre` (ver [regex do tokenizer Qwen2](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen2/tokenization_qwen2.py#L421) e [mapeamento de pre-tokenizadores no llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-vocab.cpp#L2837)).

Para comparar uma distribuição completa, use o comparador opcional (ele chama `llama-perplexity` somente como referência de desenvolvimento):

```powershell
.\scripts\compare_reference_logits.ps1 `
  -ReferencePerplexity "caminho\llama-perplexity.exe" `
  -Qwen3Model "caminho\Huihui-Qwen3-4B-Instruct-2507-abliterated.Q4_K_M.gguf" `
  -Qwen25Model "caminho\Qwen2.5-Coder-3B-Instruct-abliterated-Q4_K_M.gguf"
```

## 📊 Resultados

| Modelo | Prompt | IDs Ynix | IDs llama.cpp | Resultado |
| --- | --- | --- | --- | --- |
| Huihui-Qwen3-4B-Instruct-2507-Abliterated Q4_K_M | `Oi`, prompt ChatML literal | `81096 0 26525 232` | `81096 0 26525 232` | 4 IDs greedy iguais; texto `Oi! 😊` |
| Qwen3-4B-Instruct-2507 Q4_K_M | `Oi`, prompt ChatML literal | `81096 0 26525 232` | `81096 0 26525 232` | 4 IDs greedy iguais; texto `Oi! 😊` |
| Qwen2.5-Coder-3B-Instruct-Abliterated Q4_K_M | `Oi`, template do modelo | `42719 1953 0 45674` | `42719 1953 0 45674` | 4 IDs greedy iguais; texto `Olá! Como` |

### Correção do template Qwen3

O extrator de mensagem padrão identificava um trecho de concatenação Jinja (`messages[0].content`) como se fosse texto estático. A CLI acabava avaliando um prompt diferente do endpoint de referência. O extrator agora aceita somente texto literal e ignora essa expressão dinâmica. Um teste automatizado cobre esse caso. Após a correção, a sequência greedy de quatro IDs coincide nos dois arquivos Qwen3 acima.

### Correção da pré-tokenização Qwen2

A comparação por texto revelou IDs diferentes em espaços repetidos e pontuação adjacente a letras. O GGUF declara `tokenizer.ggml.pre = qwen2`, mas o runtime aplicava o splitter GPT-2 genérico. O runtime agora seleciona as regras pelo metadado do GGUF; números são isolados e um caractere prefixo pode permanecer junto à sequência de letras, conforme esse pre-tokenizador. O caso sintético virou teste unitário. O script diferencial comparou 26 prompts nos dois GGUF-alvo originais (52 pares históricos). A versão atual compara 23 prompts em cada um dos três modelos, incluindo Qwen3.5 (69 pares confirmados nesta rodada), com acentos, emoji, CJK, pontuação, espaços repetidos, números, contrações e ChatML com quebras reais; todos os IDs coincidiram com `llama-tokenize` nessa amostra. A cobertura integral do tokenizer segue aberta.

## Logits e metadados

Os IDs do prompt `Oi` foram comparados antes do score; os vetores de entrada correspondem e têm 9 tokens no Qwen3 e 30 no Qwen2.5. As cinco maiores logprobs são:

| Modelo | ID | Logprob Ynix | Logprob referência |
| --- | ---: | ---: | ---: |
| Huihui Qwen3 | 81096 | `-0.050627` | `-0.034825` |
| Huihui Qwen3 | 42719 | `-3.010954` | `-3.378079` |
| Qwen2.5-Coder | 42719 | `-0.139399` | `-0.139152` |
| Qwen2.5-Coder | 81096 | `-2.354574` | `-2.276786` |
| Qwen2.5-Coder | 9707 | `-3.759442` | `-4.105197` |

### Sensibilidade à posição no contexto

Repeti a comparação de logits com prefixos de tamanhos diferentes, sempre copiando os IDs exatos do arquivo de referência para o runtime Ynix. O token-alvo e o top ID foram `506` em todas as linhas. A referência salva logprobs em uint16 com cauda limitada a `-16`; por isso o RMSE é uma métrica aproximada, não uma medida de erro dos logits FP32 brutos.

| Contexto | Modelo | IDs no prefixo | Erro absoluto da logprob líder | RMSE acima de `-16` | Entradas |
| ---: | --- | ---: | ---: | ---: | ---: |
| 16 | Huihui Qwen3 4B | 9 | `0.388384` | `1.337840` | 15,211 |
| 16 | Qwen2.5 Coder 3B | 9 | `0.041013` | `0.872334` | 24,362 |
| 32 | Huihui Qwen3 4B | 17 | `0.023281` | `1.191292` | 9,555 |
| 32 | Qwen2.5 Coder 3B | 17 | `0.017027` | `0.980887` | 9,839 |
| 64 | Huihui Qwen3 4B | 33 | `0.012319` | `1.164616` | 5,517 |
| 64 | Qwen2.5 Coder 3B | 33 | `0.003345` | `0.857477` | 5,490 |

A diferença das logprobs líderes diminui nestas amostras com prefixos maiores, enquanto o RMSE continua alto e não monotônico. Isso ainda não localiza a fonte na passagem direta nem aprova o critério numérico; são necessários logits de referência FP32 sem compressão e comparações de estados por camada.

## Vulkan

O dispositivo enumerado pelo loader é `AMD Radeon RX 580 2048SP`; o driver informa 8 GiB de memória local. O shader de GEMV Q4_K/Q6_K passou comparação com a referência CPU em fixtures sintéticas (4 linhas, largura 256, tolerância absoluta `5e-4`). Após integrar o kernel, o caminho automático da CLI também gerou quatro IDs iguais à referência nos dois GGUF-alvo. O cache de pesos tem limite configurável; com `--gpu-memory-limit-mib 1`, ambos os modelos geraram o primeiro token pelo fallback CPU e coincidiram com a referência (`81096` no Qwen3 Huihui, `42719` no Qwen2.5 Coder). Isso valida esses casos de fallback, não pressão real de VRAM, desempenho em prompts longos nem o modo híbrido completo.

### Logits completos: GPU versus CPU

`scripts/compare_gpu_cpu_logits.ps1` exporta o vocabulário completo dos dois caminhos para o mesmo prompt ChatML, contexto 64 e token de sufixo fixo `506`. O caminho GPU usa o backend normal; o caminho CPU limita o cache de pesos Vulkan a 1 MiB. Na RX 580, ambos produziram o mesmo top ID e diferenças pequenas nas 151.936 entradas:

| Modelo | Top ID GPU/CPU | Erro absoluto máximo de logit | RMSE de logit | Entradas |
| --- | ---: | ---: | ---: | ---: |
| Huihui Qwen3 4B | `72 / 72` | `8.11e-5` | `1.81e-5` | 151,936 |
| Qwen2.5 Coder 3B | `72 / 72` | `6.68e-5` | `1.41e-5` | 151,936 |

Isso confirma a concordância dos caminhos GPU e CPU do Ynix para este prefixo. Não resolve a diferença frente aos logits do `llama.cpp` nem valida outros tokens, comprimentos ou camadas; o critério numérico continua aberto.

### Logprobs de vocabulário completo

`dump-logits-raw` exporta o vetor de logits F32 do Ynix para IDs fixos (`-` indica prompt textual vazio). `scripts/compare_reference_logits.ps1` compara uma posição usando o dump de logprobs quantizados produzido por `llama-perplexity`. O script lê os IDs do próprio arquivo de referência e os envia ao Ynix sem retokenização; assim ambos recebem exatamente o mesmo prefixo. As logprobs da referência são compactadas em 16 bits e limitadas à cauda `-16`, portanto esta comparação mede a distribuição representável pelo arquivo, não igualdade bit a bit dos logits brutos. Ambos os caminhos foram forçados à CPU (orçamento Vulkan de 1 MiB), com contexto 64 e prefixo de 33 IDs, usando o corpus repetível de `Oi` separado por espaços.

| Modelo | Top ID Ynix/referência | Erro absoluto da logprob do líder | Maior erro, logprob > -16 | RMSE, logprob > -16 | Itens comparados |
| --- | --- | ---: | ---: | ---: | ---: |
| Huihui Qwen3 4B | `506 / 506` | `0.012319` | `6.089189` | `1.164616` | 5.517 |
| Qwen2.5 Coder 3B | `506 / 506` | `0.003345` | `2.799549` | `0.857477` | 5.490 |

Os IDs líderes coincidem, mas a comparação do restante da distribuição revela divergência numérica significativa. O RMSE inclui logprobs quantizadas acima de `-16`; por isso não deve ser interpretado como erro dos logits brutos. A divergência exige investigação no forward antes de definir tolerâncias. O critério numérico segue aberto; faltam mais posições/prompts, referência sem compressão/clipping e estados por camada.

O antigo valor Qwen2.5 `-0.060557` foi produzido pelo prompt incorreto antes da correção do extrator de template. Com a entrada corrigida, a logprob do token líder fica a cerca de `0.000247` da referência; outros candidatos ainda apresentam diferenças maiores. No Qwen3, a logprob do líder difere cerca de `0.015802`. A comparação numérica permanece aberta até que a distribuição completa, estados intermediários e tolerâncias sejam validados.

| Modelo | `rms_norm_eps` | `rope_freq_base` | Bias Q/K/V |
| --- | ---: | ---: | --- |
| Qwen2.5-Coder-3B | `1e-6` | `1e6` | presentes |
| Qwen3-4B Instruct-2507 | `1e-6` | `5e6` | ausentes; QK-Norm presente |

A igualdade dos IDs gerados em um prompt curto não aprova o forward completo nem substitui a comparação dos logits. O critério de validação numérica permanece aberto.

## Próximas verificações

1. Comparar a distribuição completa do próximo token nos dois Qwen, não somente os cinco maiores candidatos.
2. Registrar logits por etapa de geração e por camada para estabelecer tolerâncias numéricas reproduzíveis.
3. Repetir as comparações dos dois modelos-alvo em prompts curtos e longos, incluindo terminadores e limite de contexto.
4. Só depois de fechar o core Qwen, iniciar a arquitetura `llama` da etapa pós-v1.0.

## 🔗 Navegação

[CLI e comparadores](CLI.md) · [Compatibilidade de modelos](MODEL_COMPATIBILITY.md) · [Desempenho](PERFORMANCE_STATUS.md) · [Roadmap](../ROADMAP.md) · [Índice](README.md)
