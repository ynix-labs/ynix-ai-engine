# 📦 Compatibilidade de modelos

Última verificação: 20/12/2026. Esta matriz distingue a leitura estrutural do arquivo da inferência funcional. Um GGUF válido não significa que sua arquitetura já seja executada pelo runtime.

[← Índice da documentação](README.md) · [Roadmap da v1.0](../ROADMAP.md) · [Validação numérica](NUMERICAL_VALIDATION.md)

## 📝 Modelos de linguagem

### Rodada adicional de Qwen

Arquivos verificados em `%USERPROFILE%\Documents\Models`. `inspect --validate` confirma a estrutura GGUF e os limites dos tensores; geração foi executada separadamente. As gerações curtas abaixo são verificações funcionais, não certificação de respostas longas ou qualidade geral.

| Modelo | Quantização / tamanho | Estrutura | Geração no Ynix | Resultado observado |
|---|---|---|---|---|
| Qwen3-0.6B Instruct | Q4_K_M, 484 MB | válida | sim | Geração atual de 24 tokens com prompt de 24 tokens; 7,84 tokens/s no prefill e 22,37 tokens/s no decode; resposta começou por `<think>`; sem fallback de matvec CPU; atenção CPU para requisição abaixo do limiar de 64 tokens |
| Qwen3-1.7B Instruct | Q4_K_M, 1,28 GB | válida | sim | Geração atual de 24 tokens com prompt de 24 tokens; 3,73 tokens/s no prefill e 11,89 tokens/s no decode; resposta começou por `<think>`; sem fallback de matvec CPU; atenção CPU para requisição abaixo do limiar de 64 tokens |
| Qwen2.5-3B Instruct padrão | Q4_K_M, 1,93 GB | válida | sim | `Olá! Como posso ajudar você hoje?`; EOS observado |
| Qwen2.5-Coder-3B abliterated | Q4_K_M, 1,93 GB | válida | sim | resposta curta em português; EOS observado em validação anterior |
| Qwen3-4B Instruct padrão | Q4_K_M, 2,50 GB | válida | sim | resposta curta em português |
| Qwen3-4B Instruct padrão | Q5_K_M, 2,89 GB | válida | sim | prefixo de saída coincidente com Q4/Q6/Q8 na amostra curta |
| Qwen3-4B Instruct padrão | Q6_K, 3,31 GB | válida | sim | prefixo de saída coincidente com Q4/Q5/Q8 na amostra curta |
| Qwen3-4B Instruct padrão | Q8_0, 4,28 GB | válida | sim | prefixo de saída coincidente com Q4/Q5/Q6 na amostra curta |
| Qwen3-4B Instruct padrão | BF16, 8,05 GB | válida | parcial/híbrida | primeiro token gerado com limite Vulkan de 6.400 MiB; 144 GEMVs recorreram à CPU e o prefill levou 38,25 s |
| Qwen3.5-4B padrão | Q4_K_M, 2,74 GB | válida | funcional, validação inicial | resposta de raciocínio legível; primeiro prefixo de 16 IDs coincide com a referência no Huihui, não comparado ainda para esta variante |
| Huihui Qwen3.5-4B Claude Opus abliterated | Q4_K_M, 2,71 GB | válida | funcional, validação inicial | 16 IDs greedy iguais à referência; logits do primeiro token com diferença de logprob aproximada de `0,00054`; CPU e híbrido geram resposta coerente |

Nas comparações com `llama.cpp` usando prompt e parâmetros equivalentes, os prefixos curtos do Qwen3-0.6B, Qwen3-1.7B, Qwen2.5-3B padrão e Qwen2.5-Coder-3B coincidiram nesta amostra. Isso não substitui comparação de logits ou contextos extensos. Medições pontuais anteriores na RX 580 deram decode Ynix/referência de 8,36/18,40 tokens/s para Qwen3-4B Q8, 18,63/23,77 para Qwen3-0.6B, 10,25/31,15 para Qwen3-1.7B e 6,16/27,02 para Qwen2.5-3B padrão. São execuções curtas, sensíveis a aquecimento/cache e sem controle estatístico; indicam que há diferença de desempenho relevante a reduzir.

O Qwen3.5 combina blocos Gated DeltaNet recorrentes com camadas de atenção completa. O runtime implementa ambos, incluindo convolução causal, estado recorrente, gates, RoPE parcial, MLP e o prefixo `<think>`. O fixture público pequeno F32 compara 64 logits: erro máximo `7,16e-6` no caminho CPU e no despacho automático. No Huihui Q4_K_M, Ynix e referência produziram os mesmos 16 IDs greedy para o prompt reproduzível iniciado por `Oi`; a logprob do primeiro token diferiu em aproximadamente `0,00054`. O modelo padrão Q4_K_M também gerou uma resposta de raciocínio legível, mas ainda sem comparação de logits com referência. A variante Claude Opus abliterated foi validada com o prefixo correto `<think>`: 248.320 logits comparados, top ID coincidente (`760`), RMSE de logprobs `0,097666`; geração greedy de oito tokens teve IDs e texto idênticos à referência. A comparação é curta e usou cache Vulkan de 1 MiB; contextos longos seguem pendentes. A atualização recorrente DeltaNet roda na CPU; projeções matriciais podem usar Vulkan. Faltam cobertura de tokenizer Unicode específica e kernels Vulkan dedicados. O teste reproduzível está em [`scripts/validate_qwen35_fixture.ps1`](../scripts/validate_qwen35_fixture.ps1), com logits de referência em [`tests/fixtures/qwen35_tiny_last_logits.txt`](../tests/fixtures/qwen35_tiny_last_logits.txt). A arquitetura está descrita no [cartão oficial do Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B).

Os quantizadores baixados para Qwen3-4B padrão nesta rodada são Q4_K_M, Q5_K_M, Q6_K, Q8_0 e BF16. BF16 é formato de ponto flutuante de 16 bits, não quantização `Q16`. Q10 e Q12 não foram incluídos: não são tipos GGUF disponíveis para esta família no conjunto usado nesta rodada.

## 📚 Modelos de linguagem — corpus anterior

Os 14 arquivos de `models/language` passaram por `inspect --validate`: o formato GGUF v3 foi reconhecido, os limites dos tensores estão dentro dos arquivos e os tipos de quantização conhecidos foram identificados. Os 14 arquivos estão em `%USERPROFILE%\Documents\Models`; dois já existiam no destino e foram confirmados por SHA-256. Total verificado: 25,89 GiB.

| Modelo | Arquitetura no GGUF | Arquivo e tensores | Inferência no Ynix | Estado e próxima etapa |
|---|---|---|---|---|
| ALLaM-7B-Instruct-preview-IQ3_XS | `llama` | válido, 291 tensores | não suportada | implementar Llama e quantização IQ3_XS |
| ALLaM-7B-Instruct-preview-Q4_K_M | `llama` | válido, 291 tensores | não suportada | implementar Llama |
| gemma-3-1b-it-Q4_K_M | `gemma3` | válido, 340 tensores | não suportada | implementar Gemma 3 |
| gemma-3-4b-it-Q4_K_M | `gemma3` | válido, 444 tensores | não suportada | implementar Gemma 3 |
| Holo1.5-3B.mmproj-Q8_0 | `clip` | válido, 519 tensores | não é um modelo textual independente | implementar encoder visual e integração multimodal |
| Holo1.5-3B.Q4_K_M | `qwen2vl` | válido, 435 tensores | não suportada | implementar Qwen2-VL e entrada de imagens |
| Huihui-Qwen3-4B-Instruct-2507-abliterated.Q4_K_M | `qwen3` | válido, 398 tensores | gera resposta curta e encerra por EOS | `Oi! 😊 Como vai? 😊`; nove IDs greedy iguais à referência em CPU-only e Vulkan automático, incluindo o emoji em dois tokens (`26525 232`); faltam outros prompts, respostas longas e paridade de logits intermediários |
| Llama-3.2-1B-Instruct-Q4_K_M | `llama` | válido, 147 tensores | não suportada | implementar Llama |
| MiniCPM5-1B-Q4_K_M | `llama` | válido, 219 tensores | não suportada | conferir o mapeamento da variante MiniCPM5 e implementar Llama |
| Phi-4-mini-instruct-Q4_K_M | `phi3` | válido, 196 tensores | não suportada | implementar Phi-3/Phi-4-mini |
| Qwen2.5-Coder-3B-Instruct-abliterated-Q4_K_M | `qwen2` | válido, 434 tensores | gera respostas curtas | 11 IDs greedy iguais à referência; resposta `Olá! Como posso ajudar você hoje?`; encerra com EOS `151645`; validar respostas longas |
| Qwen3-4B-Instruct-2507-Q4_K_M | `qwen3` | válido, 398 tensores | gera respostas curtas | validação histórica de quatro IDs; repetir comparação passo a passo com o binário de referência atual |
| Qwen3.5-4B-Q4_K_M | `qwen35` | válido, 426 tensores | funcional, validação inicial | geração legível; logits do fixture pequeno conferidos; comparar esta variante com referência |
| Qwen3.5-4B.mmproj-F16 | `clip` | válido, 298 tensores | não é um modelo textual independente | implementar encoder visual e integração multimodal |

## 🧩 Embeddings, áudio e imagem

| Arquivo | Formato e identificação | Leitura | Inferência |
|---|---|---|---|
| nomic-embed-text-v1.5.Q4_K_S.gguf | GGUF v3, `nomic-bert`, tokenizer BERT, 112 tensores | estrutura e tensores validados | falta tokenizer WordPiece, encoder bidirecional e pooling |
| ggml-small.bin | pesos Whisper GGML, cerca de 465 MiB | somente assinatura e cabeçalho inspecionados | faltam parser, log-mel, encoder/decoder e transcrição |
| kokoro-v1.0.onnx | grafo ONNX, cerca de 310 MiB | assinatura ONNX reconhecida | falta backend ONNX e inferência de síntese de voz |
| voices-v1.0.bin | pacote binário de vozes, cerca de 27 MiB | assinatura inspecionada | falta especificar formato e implementar carregador |
| DreamShaper8_LCM.safetensors | checkpoint safetensors, 1.132 tensores, cerca de 1,99 GiB | cabeçalho JSON contado; parser ainda não implementado | faltam CLIP, UNet, scheduler, VAE e geração de imagens |

## 🧪 Validações atuais

- **Tokenizer:** 23 prompts comparados com `llama-tokenize` em cada um de três modelos (Qwen3, Qwen2.5 e Qwen3.5; 69 pares), incluindo ASCII, acentos, emoji, CJK, pontuação, espaços repetidos, números, contrações e ChatML com quebras reais. Os IDs coincidiram nessa amostra. O comparador externo é opcional e não é dependência do build nem do runtime.
- **Q4_K/Q6_K:** 1.012 blocos reais de cada GGUF-alvo comparados com os decodificadores de referência; erro absoluto máximo observado nos valores decodificados: `0`.
- **Templates:** corrigida a interpretação de uma concatenação Jinja dinâmica como texto literal de mensagem de sistema no Qwen3; há teste de regressão. A mensagem de sistema estática do Qwen2.5 continua sendo aplicada.
- **Qwen3 Huihui, geração CLI, prompt `Oi`:** com o template e os 9 IDs do prompt iguais, os nove IDs gerados coincidiram até EOS `151645` em CPU-only; também coincidiram em Vulkan automático. A anotação anterior de divergência no terceiro ID era um erro do comparador: `completion_probabilities` agrega os bytes UTF-8 incompletos do emoji e não representa um ID por item. O primeiro token líder coincide (`81096`); logprob Ynix `-0,050627`, referência `-0,034825`. A paridade das distribuições nas posições intermediárias ainda precisa de uma coleta alinhada.
- **Qwen2.5 Coder 3B, geração CLI, prompt `Oi` com mensagem de sistema do template:** os 11 IDs coincidiram (`42719 1953 0 45674 1133 704 86059 277 24709 73158 30`); texto `Olá! Como posso ajudar você hoje?`; fim de turno `151645`. A logprob do primeiro token líder foi `-0,139399` no Ynix e `-0,139152` na referência.
- **Vulkan na RX 580:** GEMV Q4_K/Q6_K comparado com a CPU em fixtures sintéticas; os dois GGUF-alvo também geraram oito tokens pelo backend Vulkan, sem fallback de GEMV para CPU.
- **Orçamento Vulkan de `1 MiB`:** o primeiro ID gerado para `Oi` coincidiu com a referência nos dois modelos (Qwen3 Huihui `81096`; Qwen2.5 Coder `42719`). Tensores maiores que o limite recorrem à CPU; tensores menores ainda podem permanecer na GPU, portanto isso não é modo exclusivamente CPU nem mede pressão real de VRAM.
- **Logits GPU/CPU:** os 151.936 logits coincidiram de perto para o prefixo testado; os detalhes e os limites dessa comparação estão na [validação numérica](NUMERICAL_VALIDATION.md).
- **Suíte `core`:** passou após a correção do extrator dinâmico de template, além das correções anteriores para subnormais FP16 e metadados GGUF com sinal.

A comparação completa de um prefixo reproduzível de 33 IDs ainda apresenta RMSE elevado nas logprobs quantizadas (`1.164616` no Qwen3 e `0.857477` no Qwen2.5). A validação numérica integral continua pendente. Consulte também o [estado de desempenho](PERFORMANCE_STATUS.md) e o [roadmap](../ROADMAP.md).

## 🔗 Navegação

[← Índice da documentação](README.md) · [Desempenho](PERFORMANCE_STATUS.md) · [Validação numérica](NUMERICAL_VALIDATION.md) · [Modelos compartilhados](SHARED_MODELS.md)
