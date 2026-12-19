# Compatibilidade de modelos

Estado medido em 2026-12-17. Esta tabela separa leitura/validacao do arquivo de inferencia funcional. Um GGUF estruturalmente valido nao significa que a arquitetura ja rode no runtime.

## Modelos de linguagem

Os 14 arquivos de `models/language` passaram por `inspect --validate`: GGUF v3 reconhecido, limites de tensor dentro do arquivo e layouts quantizados conhecidos. Os 14 arquivos estao copiados em `%USERPROFILE%\Documents\Models`; dois ja existiam no destino e foram confirmados por SHA-256. Total copiado/verificado: 25,89 GiB.

| Modelo | Arquitetura GGUF | Arquivo e tensores | Inferencia Ynix | Situacao / proxima correcao |
|---|---|---|---|---|
| ALLaM-7B-Instruct-preview-IQ3_XS | llama | validado, 291 tensores | nao suportada | implementar arquitetura Llama e quantizacao IQ3_XS |
| ALLaM-7B-Instruct-preview-Q4_K_M | llama | validado, 291 tensores | nao suportada | implementar arquitetura Llama |
| gemma-3-1b-it-Q4_K_M | gemma3 | validado, 340 tensores | nao suportada | implementar Gemma 3 |
| gemma-3-4b-it-Q4_K_M | gemma3 | validado, 444 tensores | nao suportada | implementar Gemma 3 |
| Holo1.5-3B.mmproj-Q8_0 | clip | validado, 519 tensores | nao e modelo textual independente | implementar encoder visual e ligacao multimodal |
| Holo1.5-3B.Q4_K_M | qwen2vl | validado, 435 tensores | nao suportada | implementar Qwen2-VL e imagens |
| Huihui-Qwen3-4B-Instruct-2507-abliterated.Q4_K_M | qwen3 | validado, 398 tensores | geracao curta comparada | IDs greedy dos quatro primeiros tokens iguais à referência; validar distribuição dos logits, sequências maiores e terminadores |
| Llama-3.2-1B-Instruct-Q4_K_M | llama | validado, 147 tensores | nao suportada | implementar arquitetura Llama |
| MiniCPM5-1B-Q4_K_M | llama | validado, 219 tensores | nao suportada | metadado GGUF declara llama; validar mapeamento da variante MiniCPM5 e arquitetura |
| Phi-4-mini-instruct-Q4_K_M | phi3 | validado, 196 tensores | nao suportada | implementar Phi-3/Phi-4-mini |
| Qwen2.5-Coder-3B-Instruct-abliterated-Q4_K_M | qwen2 | validado, 434 tensores | geracao curta comparada | IDs greedy dos quatro primeiros tokens iguais à referência; validar distribuição dos logits, sequências maiores e terminadores |
| Qwen3-4B-Instruct-2507-Q4_K_M | qwen3 | validado, 398 tensores | geracao curta comparada | IDs greedy dos quatro primeiros tokens iguais à referência; validar distribuição dos logits e sequências maiores |
| Qwen3.5-4B-Q4_K_M | qwen35 | validado, 426 tensores | nao suportada | implementar arquitetura Qwen3.5 |
| Qwen3.5-4B.mmproj-F16 | clip | validado, 298 tensores | nao e modelo textual independente | implementar encoder visual e ligacao multimodal |

### Validacoes numericas atuais

- Tokenizer: 26 prompts comparados com `llama-tokenize` em cada GGUF-alvo (52 comparações modelo/prompt), incluindo texto ASCII, acentuação/emoji, CJK, pontuação, espaços repetidos, números, contrações, tokens especiais e ChatML; IDs iguais na amostra. O script de referência é opcional e não é dependência de build/runtime.
- Q4_K/Q6_K: 1.012 blocos reais de cada GGUF-alvo comparados com decodificadores da referência; erro absoluto máximo observado `0` nos valores float decodificados.
- Templates: corrigida a interpretação de concatenação Jinja dinâmica como system prompt literal no Qwen3; há teste de regressão. O system default estático do Qwen2.5 continua aplicado.
- Qwen3 Huihui, prompt `Oi`: 4 IDs greedy iguais à referência (`81096 0 26525 232`). Logprob do token líder Ynix `-0,050627`, referência `-0,034825`.
- Qwen2.5 Coder 3B, prompt `Oi`: 4 IDs greedy iguais à referência (`42719 1953 0 45674`). Logprob do token líder Ynix `-0,139399`, referência `-0,139152`.
- Vulkan na RX 580: kernels GEMV Q4_K/Q6_K foram comparados com o GEMV CPU em fixtures sintéticas; os dois modelos também geraram quatro IDs corretos pelo caminho automático GPU/CPU.
- Fallback CPU com orçamento Vulkan de `1 MiB`: primeiro ID gerado para `Oi` coincide com a referência nos dois alvos (Qwen3 Huihui `81096`; Qwen2.5 Coder `42719`). Isso exercita inferência real sem cache de pesos GPU, mas não mede pressão de VRAM nem throughput.
- Suite `core`: passou após a correção do extrator dinâmico do template, além das correções anteriores de FP16 subnormal e metadados GGUF assinados.

Além das diferenças nos candidatos abaixo do líder, a comparação por vocabulário completo em um prefixo reproduzível de 33 IDs encontrou RMSE elevado nas logprobs quantizadas (`1.164616` Qwen3; `0.857477` Qwen2.5). A validação numérica integral não está aprovada; consulte `docs/NUMERICAL_VALIDATION.md` para o método e limites da medição.

## Embeddings, audio e imagem

| Arquivo | Formato / identificacao | Estado de leitura | Estado de inferencia |
|---|---|---|---|
| nomic-embed-text-v1.5.Q4_K_S.gguf | GGUF v3, arquitetura `nomic-bert`, tokenizer BERT, 112 tensores | estrutura e tensores validados | sem tokenizer WordPiece, encoder bidirecional ou pooling; embeddings pendentes |
| ggml-small.bin | pesos Whisper GGML, ~465 MiB | somente assinatura/cabecalho inspecionado | parser, log-mel, encoder/decoder e transcricao pendentes |
| kokoro-v1.0.onnx | grafo ONNX, ~310 MiB | assinatura ONNX reconhecida | sem backend ONNX e sem inferencia TTS |
| voices-v1.0.bin | pacote binario de vozes, ~27 MiB | assinatura inspecionada | formato/loader pendentes |
| DreamShaper8_LCM.safetensors | checkpoint safetensors, 1.132 tensores, ~1,99 GiB | cabecalho JSON contado; parser safetensors ainda nao implementado | CLIP, UNet, scheduler, VAE e geracao de imagem pendentes |

A engine ainda e apenas de linguagem durante este marco. A lista acima evita apresentar componentes multimodais como modelos funcionando.
