# 📦 Compatibilidade de modelos

Última verificação: 19/12/2026. Esta matriz distingue a leitura estrutural do arquivo da inferência funcional. Um GGUF válido não significa que sua arquitetura já seja executada pelo runtime.

[← Índice da documentação](README.md) · [Roadmap da v1.0](../ROADMAP.md) · [Validação numérica](NUMERICAL_VALIDATION.md)

## 📝 Modelos de linguagem

Os 14 arquivos de `models/language` passaram por `inspect --validate`: o formato GGUF v3 foi reconhecido, os limites dos tensores estão dentro dos arquivos e os tipos de quantização conhecidos foram identificados. Os 14 arquivos estão em `%USERPROFILE%\Documents\Models`; dois já existiam no destino e foram confirmados por SHA-256. Total verificado: 25,89 GiB.

| Modelo | Arquitetura no GGUF | Arquivo e tensores | Inferência no Ynix | Estado e próxima etapa |
|---|---|---|---|---|
| ALLaM-7B-Instruct-preview-IQ3_XS | `llama` | válido, 291 tensores | não suportada | implementar Llama e quantização IQ3_XS |
| ALLaM-7B-Instruct-preview-Q4_K_M | `llama` | válido, 291 tensores | não suportada | implementar Llama |
| gemma-3-1b-it-Q4_K_M | `gemma3` | válido, 340 tensores | não suportada | implementar Gemma 3 |
| gemma-3-4b-it-Q4_K_M | `gemma3` | válido, 444 tensores | não suportada | implementar Gemma 3 |
| Holo1.5-3B.mmproj-Q8_0 | `clip` | válido, 519 tensores | não é um modelo textual independente | implementar encoder visual e integração multimodal |
| Holo1.5-3B.Q4_K_M | `qwen2vl` | válido, 435 tensores | não suportada | implementar Qwen2-VL e entrada de imagens |
| Huihui-Qwen3-4B-Instruct-2507-abliterated.Q4_K_M | `qwen3` | válido, 398 tensores | gera respostas curtas | oito tokens gerados; IDs greedy iniciais conferidos; validar distribuição completa, respostas longas e terminadores |
| Llama-3.2-1B-Instruct-Q4_K_M | `llama` | válido, 147 tensores | não suportada | implementar Llama |
| MiniCPM5-1B-Q4_K_M | `llama` | válido, 219 tensores | não suportada | conferir o mapeamento da variante MiniCPM5 e implementar Llama |
| Phi-4-mini-instruct-Q4_K_M | `phi3` | válido, 196 tensores | não suportada | implementar Phi-3/Phi-4-mini |
| Qwen2.5-Coder-3B-Instruct-abliterated-Q4_K_M | `qwen2` | válido, 434 tensores | gera respostas curtas | oito tokens gerados; IDs greedy iniciais conferidos; validar distribuição completa, respostas longas e terminadores |
| Qwen3-4B-Instruct-2507-Q4_K_M | `qwen3` | válido, 398 tensores | gera respostas curtas | quatro IDs greedy iniciais conferidos; validar distribuição completa e respostas longas |
| Qwen3.5-4B-Q4_K_M | `qwen35` | válido, 426 tensores | não suportada | implementar Qwen3.5 |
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

- **Tokenizer:** 26 prompts comparados com `llama-tokenize` em cada GGUF-alvo (52 pares modelo/prompt), incluindo ASCII, acentos, emoji, CJK, pontuação, espaços repetidos, números, contrações, tokens especiais e ChatML. Os IDs coincidiram nessa amostra. O comparador externo é opcional e não é dependência do build nem do runtime.
- **Q4_K/Q6_K:** 1.012 blocos reais de cada GGUF-alvo comparados com os decodificadores de referência; erro absoluto máximo observado nos valores decodificados: `0`.
- **Templates:** corrigida a interpretação de uma concatenação Jinja dinâmica como texto literal de mensagem de sistema no Qwen3; há teste de regressão. A mensagem de sistema estática do Qwen2.5 continua sendo aplicada.
- **Qwen3 Huihui, prompt `Oi`:** quatro IDs greedy iguais à referência (`81096 0 26525 232`). A logprob do token líder foi `-0,050627` no Ynix e `-0,034825` na referência.
- **Qwen2.5 Coder 3B, prompt `Oi`:** quatro IDs greedy iguais à referência (`42719 1953 0 45674`). A logprob do token líder foi `-0,139399` no Ynix e `-0,139152` na referência.
- **Vulkan na RX 580:** GEMV Q4_K/Q6_K comparado com a CPU em fixtures sintéticas; os dois GGUF-alvo também geraram oito tokens pelo backend Vulkan, sem fallback de GEMV para CPU.
- **Fallback CPU com limite Vulkan de `1 MiB`:** o primeiro ID gerado para `Oi` coincidiu com a referência nos dois modelos (Qwen3 Huihui `81096`; Qwen2.5 Coder `42719`). Isso testa o caminho CPU real, mas não mede pressão de VRAM nem velocidade.
- **Logits GPU/CPU:** os 151.936 logits coincidiram de perto para o prefixo testado; os detalhes e os limites dessa comparação estão na [validação numérica](NUMERICAL_VALIDATION.md).
- **Suíte `core`:** passou após a correção do extrator dinâmico de template, além das correções anteriores para subnormais FP16 e metadados GGUF com sinal.

A comparação completa de um prefixo reproduzível de 33 IDs ainda apresenta RMSE elevado nas logprobs quantizadas (`1.164616` no Qwen3 e `0.857477` no Qwen2.5). A validação numérica integral continua pendente. Consulte também o [estado de desempenho](PERFORMANCE_STATUS.md) e o [roadmap](../ROADMAP.md).

## 🔗 Navegação

[← Índice da documentação](README.md) · [Desempenho](PERFORMANCE_STATUS.md) · [Validação numérica](NUMERICAL_VALIDATION.md) · [Modelos compartilhados](SHARED_MODELS.md)
