# Compatibilidade de modelos

Estado medido em 2026-12-17. Esta tabela separa leitura/validacao do arquivo de inferencia funcional. Um GGUF estruturalmente valido nao significa que a arquitetura ja rode no runtime.

## Modelos de linguagem

Os 14 arquivos de `models/language` passaram por `inspect --validate`: GGUF v3 reconhecido, limites de tensor dentro do arquivo e layouts quantizados conhecidos. Os 14 arquivos estao copiados em `Documentos/YnixCode`; dois ja existiam no destino e foram confirmados por SHA-256. Total copiado/verificado: 25,89 GiB.

| Modelo | Arquitetura GGUF | Arquivo e tensores | Inferencia Ynix | Situacao / proxima correcao |
|---|---|---|---|---|
| ALLaM-7B-Instruct-preview-IQ3_XS | llama | validado, 291 tensores | nao suportada | implementar arquitetura Llama e quantizacao IQ3_XS |
| ALLaM-7B-Instruct-preview-Q4_K_M | llama | validado, 291 tensores | nao suportada | implementar arquitetura Llama |
| gemma-3-1b-it-Q4_K_M | gemma3 | validado, 340 tensores | nao suportada | implementar Gemma 3 |
| gemma-3-4b-it-Q4_K_M | gemma3 | validado, 444 tensores | nao suportada | implementar Gemma 3 |
| Holo1.5-3B.mmproj-Q8_0 | clip | validado, 519 tensores | nao e modelo textual independente | implementar encoder visual e ligacao multimodal |
| Holo1.5-3B.Q4_K_M | qwen2vl | validado, 435 tensores | nao suportada | implementar Qwen2-VL e imagens |
| Huihui-Qwen3-4B-Instruct-2507-abliterated.Q4_K_M | qwen3 | validado, 398 tensores | geracao curta comparada | primeiro token e texto greedy de 4 tokens conferidos; concluir logits, sequencias maiores e terminadores |
| Llama-3.2-1B-Instruct-Q4_K_M | llama | validado, 147 tensores | nao suportada | implementar arquitetura Llama |
| MiniCPM5-1B-Q4_K_M | llama | validado, 219 tensores | nao suportada | metadado GGUF declara llama; validar mapeamento da variante MiniCPM5 e arquitetura |
| Phi-4-mini-instruct-Q4_K_M | phi3 | validado, 196 tensores | nao suportada | implementar Phi-3/Phi-4-mini |
| Qwen2.5-Coder-3B-Instruct-abliterated-Q4_K_M | qwen2 | validado, 434 tensores | geracao curta comparada | primeiro token greedy confere; concluir logits, sequencias maiores e terminadores |
| Qwen3-4B-Instruct-2507-Q4_K_M | qwen3 | validado, 398 tensores | forward reconhecido | ainda falta teste de geracao dedicado |
| Qwen3.5-4B-Q4_K_M | qwen35 | validado, 426 tensores | nao suportada | implementar arquitetura Qwen3.5 |
| Qwen3.5-4B.mmproj-F16 | clip | validado, 298 tensores | nao e modelo textual independente | implementar encoder visual e ligacao multimodal |

### Validacoes numericas atuais

- Tokenizer: IDs iguais ao `llama-tokenize` nos dois alvos para texto ASCII, acentuacao/emoji, token especial e prompt ChatML completo.
- Q4_K/Q6_K: 1.012 blocos reais de cada GGUF alvo comparados com os decodificadores exportados do runtime de referencia; erro absoluto maximo observado `0` nos valores float decodificados.
- Qwen3 4B Huihui, prompt `Oi`: token lider `81096` (`Oi`) em ambas; logprob Ynix `-0,05063`, referencia `-0,03483`. A geracao greedy de quatro tokens produziu o mesmo texto `Oi! 😊`.
- Qwen2.5 Coder 3B, prompt `Oi`: token lider `42719` (`Ol`) em ambas; logprob Ynix `-0,06056`, referencia `-0,13915`. A primeira parte gerada pela CLI e pelo endpoint de chat foi `Ol`.
- Suite `core`: passou depois da correcao de FP16 subnormal, arrays assinados GGUF e template de sistema padrao do Qwen2.5.

As diferencas numericas de logprob ainda precisam de tolerancias justificadas e comparacoes de logits em mais prompts. Esses resultados nao certificam a compatibilidade integral dos modelos.

## Embeddings, audio e imagem

| Arquivo | Formato / identificacao | Estado de leitura | Estado de inferencia |
|---|---|---|---|
| nomic-embed-text-v1.5.Q4_K_S.gguf | GGUF v3, arquitetura `nomic-bert`, tokenizer BERT, 112 tensores | estrutura e tensores validados | sem tokenizer WordPiece, encoder bidirecional ou pooling; embeddings pendentes |
| ggml-small.bin | pesos Whisper GGML, ~465 MiB | somente assinatura/cabecalho inspecionado | parser, log-mel, encoder/decoder e transcricao pendentes |
| kokoro-v1.0.onnx | grafo ONNX, ~310 MiB | assinatura ONNX reconhecida | sem backend ONNX e sem inferencia TTS |
| voices-v1.0.bin | pacote binario de vozes, ~27 MiB | assinatura inspecionada | formato/loader pendentes |
| DreamShaper8_LCM.safetensors | checkpoint safetensors, 1.132 tensores, ~1,99 GiB | cabecalho JSON contado; parser safetensors ainda nao implementado | CLIP, UNet, scheduler, VAE e geracao de imagem pendentes |

A engine ainda e apenas de linguagem durante este marco. A lista acima evita apresentar componentes multimodais como modelos funcionando.